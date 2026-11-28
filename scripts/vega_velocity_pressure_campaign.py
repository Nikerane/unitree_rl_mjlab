"""One-attempt training worker for the finite Z1 velocity-pressure comparison.

The root release is prepared only after source, runtime, storage and qualification
admission. Training and CPU evaluation are deliberately separate processes.
"""

from __future__ import annotations

import argparse
import ctypes
from contextlib import contextmanager
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time


TASK = "Unitree-Z1-Hammer-Quintic-ThreeStarts-SplineSpeedCurriculum-Observation-Age-LowNoise-DeferredCredit"
ARMS = ("constant05", "curriculum", "constant06")
SAVE_INDICES = (0, 99, 249, 499)
PRESSURES = {
    "constant05": ("constant", 0.5, 0.5),
    "curriculum": ("reciprocal", 0.05, 0.5),
    "constant06": ("constant", 0.6, 0.6),
}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256")
    return digest.hexdigest()


def write_once(path: Path, value: dict) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def pressure_definition(arm: str) -> dict:
    mode, initial, final = PRESSURES[arm]
    return dict(schema="z1_cat_velocity_pressure_v1", mode=mode,
                initial=initial, final=final, ramp_steps=8400, total_steps=12000)


def read_release(root: Path) -> tuple[dict, dict]:
    release = json.loads((root / "release.json").read_text())
    manifest_path = root / "manifest.json"
    if release.get("manifest_sha256") != sha256(manifest_path):
        raise ValueError("release/manifest identity mismatch")
    manifest = json.loads(manifest_path.read_text())
    if (release.get("status") != "ADMITTED_ONCE"
            or manifest.get("schema") != "z1_velocity_pressure_campaign_v1"
            or manifest.get("updates") != 500 or manifest.get("worlds") != 1024
            or manifest.get("impulse_pmax") != 0.2
            or manifest.get("arms") != list(ARMS)):
        raise ValueError("release does not admit the approved finite campaign")
    if manifest.get("campaign_root") != str(root) or release.get("campaign_root") != str(root):
        raise ValueError("release belongs to a different immutable campaign root")
    seeds = manifest.get("training_seeds")
    if (not isinstance(seeds, list) or len(seeds) != 3
            or any(type(seed) is not int or seed < 0 for seed in seeds)
            or len(set(seeds)) != 3):
        raise ValueError("three exact matched seed blocks required")
    if len(manifest.get("cells", [])) != 9:
        raise ValueError("exactly nine cells required")
    expected = [(seed, arm) for seed in seeds for arm in ARMS]
    actual = [(cell.get("seed"), cell.get("arm")) for cell in manifest["cells"]]
    if actual != expected:
        raise ValueError("cell mapping differs from the matched seed allocation")
    if any(cell.get("name") != f"{cell['arm']}-seed{cell['seed']}" for cell in manifest["cells"]):
        raise ValueError("cell directory does not bind its treatment and seed")
    source = root / "source"
    if source.is_symlink():
        raise ValueError("frozen source root may not be a symlink")
    actual_files = {str(path.relative_to(source)) for path in source.rglob("*")
                    if path.is_file() and "__pycache__" not in path.parts}
    if actual_files != set(manifest["source_files"]):
        raise ValueError("source map is incomplete or frozen tree contains extra files")
    for name, digest in manifest["source_files"].items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("source path escapes frozen tree")
        path = source / relative
        if path.resolve() != path.absolute() or sha256(path) != digest:
            raise ValueError(f"frozen source changed: {name}")
    if Path(sys.executable).resolve() != Path(manifest["python_resolved"]):
        raise ValueError("wrong resolved interpreter")
    if sha256(Path(sys.executable).resolve()) != manifest["python_sha256"]:
        raise ValueError("interpreter bytes changed")
    for group in ("runtime_files", "asset_files"):
        if not manifest.get(group):
            raise ValueError(f"missing frozen {group}")
        for name, digest in manifest[group].items():
            if sha256(Path(name)) != digest:
                raise ValueError(f"frozen external input changed: {name}")
    if not (type(manifest["training_wall_seconds"]) is int
            and manifest["training_wall_seconds"] == 10800
            and type(manifest["cell_output_cap_bytes"]) is int
            and manifest["cell_output_cap_bytes"] == 32 * 1024**2):
        raise ValueError("invalid finite training limits")
    return manifest, release


def home_headroom(manifest: dict) -> int:
    home = manifest["quota_root"]
    maximum = int(os.getxattr(home, "ceph.quota.max_bytes"))
    used = int(os.getxattr(home, "ceph.dir.rbytes"))
    return maximum - used


@contextmanager
def selected_checkpoint_saves():
    from src.tasks.hammer.rl.runner import HammerOnPolicyRunner

    original = HammerOnPolicyRunner.save

    def save(runner, path, infos=None):
        match = re.fullmatch(r"model_(\d+)\.pt", Path(path).name)
        if match is None:
            raise ValueError("unexpected checkpoint filename")
        if int(match.group(1)) in SAVE_INDICES:
            return original(runner, path, infos)
        return None

    HammerOnPolicyRunner.save = save
    try:
        yield
    finally:
        HammerOnPolicyRunner.save = original


def train(root: Path, index: int) -> None:
    manifest, _ = read_release(root)
    if not 0 <= index < 9:
        raise ValueError("child index outside finite allocation")
    cell = manifest["cells"][index]
    output = root / "runs" / cell["name"]
    intent = json.loads((output / "intent.json").read_text())
    if intent.get("supervisor_pid") != os.getppid() or intent.get("cell") != cell:
        raise ValueError("child requires its live one-attempt supervisor parent")
    # A killed supervisor must not leave an orphan training process on Linux.
    if sys.platform != "linux" or ctypes.CDLL(None).prctl(1, signal.SIGTERM) != 0:
        raise RuntimeError("cannot establish supervisor-death termination")
    if intent["supervisor_pid"] != os.getppid():
        raise RuntimeError("supervisor exited during child admission")
    write_once(output / "child-started.json", dict(pid=os.getpid(), parent=os.getppid(),
               started_epoch=time.time(), cell=cell))
    source = (root / "source").resolve()
    os.chdir(source)
    sys.path.insert(0, str(source))
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise ValueError("scientific training requires an allocated CUDA device")
    import src.tasks  # noqa: F401 -- register the frozen task before from_task.
    from scripts.train import TrainConfig, run_train

    if Path(sys.modules["scripts.train"].__file__).resolve() != source / "scripts/train.py":
        raise ValueError("training import escaped frozen source")
    cfg = replace(TrainConfig.from_task(TASK), sampled_pd500=True,
                  sampled_pd500_gain_mode="variable", speed_bounds=(1.0, 1.5),
                  speed_cost=0.8493676, speed_mode="policy", qualification_checkpoint=None,
                  enable_nan_guard=True)
    cfg.env.scene.num_envs = 1024
    cfg.agent.seed = cell["seed"]
    cfg.agent.max_iterations = 500
    cfg.agent.resume = False
    cfg.agent.save_interval = 1
    cfg.agent.logger = "tensorboard"
    params = cfg.env.metrics["cat_soft"].params
    if (params["max_p"] != 0.5 or params["imp_max_p"] != 0.2
            or cfg.env.rewards["spline_path_cost"].weight != -0.2):
        raise ValueError("registered baseline recipe drifted")
    params["max_p"] = PRESSURES[cell["arm"]][2]
    params["velocity_pressure"] = pressure_definition(cell["arm"])
    write_once(output / "training-config-intent.json", {
        "cell": cell, "velocity_pressure": params["velocity_pressure"],
        "impulse_pmax": 0.2, "source_manifest": sha256(root / "manifest.json"),
        "task": TASK, "started_epoch": time.time(), "resume": False,
    })
    with selected_checkpoint_saves():
        run_train(TASK, cfg, output / "train")
    # A completion record requires actual checkpoint counters, not filenames alone.
    import torch

    checkpoints = {}
    for index_saved in SAVE_INDICES:
        path = output / "train" / f"model_{index_saved}.pt"
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("iter") != index_saved:
            raise ValueError("checkpoint update index mismatch")
        counter = (payload.get("infos") or {}).get("env_state", {}).get("common_step_counter")
        if counter != (index_saved + 1) * 24:
            raise ValueError("checkpoint transition count mismatch")
        state = (payload.get("infos") or {}).get("cat_pressure_treatment", {})
        definition = state.get("definition", {}).get("velocity_pressure")
        if definition != pressure_definition(cell["arm"]) or state.get("common_step_counter") != counter:
            raise ValueError("checkpoint pressure treatment identity mismatch")
        last = state.get("last_applied", {})
        from src.tasks.hammer.cat.velocity_pressure import VelocityPressure
        expected_last = VelocityPressure.from_config(definition).describe(counter - 1)
        if last != expected_last:
            raise ValueError("checkpoint applied pressure mismatch")
        checkpoints[path.name] = sha256(path)
    write_once(output / "train-complete.json", dict(
        status="COMPLETE", cell=cell, completed_updates=500,
        checkpoint_sha256=checkpoints, finished_epoch=time.time(), retry_allowed=False,
    ))


def directory_bytes(path: Path) -> int:
    return sum(file.stat().st_size for file in path.rglob("*")
               if file.is_file() and not file.is_symlink())


def supervise(root: Path, index: int) -> None:
    manifest, _ = read_release(root)
    if type(index) is not int or not 0 <= index < 9:
        raise ValueError("array index must be0…8")
    cell = manifest["cells"][index]
    if not re.fullmatch(r"(?:constant05|curriculum|constant06)-seed\d+", cell["name"]):
        raise ValueError("invalid cell directory")
    floor = 512 * 1024**2
    if home_headroom(manifest) < floor + manifest["cell_output_cap_bytes"]:
        raise ValueError("home quota does not admit the next training cell")
    output = root / "runs" / cell["name"]
    claim_root = Path(manifest["global_claim_root"])
    if claim_root != Path(manifest["quota_root"]) / "campaigns" / ".velocity-pressure-once":
        raise ValueError("wrong global one-attempt namespace")
    claim_root.mkdir(exist_ok=True)
    write_once(claim_root / f"{root.name}-{cell['name']}.json", dict(
        campaign_root=str(root), cell=cell, manifest_sha256=sha256(root / "manifest.json"),
        started_epoch=time.time()))
    output.mkdir()  # Never reuse a consumed output, including startup failures.
    start = time.time()
    monotonic_start = time.monotonic()
    write_once(output / "intent.json", dict(cell=cell, started_epoch=start,
               deadline_epoch=start + manifest["training_wall_seconds"],
               manifest_sha256=sha256(root / "manifest.json"), retry_allowed=False,
               supervisor_pid=os.getpid()))
    reason = None
    process = None
    try:
        with (output / "worker.log").open("xb") as log:
            process = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "--root", str(root),
                 "--index", str(index), "--child"], stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            while process.poll() is None:
                if time.monotonic() - monotonic_start >= manifest["training_wall_seconds"]:
                    reason = "WALL_LIMIT"
                elif directory_bytes(output) >= manifest["cell_output_cap_bytes"]:
                    reason = "OUTPUT_LIMIT"
                elif home_headroom(manifest) < floor:
                    reason = "PRESERVATION_FLOOR"
                elif any(directory_bytes(Path(os.environ[key])) > cap for key, cap in (
                    ("WARP_CACHE_PATH", 128 * 1024**2),
                    ("CUDA_CACHE_PATH", 64 * 1024**2),
                )):
                    reason = "CACHE_LIMIT"
                if reason is not None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                    break
                time.sleep(2)
        code = process.returncode
        status = "COMPLETE" if reason is None and code == 0 and (output / "train-complete.json").is_file() else "FAILED_NO_RETRY"
    except BaseException as exc:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        reason = f"SUPERVISION_ERROR:{type(exc).__name__}:{exc}"
        code, status = 1, "FAILED_NO_RETRY"
    write_once(output / "terminal.json", dict(status=status, returncode=code,
               reason=reason, started_epoch=start, finished_epoch=time.time(),
               output_bytes=directory_bytes(output), retry_allowed=False))
    if status != "COMPLETE":
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--child", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.child:
        train(root, args.index)
    else:
        supervise(root, args.index)


if __name__ == "__main__":
    main()
