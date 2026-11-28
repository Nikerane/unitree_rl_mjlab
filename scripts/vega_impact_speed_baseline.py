"""Run one bounded common-window autonomous-policy baseline per pinned checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys


TASK = "Unitree-Z1-Hammer-Quintic-ThreeStarts-ImpactSpeed"
BOUNDS = (1.5, 2.2)
SPEED_COST = 0.8493676
EVALUATION_SEED = 20260928
EVALUATION_WORLDS = 384
VELOCITY_LIMIT = 3.1415
CAPS_NMS = [0.369, 0.246, 0.738, 0.369, 0.246, 0.0164]
LOAD_SIGNAL = (
    "per-physics SubstepImpulseAccumulator.impulse: "
    "max(current rolling Lambda, current control-step peak)"
)
CHECKPOINTS = (
    {"run_index": 1, "seed": 10,
     "expected_sha256": "5d106461e602fbbfe5a1ab9c97b4d860298bfb3760ec6384a3fdb1dc3eb43f54"},
    {"run_index": 3, "seed": 11,
     "expected_sha256": "89cd86ca904854a39143a173e0a77217ed5b82710b509b0b90a696dd07dcd689"},
    {"run_index": 5, "seed": 12,
     "expected_sha256": "bdb0bc0a7c4445a29b2b75fb06b654d30c44627a07b8bdfaaef9276d36ac1ead"},
)


def checkpoint_spec(index: int) -> dict:
    if isinstance(index, bool) or not isinstance(index, int) or index not in range(len(CHECKPOINTS)):
        raise ValueError("array index must be 0..2")
    return dict(CHECKPOINTS[index])


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def evaluation_command(checkpoint: Path, output: Path,
                       evaluator_script: Path) -> list[str]:
    return [
        sys.executable, str(evaluator_script),
        "--task", TASK,
        "--checkpoint", str(checkpoint),
        "--speed-bounds", str(BOUNDS[0]), str(BOUNDS[1]),
        "--speed-cost", str(SPEED_COST),
        "--seed", str(EVALUATION_SEED),
        "--num-envs", str(EVALUATION_WORLDS),
        "--mode", "policy",
        "--output", str(output),
        "--device", "cuda:0",
        "--sampled-pd500", "--sampled-pd500-gain-mode", "variable",
        "--measurement-protocol", "common-window",
        "--contact-safety-summary",
    ]


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _close(actual, expected, label: str) -> None:
    _require(type(actual) in (int, float) and math.isfinite(actual)
             and math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12),
             f"{label}: expected {expected}, got {actual}")


def validate_summary(summary: dict, expected_checkpoint_hash: str,
                     expected_worlds: int | None = None) -> None:
    """Refuse any evaluator summary that expands or changes the frozen run."""
    expected_worlds = EVALUATION_WORLDS if expected_worlds is None else expected_worlds
    try:
        if (summary.get("task") != TASK or summary.get("seed") != EVALUATION_SEED
                or summary.get("actor_status") != "checkpoint"
                or summary.get("mode") != "policy"
                or summary.get("learning_updates") != 0
                or summary.get("checkpoint_sha256") != expected_checkpoint_hash
                or summary.get("contact_safety_summary_enabled") is not True
                or summary.get("comparisons") != []):
            raise ValueError("summary identity, no-learning, or single-policy contract differs")
        conditions = summary.get("conditions")
        if not isinstance(conditions, list) or len(conditions) != 1:
            raise ValueError("baseline must contain one autonomous policy condition")
        condition = conditions[0]
        if (condition.get("goal_mps") is not None
                or condition.get("condition_role") != "single_condition"):
            raise ValueError("baseline must not use an external speed target")
        contract = condition["contract"]
        sampled = contract["sampled_pd"]
        cat = contract["safety"]["cat_soft"]
        measurement = condition["measurement"]
        if (contract["speed_mode"] != "policy"
                or contract["speed_bounds_mps"] != list(BOUNDS)
                or contract["controller_identity"] != "sampled_vic500_v1"
                or contract["action_type"] != "joint_position_variable_impedance_sampled_pd"
                or sampled["version"] != "variable_impedance_pd500_v1"
                or sampled["gain_mode"] != "variable"
                or cat["imp_limit"] != CAPS_NMS
                or cat["use_vel"] is not True or cat["use_impulse"] is not True
                or cat["vel_detection"] != "substep"
                or contract["safety"]["substep_impulse"]["event_window_substeps"] != 200):
            raise ValueError("controller or configured safety limits differ")
        _close(contract["speed_cost"]["coefficient"], SPEED_COST, "speed cost")
        _close(cat["limit"], VELOCITY_LIMIT, "joint-velocity limit")
        _close(cat["imp_max_p"], 0.2, "impulse dose")
        _close(sampled["physics_dt_s"], 0.00025, "physics cadence")
        _close(sampled["policy_dt_s"], 0.02, "policy cadence")
        if (measurement["protocol"] != "common-window"
                or measurement["success_reset_override"] is not True
                or measurement["required_window_samples"] != 200
                or measurement["path_bins"] != 16
                or measurement["load_signal"] != LOAD_SIGNAL):
            raise ValueError("measurement protocol differs from common-window baseline")
        _close(measurement["physics_dt_s"], 0.00025, "measurement physics cadence")
        _close(measurement["termination_check_cadence_s"], 0.02, "measurement policy cadence")
        _close(measurement["window_duration_s"], 0.05, "measurement window")
        _close(measurement["impulse_dose"], 0.2, "measurement impulse dose")
        selector = condition["selector_validation"]
        if (selector["first_episode_count"] != expected_worlds
                or selector["expected_per_episode"] != 1
                or selector["episodes_with_expected_count"] != expected_worlds
                or selector["total_selections"] != expected_worlds):
            raise ValueError("one terminal-speed selection per first episode was not verified")
        route = condition["route_stratified"]
        counts = route["route_counts"]
        if (route["first_episode_count"] != expected_worlds
                or route["required_route_signs"] != [-1, 0, 1]
                or set(counts) != {"-1", "0", "1"}
                or sum(counts.values()) != expected_worlds
                or any(type(counts[str(sign)]) is not int or counts[str(sign)] <= 0
                       for sign in (-1, 0, 1))):
            raise ValueError("first-episode route coverage differs or one spline is absent")
        if set(route["routes"]) != {"-1", "0", "1"}:
            raise ValueError("route-specific baseline summary is incomplete")
        timing = condition.get("contact_safety_timing")
        observer_hash = timing.get("observer_source_sha256") if isinstance(timing, dict) else None
        if (not isinstance(timing, dict)
                or timing.get("schema_version") != "contact_safety_timing_v1"
                or timing.get("first_episode_count") != expected_worlds
                or timing.get("timed_episode_count") != expected_worlds
                or timing.get("missing_episode_count") != 0
                or not isinstance(observer_hash, str) or len(observer_hash) != 64
                or any(char not in "0123456789abcdef" for char in observer_hash.lower())):
            raise ValueError("first-attempt per-joint safety timing is missing or incomplete")
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("frozen single-policy baseline contract is incomplete") from exc
    except ValueError as exc:
        if "frozen single-policy" in str(exc):
            raise
        raise ValueError(f"frozen single-policy baseline violation: {exc}") from exc


def run_evaluation(index: int, training_campaign: Path, output_root: Path,
                   evaluator_script: Path) -> dict:
    spec = checkpoint_spec(index)
    checkpoint = (Path(training_campaign) / "runs" / f"run-{spec['run_index']}"
                  / "train" / "model_49.pt")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"saved policy checkpoint missing: {checkpoint}")
    checkpoint_hash = file_sha256(checkpoint)
    if checkpoint_hash != spec["expected_sha256"]:
        raise ValueError(f"checkpoint hash mismatch for run-{spec['run_index']}")

    result_dir = Path(output_root) / "evaluations" / f"seed-{spec['seed']}"
    if result_dir.exists():
        raise FileExistsError(f"refusing to overwrite baseline evaluation: {result_dir}")
    result_dir.parent.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(exist_ok=False)
    eval_dir = result_dir / "common-window"
    command = evaluation_command(checkpoint, eval_dir, Path(evaluator_script))
    subprocess.run(command, check=True)
    summary_path = eval_dir / "summary.json"
    episodes_path = eval_dir / "episodes.jsonl"
    if not summary_path.is_file() or not episodes_path.is_file():
        raise FileNotFoundError("policy evaluator did not produce both summary.json and episodes.jsonl")
    summary = json.loads(summary_path.read_text())
    validate_summary(summary, checkpoint_hash)

    timing = summary["conditions"][0]["contact_safety_timing"]
    manifest = {
        "schema_version": "z1_impact_speed_policy_baseline_run_v1",
        "status": "completed",
        "training_run_index": spec["run_index"],
        "training_seed": spec["seed"],
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_hash,
        "runner_sha256": file_sha256(Path(__file__)),
        "evaluator_sha256": file_sha256(evaluator_script),
        "contact_safety_observer_sha256": timing["observer_source_sha256"],
        "evaluation_seed": EVALUATION_SEED,
        "worlds": EVALUATION_WORLDS,
        "measurement_protocol": "common-window",
        "learning_updates": 0,
        "conditions": ["autonomous_policy_selector"],
        "summary": str(summary_path.relative_to(result_dir)),
        "summary_sha256": file_sha256(summary_path),
        "episodes": str(episodes_path.relative_to(result_dir)),
        "episodes_sha256": file_sha256(episodes_path),
    }
    (result_dir / "completion.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True, type=int)
    parser.add_argument("--training-campaign", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--evaluator-script", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        result = run_evaluation(args.index, args.training_campaign, args.output, args.evaluator_script)
    except (OSError, ValueError, subprocess.CalledProcessError, json.JSONDecodeError) as exc:
        print(f"baseline evaluation failed: {exc}", file=sys.stderr, flush=True)
        return 1
    print("Z1_IMPACT_SPEED_BASELINE_COMPLETED", json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
