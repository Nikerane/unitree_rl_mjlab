"""One-submission C/W/S/D campaign with externally sealed, shared absolute budgets.

Qualification PASS files are produced by independent review, never this runner.
Training uses existing N observations: S/D escrow state is intentionally unobserved.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

VARIANTS = ("C", "W", "S", "D")
SEEDS = (40, 41, 42)
BOUNDS = (1.0, 1.5)
SPEED_COST = 0.8493676
MAX_UPDATES = 500
TRAINING_BUDGET_SECONDS = 4 * 3600
CAMPAIGN_BUDGET_SECONDS = 6 * 3600
PRELAUNCH_BUDGET_SECONDS = 2 * 3600
MAX_CONCURRENT_CELLS = 12
QUEUE_SKEW_SECONDS = 45 * 60
BACKUP_RESERVE_SECONDS = 15 * 60
MARGIN = 1.25
EVALUATION_PHASES = ("evaluation96", "evaluation384-1", "evaluation384-2")
LIMITATION = "S/D event eligibility and escrow are absent from unchanged N observations; no strict Markov claim."


def source_identity():
    from scripts.vega_spline_speed_curriculum import source_identity as identify
    return identify()


def tasks():
    import src.tasks  # noqa: F401
    from src.tasks.hammer.mdp.spline_learning_variants import TASKS
    return TASKS


def run_spec(index, *, iterations=MAX_UPDATES, worlds=1024):
    if type(index) is not int or index not in range(12):
        raise ValueError("cell index must be 0..11")
    if type(iterations) is not int or not 2 <= iterations <= MAX_UPDATES:
        raise ValueError("require 2..500 updates")
    if type(worlds) is not int or worlds < 1:
        raise ValueError("worlds must be positive")
    arm = VARIANTS[index % 4]
    return dict(variant=arm, seed=SEEDS[index // 4], worlds=worlds, iterations=iterations,
                spline_path_weight=-1.0 if arm == "W" else -0.2,
                onset_fraction={"C": 1.0, "W": 1.0, "S": .2, "D": 0.0}[arm],
                speed_mode="policy", gain_mode="variable", fresh_initialization=True,
                reward_state_observed=False, partial_observability_limitation=LIMITATION)


def training_config(spec):
    from scripts.train import TrainConfig
    task = tasks()[spec["variant"]]
    if spec.get("task", task) != task:
        raise ValueError("cell task identity differs from the registered treatment")
    cfg = replace(TrainConfig.from_task(task), sampled_pd500=True,
                  sampled_pd500_gain_mode="variable", speed_bounds=BOUNDS,
                  speed_cost=SPEED_COST, speed_mode="policy", qualification_checkpoint=None,
                  enable_nan_guard=True)
    if cfg.env.rewards["spline_path_cost"].weight != spec["spline_path_weight"]:
        raise ValueError("registered spline reward differs from the cell")
    cfg.env.scene.num_envs = spec["worlds"]
    cfg.agent.seed = spec["seed"]
    cfg.agent.max_iterations = spec["iterations"]
    cfg.agent.resume = False
    cfg.agent.save_interval = 1
    cfg.agent.logger = "tensorboard"
    return cfg


def checkpoint_indices(updates):
    if type(updates) is not int or not 2 <= updates <= MAX_UPDATES:
        raise ValueError("require 2..500 updates")
    return tuple(sorted({0, updates - 1, *[n - 1 for n in (100, 250, 500) if n <= updates]}))


def _finite(value, *, positive=False):
    return (type(value) in (int, float) and math.isfinite(value)
            and (value > 0 if positive else value >= 0))


def budget_estimate(update_seconds, *, initialization_s_per_cell, reload_s_per_checkpoint,
                    evaluation_96_s_per_cell, evaluation_384_repeat_seconds, backup_s):
    if len(update_seconds) != 4 or len(evaluation_384_repeat_seconds) != 2:
        raise ValueError("four arm timings and two actual final evaluation timings required")
    positive = [*update_seconds, reload_s_per_checkpoint, evaluation_96_s_per_cell,
                *evaluation_384_repeat_seconds]
    if not all(_finite(v, positive=True) for v in positive) or not all(
            _finite(v) for v in (initialization_s_per_cell, backup_s)):
        raise ValueError("finite measured timings required")
    training = max(update_seconds) * MAX_UPDATES * MARGIN
    initialization = initialization_s_per_cell * MARGIN
    reload = 3 * reload_s_per_checkpoint * MARGIN
    evaluation = (3 * evaluation_96_s_per_cell + sum(evaluation_384_repeat_seconds)) * MARGIN
    backup = max(backup_s, BACKUP_RESERVE_SECONDS)
    training_cell = training + initialization
    campaign_cell = training_cell + reload + evaluation + backup
    return dict(cells=12, waves=1, max_concurrent_gpus=12, max_updates=500,
                training_seconds=training, initialization_seconds=initialization,
                strict_reload_seconds=reload, evaluation_seconds=evaluation,
                backup_seconds=backup, queue_skew_seconds=QUEUE_SKEW_SECONDS,
                throughput_margin=MARGIN, development_evaluations=3, final_evaluations=2,
                # Continuous training precedes evaluations in the single submitted wave.
                prior_wave_evaluation_seconds=0,
                training_cell_seconds=training_cell, campaign_cell_seconds=campaign_cell,
                training_deadline_projection_seconds=training_cell + QUEUE_SKEW_SECONDS,
                wall_seconds=campaign_cell + QUEUE_SKEW_SECONDS,
                training_budget_seconds=TRAINING_BUDGET_SECONDS,
                campaign_budget_seconds=CAMPAIGN_BUDGET_SECONDS,
                feasible=(training_cell + QUEUE_SKEW_SECONDS <= TRAINING_BUDGET_SECONDS
                          and campaign_cell + QUEUE_SKEW_SECONDS <= CAMPAIGN_BUDGET_SECONDS))


def budget_from_records(records):
    benchmarks = [records[f"benchmark/{arm}/completion.json"] for arm in VARIANTS]
    updates = [max(row["total_s"] for row in record["training_only_timings"])
               for record in benchmarks]
    return budget_estimate(updates,
        initialization_s_per_cell=max(r["initialization_and_save_seconds"] for r in benchmarks),
        reload_s_per_checkpoint=max(r["reload_seconds"] for r in benchmarks),
        evaluation_96_s_per_cell=max(records[f"evaluation96/{a}/timing.json"]["seconds"] for a in VARIANTS),
        evaluation_384_repeat_seconds=tuple(max(records[f"evaluation384-{repeat}/{a}/timing.json"]["seconds"]
                                               for a in VARIANTS) for repeat in (1, 2)),
        backup_s=BACKUP_RESERVE_SECONDS)


def evaluation_command(spec, checkpoint, output, updates, *, smoke=False, final_repeat=None):
    if final_repeat is not None and (updates != 500 or final_repeat not in (1, 2) or smoke):
        raise ValueError("final evaluation repeats exist only at update 500")
    if not smoke and updates not in (100, 250, 500):
        raise ValueError("evaluation requires checkpoint 100, 250 or 500")
    # Qualification trains a small policy, then completes a balanced first-episode
    # cohort. The evaluator's 64-transition smoke mode cannot meet that contract.
    worlds, seed = (24, 20261010) if smoke else ((384, 20261012) if final_repeat else (96, 20261011))
    command = [sys.executable, "scripts/evaluate_impact_speed.py", "--task", spec["task"],
               "--checkpoint", str(checkpoint), "--speed-bounds", "1.0", "1.5",
               "--speed-cost", str(SPEED_COST), "--seed", str(seed), "--num-envs", str(worlds),
               "--mode", "policy", "--output", str(output),
               "--device", "cuda:0", "--sampled-pd500", "--sampled-pd500-gain-mode", "variable",
               "--measurement-protocol", "common-window"]
    command.append("--balanced-routes")
    command.append("--contact-safety-summary")
    return command


def _read(root, relative):
    return json.loads((root / relative).read_text())


def _inside(root, relative):
    path = root / relative
    if not isinstance(relative, str) or root.resolve() not in path.resolve().parents:
        raise ValueError("evidence path escapes campaign")
    return path


def _hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, record, *, exclusive=False):
    """Atomic publish; O_EXCL-style linking avoids exposing half-written clocks."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".record-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(record, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if exclusive:
            os.link(temporary, path)
        else:
            os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _require_pass(record, identity, label):
    if record.get("gate") != "PASS" or record.get("source_identity") != identity:
        raise ValueError(f"{label}: source-matched PASS required")


def evaluation_evidence(root, directory, *, task, checkpoint_sha256, attempts, seed):
    """Validate the evaluator's raw first-attempt identities, including strict reload."""
    folder = _inside(root, directory)
    summary = _read(folder, "summary.json")
    if (summary.get("task") != task or summary.get("seed") != seed
            or summary.get("checkpoint_sha256") != checkpoint_sha256
            or len(summary.get("conditions", [])) != 1):
        raise ValueError("evaluation evidence task/checkpoint/cohort identity differs")
    condition = summary["conditions"][0]
    hashes = condition.get("reset_identity", {}).get("physical_reset_hashes", [])
    routes = condition.get("first_episode_route_signs", [])
    if (len(hashes) != attempts or any(not isinstance(h, str) or not re.fullmatch(r"[0-9a-f]{64}", h) for h in hashes)
            or routes != [i % 3 - 1 for i in range(attempts)]
            or condition.get("balanced_routes") is not True
            or condition.get("checkpoint_transfer", {}).get("exact_impact_speed_contract_validated") is not True):
        raise ValueError("evaluation raw reset/strict reload evidence incomplete")
    rows = [json.loads(line) for line in (folder / "episodes.jsonl").read_text().splitlines() if line]
    rows = sorted((r for r in rows if r.get("episode") == 0), key=lambda r: r["world"])
    if ([r.get("world") for r in rows] != list(range(attempts))
            or [r.get("physical_reset_hash") for r in rows] != hashes
            or [r.get("route_sign") for r in rows] != routes):
        raise ValueError("evaluation first-attempt raw reset identities differ")
    evidence = {str(path.relative_to(root)): _hash(path) for path in sorted(folder.rglob("*")) if path.is_file()}
    return dict(evidence_sha256=evidence, physical_reset_hashes=hashes, route_signs=routes,
                evaluation_directory=directory, task=task, checkpoint_sha256=checkpoint_sha256)


def _sealed_evaluation(root, record, evidence, *, attempts, seed):
    raw = evaluation_evidence(root, record["evaluation_directory"], task=record["task"],
        checkpoint_sha256=record["checkpoint_sha256"], attempts=attempts, seed=seed)
    if record.get("evidence_sha256") != raw["evidence_sha256"] or any(
            evidence.get(path) != digest for path, digest in raw["evidence_sha256"].items()):
        raise ValueError("evaluation raw evidence is not bound to the external seal")
    return raw["physical_reset_hashes"], raw["route_signs"]


def require_gates(root, identity):
    require_campaign_running(root)
    _require_pass(_read(root, "STARTUP_PASS.json"), identity, "startup")
    seal = _read(root, "QUALIFICATION_PASS.json")
    _require_pass(seal, identity, "qualification")
    if (seal.get("external_seal") is not True or seal.get("variants") != list(VARIANTS)
            or seal.get("seeds") != list(SEEDS) or seal.get("max_concurrent_gpus") != 12):
        raise ValueError("external qualification does not identify the approved matrix")
    required = {"PRETRAINING_GATES_PASS.json", "startup/manifest.json", "qualification-tests.xml",
                "runtime.json", "seed-catalogue.json", "observation-review.json", "prelaunch-completion.json"}
    for arm in VARIANTS:
        required |= {f"smoke/{arm}/completion.json", f"benchmark/{arm}/completion.json"}
        required |= {f"{phase}/{arm}/timing.json" for phase in EVALUATION_PHASES}
    evidence = seal.get("evidence_sha256", {})
    if not required <= evidence.keys():
        raise ValueError("qualification evidence manifest is incomplete")
    records = {}
    for relative, digest in evidence.items():
        path = _inside(root, relative)
        if _hash(path) != digest:
            raise ValueError(f"qualification evidence changed: {relative}")
        if path.suffix == ".json":
            records[relative] = json.loads(path.read_text())
    for relative in required - {"qualification-tests.xml"}:
        _require_pass(records[relative], identity, relative)
    pretraining = records["PRETRAINING_GATES_PASS.json"]
    if (pretraining.get("reward_phases") != list("ABCDEFGHIJKLM")
            or any(pretraining.get(key) is not True for key in
                   ("contact_sensor_passed", "reward_setup_passed", "scoped_tests_passed"))
            or not pretraining.get("validator_profile_applicability")
            or not pretraining.get("logs") or not set(pretraining["logs"]) <= evidence.keys()):
        raise ValueError("pretraining validation gates or log evidence incomplete")
    startup = records["startup/manifest.json"]
    if any(startup.get(key) is not True for key in
           ("reset_pose_hold_passed", "route_reset_identity_passed", "observer_neutrality_passed")):
        raise ValueError("startup hold/reset/observer qualification incomplete")
    review = records["observation-review.json"]
    if (review.get("observation_contract_review_passed") is not True
            or review.get("reward_state_observed") is not False
            or not review.get("partial_observability_limitation")):
        raise ValueError("unchanged observation contract review required")
    catalogue = records["seed-catalogue.json"]
    if catalogue.get("seeds") != list(SEEDS) or catalogue.get("unused") is not True:
        raise ValueError("fresh seed catalogue qualification required")
    if not records["runtime.json"].get("packages"):
        raise ValueError("runtime dependency identity required")
    prelaunch = records["prelaunch-completion.json"]
    duration = prelaunch.get("allocated_wall_seconds")
    if (not _finite(duration, positive=True) or duration > PRELAUNCH_BUDGET_SECONDS
            or type(prelaunch.get("max_concurrent_gpus")) is not int
            or not 1 <= prelaunch["max_concurrent_gpus"] <= 4
            or prelaunch.get("clock_origin") != "first_prelaunch_Slurm_allocation"):
        raise ValueError("prelaunch allocation budget contract differs")
    cases = list(ET.parse(root / "qualification-tests.xml").iter("testcase"))
    if (not cases or any(list(c) for c in cases if any(ch.tag in ("failure", "error", "skipped") for ch in c))
            or not any(("wrong_arm_reload" in c.get("name", "")
                        or "live_arm_contracts_reload_only_own_rewards_and_keep_n_observations" in c.get("name", ""))
                       for c in cases)):
        raise ValueError("qualification tests must pass, including live wrong-arm reload")
    reset_cohorts = {}
    for arm in VARIANTS:
        smoke = records[f"smoke/{arm}/completion.json"]
        if (smoke.get("variant") != arm or smoke.get("status") != "smoke_pass"
                or smoke.get("worlds") != 32 or smoke.get("iterations") != 2
                or smoke.get("wrong_arm_reload_rejected") is not True or not smoke.get("checkpoints")):
            raise ValueError(f"{arm}: smoke and wrong-arm reload incomplete")
        smoke_identity = _sealed_evaluation(root, smoke, evidence, attempts=24, seed=20261010)
        if reset_cohorts.setdefault("smoke", smoke_identity) != smoke_identity:
            raise ValueError("smoke physical reset identities differ between arms")
        for checkpoint in smoke["checkpoints"]:
            path = checkpoint.get("path")
            if (path not in evidence or checkpoint.get("checkpoint_sha256") != evidence[path]
                    or checkpoint.get("strict_reload", {}).get("strict_reload") != "passed"):
                raise ValueError(f"{arm}: checkpoint identity/strict reload incomplete")
        benchmark = records[f"benchmark/{arm}/completion.json"]
        timings = benchmark.get("training_only_timings", [])
        if (benchmark.get("variant") != arm or benchmark.get("status") != "benchmark_pass"
                or benchmark.get("worlds") != 1024 or benchmark.get("iterations", 0) < 5
                or len(timings) != benchmark["iterations"]
                or any(not _finite(t.get("total_s"), positive=True) for t in timings)):
            raise ValueError(f"{arm}: exact 1024-environment benchmark required")
        for phase in EVALUATION_PHASES:
            timing = records[f"{phase}/{arm}/timing.json"]
            attempts = 96 if phase == "evaluation96" else 384
            repeat = None if attempts == 96 else int(phase[-1])
            if (timing.get("variant") != arm or timing.get("attempts") != attempts
                    or timing.get("repeat") != repeat or timing.get("completed") is not True
                    or timing.get("seed") != (20261011 if attempts == 96 else 20261012)
                    or timing.get("normalizer_protocol") != "fresh_process_strict_checkpoint_reload"
                    or not _finite(timing.get("seconds"), positive=True)):
                raise ValueError(f"{arm}: exact cohort timing incomplete")
            reset_identity = _sealed_evaluation(root, timing, evidence, attempts=attempts,
                seed=20261011 if attempts == 96 else 20261012)
            if reset_cohorts.setdefault(attempts, reset_identity) != reset_identity:
                raise ValueError("same-cohort physical reset identities differ between arms/repetitions")
    budget = budget_from_records(records)
    if seal.get("budget_estimate") != budget or not budget["feasible"]:
        raise ValueError("qualification budget differs from measured evidence or exceeds deadlines")
    verify_backup(root, identity, evidence)
    return budget


def verify_backup(root, identity, evidence):
    record = _read(root, "BACKUP_PASS.json")
    _require_pass(record, identity, "backup")
    destination = Path(record["destination"]).resolve()
    if (destination == root.resolve() or root.resolve() in destination.parents
            or destination in root.resolve().parents):
        raise ValueError("backup destination must be independent of the campaign")
    inventory = record.get("sha256", {})
    required = dict(evidence)
    if not identity.get("files") or not any("/assets/" in name for name in identity["files"]):
        raise ValueError("source identity must include actual source and external assets")
    for name, digest in identity["files"].items():
        path = (root / "source" / name).resolve()
        if root.resolve() not in path.parents:
            raise ValueError("source identity path escapes campaign")
        required[str(path.relative_to(root.resolve()))] = digest
    for relative, digest in required.items():
        original, copied = _inside(root, relative), _inside(destination, relative)
        if (inventory.get(relative) != digest or _hash(original) != digest or _hash(copied) != digest
                or original.samefile(copied)):
            raise ValueError(f"independent backup missing or changed: {relative}")


def record_allocation(root, epoch, phase, *, now=None):
    now = time.time() if now is None else now
    if not _finite(epoch, positive=True) or epoch > now:
        raise ValueError("allocation epoch must be finite, positive and no later than now")
    if phase not in ("main", "prelaunch"):
        raise ValueError("unknown allocation phase")
    main = phase == "main"
    path = root / ("campaign-start.json" if main else "prelaunch-start.json")
    record = dict(epoch=epoch, budget_seconds=CAMPAIGN_BUDGET_SECONDS if main else PRELAUNCH_BUDGET_SECONDS,
                  clock_origin=f"first_{'training' if main else 'prelaunch'}_Slurm_allocation")
    record["campaign_deadline_epoch"] = epoch + record["budget_seconds"]
    if main:
        record.update(training_reserve_seconds=TRAINING_BUDGET_SECONDS,
                      training_deadline_epoch=epoch + TRAINING_BUDGET_SECONDS)
    try:
        write_json(path, record, exclusive=True)
    except FileExistsError:
        existing = _read(root, path.name)
        if epoch < existing["epoch"]:
            raise ValueError("earlier allocation discovered; shared clock must not be silently reset")
    return campaign_start(root) if main else prelaunch_start(root)


def _clock(root, *, main):
    record = _read(root, "campaign-start.json" if main else "prelaunch-start.json")
    epoch = record.get("epoch")
    budget = CAMPAIGN_BUDGET_SECONDS if main else PRELAUNCH_BUDGET_SECONDS
    origin = f"first_{'training' if main else 'prelaunch'}_Slurm_allocation"
    if not _finite(epoch, positive=True) or epoch > time.time():
        raise ValueError("campaign clock epoch invalid")
    if (record.get("budget_seconds") != budget or record.get("clock_origin") != origin
            or record.get("campaign_deadline_epoch") != epoch + budget
            or (main and (record.get("training_reserve_seconds") != TRAINING_BUDGET_SECONDS
                          or record.get("training_deadline_epoch") != epoch + TRAINING_BUDGET_SECONDS))):
        raise ValueError("campaign clock contract drift")
    return float(epoch)


def campaign_start(root):
    return _clock(root, main=True)


def prelaunch_start(root):
    return _clock(root, main=False)


def cell_fits_budget(start, budget, *, now=None):
    now = time.time() if now is None else now
    return (now + budget["training_cell_seconds"] <= start + TRAINING_BUDGET_SECONDS
            and now + budget["campaign_cell_seconds"] <= start + CAMPAIGN_BUDGET_SECONDS)


class TrainingBudgetReached(RuntimeError):
    pass


class CampaignStopped(RuntimeError):
    pass


def require_campaign_running(root):
    if root is not None and (root / "STOP.json").exists():
        raise CampaignStopped("campaign stopped; preserve partial evidence")


def stop_campaign(root, error, **context):
    try:
        write_json(root / "STOP.json", dict(epoch=time.time(), error_type=type(error).__name__,
                   error=str(error), **context), exclusive=True)
    except FileExistsError:
        pass


def run_evaluation(command, *, campaign=None, deadline=None):
    def remaining():
        require_campaign_running(campaign)
        value = None if deadline is None else deadline - time.time()
        if value is not None and value <= 0:
            raise subprocess.TimeoutExpired(command, 0)
        return value
    remaining()
    process = subprocess.Popen(command)
    try:
        while True:
            left = remaining()
            try:
                code = process.wait(timeout=.25 if left is None else min(.25, left))
            except subprocess.TimeoutExpired:
                continue
            remaining()
            if code:
                raise subprocess.CalledProcessError(code, command)
            return
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def submit_once(root, identity):
    """An ambiguous sbatch outcome consumes the one submission; never retry it."""
    require_gates(root, identity)
    seal_digest = _hash(root / "QUALIFICATION_PASS.json")
    ack_path = root / "SUBMISSION_ACK.json"
    if ack_path.exists():
        ack = _read(root, ack_path.name)
        if ack.get("source_identity") != identity or ack.get("qualification_sha256") != seal_digest:
            raise ValueError("existing submission identity differs")
        return ack
    intent = dict(source_identity=identity, qualification_sha256=seal_digest, requested_epoch=time.time(),
                  array="0-11%12", campaign=str(root.resolve()))
    try:
        write_json(root / "SUBMISSION_INTENT.json", intent, exclusive=True)
    except FileExistsError as exc:
        raise RuntimeError("submission already attempted; outcome uncertain, reconcile without resubmitting") from exc
    (root / "logs").mkdir(exist_ok=True)
    command = ["sbatch", "--parsable", "--array=0-11%12", "--no-requeue",
               f"--output={root}/logs/train-%A_%a.out", f"--error={root}/logs/train-%A_%a.err",
               str(root / "source/scripts/slurm/vega_z1_followthrough.sbatch"), str(root), "train"]
    result = subprocess.run(command, check=True, text=True, capture_output=True)
    response = result.stdout.strip()
    if not re.fullmatch(r"[1-9][0-9]*(?:;[^\s;]+)?", response):
        raise RuntimeError("submission outcome uncertain; invalid sbatch acknowledgement, do not resubmit")
    ack = dict(intent, job_id=response.split(";")[0], response=response, acknowledged_epoch=time.time())
    write_json(ack_path, ack, exclusive=True)
    return ack


@contextmanager
def bounded_checkpoint_saves(indices, *, deadline, campaign):
    from src.tasks.hammer.rl.runner import HammerOnPolicyRunner
    original = HammerOnPolicyRunner.save
    def save(runner, path, infos=None):
        require_campaign_running(campaign)
        if time.time() >= deadline:
            raise TrainingBudgetReached("shared training deadline reached")
        match = re.fullmatch(r"model_(\d+)\.pt", Path(path).name)
        if match is None:
            raise ValueError("unexpected checkpoint filename")
        if int(match.group(1)) in indices:
            original(runner, path, infos)
    HammerOnPolicyRunner.save = save
    try:
        yield
    finally:
        HammerOnPolicyRunner.save = original


def training_worker_command(campaign, index, phase):
    if phase not in ("train", "smoke", "benchmark"):
        raise ValueError("unknown training phase")
    run_spec(index)
    return [sys.executable, "-m", "scripts.z1_followthrough_campaign", "--phase", "training-only",
            "--training-phase", phase, "--index", str(index), "--campaign", str(campaign)]


def _cell_spec(index, phase):
    if phase != "train" and index not in range(4):
        raise ValueError("qualification index must be 0..3")
    return run_spec(index, iterations=500 if phase == "train" else 2 if phase == "smoke" else 5,
                    worlds=32 if phase == "smoke" else 1024)


def _cell_output(campaign, spec, phase):
    label = f"{spec['variant']}-seed{spec['seed']}" if phase == "train" else spec["variant"]
    return campaign / ("runs" if phase == "train" else phase) / label


def train_worker(campaign, index, phase):
    """Independent process lets the supervisor enforce +4h even during an update."""
    from scripts.train import run_train
    spec = _cell_spec(index, phase)
    identity = source_identity()
    if phase == "train":
        require_gates(campaign, identity)
    else:
        _require_pass(_read(campaign, "PRETRAINING_GATES_PASS.json"), identity, "pretraining")
    start = campaign_start(campaign) if phase == "train" else prelaunch_start(campaign)
    deadline = start + (TRAINING_BUDGET_SECONDS if phase == "train" else PRELAUNCH_BUDGET_SECONDS)
    with bounded_checkpoint_saves(checkpoint_indices(spec["iterations"]), deadline=deadline, campaign=campaign):
        try:
            run_train(tasks()[spec["variant"]], training_config(spec), _cell_output(campaign, spec, phase) / "train")
        except TrainingBudgetReached:
            return


def run_cell(spec, output, *, phase, campaign):
    import torch
    from scripts.vega_spline_overnight import training_timings
    from scripts.vega_three_route_impact_campaign import _selector_preflight
    identity = source_identity()
    main = phase == "train"
    start = campaign_start(campaign) if main else prelaunch_start(campaign)
    deadline = start + (CAMPAIGN_BUDGET_SECONDS if main else PRELAUNCH_BUDGET_SECONDS)
    training_deadline = start + (TRAINING_BUDGET_SECONDS if main else PRELAUNCH_BUDGET_SECONDS)
    output.mkdir(parents=True, exist_ok=False)
    spec = dict(spec, task=tasks()[spec["variant"]])
    write_json(output / "manifest.json", dict(spec, source_identity=identity, start_epoch=start,
        training_deadline_epoch=training_deadline, campaign_deadline_epoch=deadline,
        checkpoint_updates=[100, 250, 500], development_cohort={"attempts": 96, "seed": 20261011},
        final_cohort={"attempts": 384, "seed": 20261012, "repetitions": 2},
        normalizer_protocol="fresh_process_strict_checkpoint_reload"))
    if main and not cell_fits_budget(start, require_gates(campaign, identity)):
        write_json(output / "completion.json", dict(spec, status="budget_not_started", source_identity=identity))
        return
    if time.time() >= training_deadline:
        write_json(output / "completion.json", dict(spec, status="budget_not_started", source_identity=identity))
        return
    began = time.time()
    training_dir = output / "train"
    budget_hit = False
    try:
        index = SEEDS.index(spec["seed"]) * 4 + VARIANTS.index(spec["variant"])
        run_evaluation(training_worker_command(campaign, index, phase), campaign=campaign,
                       deadline=training_deadline - 5)
    except subprocess.TimeoutExpired:
        budget_hit = True
    seconds = time.time() - began
    try:
        timings = training_timings(training_dir)
    except ValueError:
        if not budget_hit:
            raise
        timings = []
    checkpoints = []
    wrong_arm_rejections = []
    smoke_evidence = {}
    reload_seconds = 0.0
    eval_updates = [100, 250, 500] if main else [spec["iterations"]]
    for updates in eval_updates:
        require_campaign_running(campaign)
        checkpoint = training_dir / f"model_{updates - 1}.pt"
        if not checkpoint.exists():
            continue
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        contract = (payload.get("infos") or {}).get("impact_speed_contract")
        if payload.get("iter") != updates - 1 or not isinstance(contract, dict):
            raise ValueError("checkpoint update/runtime contract identity differs")
        if time.time() >= deadline:
            break
        began_reload = time.time()
        reloaded = _selector_preflight(checkpoint, spec, task=spec["task"], speed_bounds=BOUNDS,
            speed_cost=SPEED_COST, config_builder=training_config)
        reload_seconds = max(reload_seconds, time.time() - began_reload)
        row = dict(completed_updates=updates, path=str(checkpoint.relative_to(campaign)),
                   checkpoint_sha256=_hash(checkpoint), runtime_contract=contract, strict_reload=reloaded,
                   evaluations=[])
        checkpoints.append(row)
        if phase == "smoke":
            for other in VARIANTS:
                if other == spec["variant"]:
                    continue
                wrong = dict(run_spec(VARIANTS.index(other), iterations=2, worlds=32), task=tasks()[other])
                try:
                    _selector_preflight(checkpoint, wrong, task=wrong["task"], speed_bounds=BOUNDS,
                        speed_cost=SPEED_COST, config_builder=training_config)
                except ValueError as exc:
                    if "checkpoint metadata mismatch" not in str(exc):
                        raise
                    wrong_arm_rejections.append(dict(variant=other, error=str(exc)))
                else:
                    raise ValueError(f"{spec['variant']} checkpoint incorrectly reloaded as {other}")
        write_json(output / "checkpoints.json", checkpoints)
        if phase == "benchmark":
            continue
        repeats = [None, 1, 2] if main and updates == 500 else [None]
        for repeat in repeats:
            label = f"eval-{updates}" + (f"-final-{repeat}" if repeat else "-development")
            eval_output = output / label
            began_eval = time.time()
            try:
                run_evaluation(evaluation_command(spec, checkpoint, eval_output, updates,
                    smoke=phase == "smoke", final_repeat=repeat), campaign=campaign, deadline=deadline)
            except (subprocess.TimeoutExpired, CampaignStopped) as exc:
                write_json(output / f"{label}-incomplete.json", dict(censored=True,
                    reason=str(exc), partial_evaluation_directory=str(eval_output)))
                if isinstance(exc, CampaignStopped):
                    raise
                break
            row["evaluations"].append(dict(label=label, seconds=time.time() - began_eval))
            raw = evaluation_evidence(campaign, str(eval_output.relative_to(campaign)),
                task=spec["task"], checkpoint_sha256=row["checkpoint_sha256"],
                attempts=24 if phase == "smoke" else 384 if repeat else 96,
                seed=20261010 if phase == "smoke" else 20261012 if repeat else 20261011)
            row["evaluations"][-1].update(raw)
            if phase == "smoke":
                smoke_evidence = raw
            write_json(output / "checkpoints.json", checkpoints)
    if source_identity() != identity:
        raise ValueError("source/assets changed during cell")
    expected = 5 if main else 1
    count = sum(len(r["evaluations"]) for r in checkpoints)
    passed = len(timings) == spec["iterations"] and (phase == "benchmark" or count == expected)
    status = ("completed" if main else f"{phase}_pass") if passed else "budget_incomplete"
    write_json(output / "completion.json", dict(spec, source_identity=identity,
        gate="PASS" if passed else "INCOMPLETE", status=status, training_seconds=seconds,
        training_only_timings=timings, initialization_and_save_seconds=max(0, seconds - sum(t["total_s"] for t in timings)),
        training_budget_hit=budget_hit, reload_seconds=reload_seconds, checkpoints=checkpoints,
        wrong_arm_reload_rejected=len(wrong_arm_rejections) == 3,
        wrong_arm_rejections=wrong_arm_rejections, **{k: v for k, v in smoke_evidence.items() if k != "task"}))


def benchmark_evaluation(root, phase, index, checkpoint=None):
    if index not in range(4):
        raise ValueError("qualification index must be 0..3")
    spec = run_spec(index)
    spec["task"] = tasks()[spec["variant"]]
    identity = source_identity()
    repeat = None if phase == "evaluation96" else int(phase[-1])
    checkpoint = checkpoint or root / f"smoke/{spec['variant']}/train/model_1.pt"
    output = root / phase / spec["variant"]
    output.mkdir(parents=True, exist_ok=False)
    began = time.time()
    run_evaluation(evaluation_command(spec, checkpoint, output / "evaluation", 500,
        final_repeat=repeat), campaign=root, deadline=prelaunch_start(root) + PRELAUNCH_BUDGET_SECONDS)
    if source_identity() != identity:
        raise ValueError("source/assets changed during evaluator timing")
    raw = evaluation_evidence(root, str((output / "evaluation").relative_to(root)),
        task=spec["task"], checkpoint_sha256=_hash(checkpoint), attempts=96 if repeat is None else 384,
        seed=20261011 if repeat is None else 20261012)
    write_json(output / "timing.json", dict(gate="PASS", source_identity=identity,
        variant=spec["variant"], attempts=96 if repeat is None else 384, repeat=repeat,
        seed=20261011 if repeat is None else 20261012, completed=True, seconds=time.time() - began,
        normalizer_protocol="fresh_process_strict_checkpoint_reload", **raw))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=("smoke", "benchmark", "train", "training-only", "submit", *EVALUATION_PHASES))
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--training-phase", choices=("train", "smoke", "benchmark"))
    args = parser.parse_args(argv)
    try:
        require_campaign_running(args.campaign)
        if args.phase == "submit":
            print(json.dumps(submit_once(args.campaign, source_identity())))
        elif args.phase == "training-only":
            if args.training_phase is None:
                raise ValueError("worker requires the original training phase")
            train_worker(args.campaign, args.index, args.training_phase)
        elif args.phase in EVALUATION_PHASES:
            benchmark_evaluation(args.campaign, args.phase, args.index, args.checkpoint)
        else:
            spec = _cell_spec(args.index, args.phase)
            run_cell(spec, _cell_output(args.campaign, spec, args.phase), phase=args.phase, campaign=args.campaign)
    except subprocess.TimeoutExpired as exc:
        # Deadline censoring is distinct from numerical/integrity failure.
        write_json(args.campaign / f"{args.phase}-{args.index}-budget-incomplete.json",
                   dict(censored=True, reason=str(exc)))
    except Exception as exc:
        stop_campaign(args.campaign, exc, phase=args.phase, index=args.index)
        raise


if __name__ == "__main__":
    main()
