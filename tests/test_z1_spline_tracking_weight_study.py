"""Bounded matrix and budget tests for the isolated path-weight study."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
import time

import pytest

from scripts.z1_spline_tracking_weight_study import (
    BOUNDS,
    MAX_UPDATES,
    VARIANTS,
    budget_estimate,
    checkpoint_indices,
    evaluation_command,
    require_gates,
    run_spec,
    training_config,
)
from src.tasks.hammer.config.z1.spline_path_weight_cfg import TASKS, WEIGHTS


def test_matrix_has_nine_fresh_matched_cells_and_one_weight_treatment():
    specs = [run_spec(index) for index in range(9)]
    assert VARIANTS == ("1x", "5x", "20x")
    assert {(item["variant"], item["seed"]) for item in specs} == {
        (variant, seed) for variant in VARIANTS for seed in (33, 34, 35)
    }
    assert all(item["iterations"] == MAX_UPDATES == 250 for item in specs)
    assert all(item["worlds"] == 1024 and item["fresh_initialization"] for item in specs)
    assert all(item["task"] == TASKS[item["variant"]] for item in specs)
    assert all(item["spline_path_weight"] == WEIGHTS[item["variant"]] for item in specs)
    with pytest.raises(ValueError):
        run_spec(9)
    with pytest.raises(ValueError):
        run_spec(0, iterations=251)
    assert checkpoint_indices(2) == (0, 1)
    assert checkpoint_indices(250) == (0, 99, 249)


def test_training_config_changes_only_the_declared_path_weight():
    spec = run_spec(8, iterations=2, worlds=16)
    cfg = training_config(spec)
    assert cfg.env.rewards["spline_path_cost"].weight == -4.0
    assert tuple(cfg.env.actions["strike_speed"].bounds) == BOUNDS
    assert cfg.env.rewards["speed_goal"].weight == -0.8493676
    assert cfg.sampled_pd500 and cfg.sampled_pd500_gain_mode == "variable"
    assert cfg.speed_mode == "policy" and cfg.qualification_checkpoint is None
    assert cfg.agent.seed == 35 and cfg.agent.max_iterations == 2 and cfg.agent.resume is False


def test_budget_is_bounded_and_includes_all_nine_cells_and_wait_reserve():
    estimate = budget_estimate(
        [12.0, 12.5, 13.0], initialization_s_per_cell=41,
        evaluation_96_s_per_cell=807, evaluation_384_s_per_cell=1452, backup_s=600,
    )
    assert estimate["cells"] == 9 and estimate["waves"] == 1
    assert estimate["max_concurrent_gpus"] == 9
    assert estimate["training_seconds"] == 4062.5
    assert estimate["initialization_seconds"] == 82
    assert estimate["evaluation_seconds"] == 2823.75
    assert estimate["queue_wait_reserve_seconds"] == 1800
    assert estimate["training_deadline_projection_seconds"] == 5944.5
    assert estimate["wall_seconds"] == 9368.25
    assert estimate["feasible"] is True
    assert budget_estimate(
        [20.0, 20.0, 20.0], initialization_s_per_cell=10,
        evaluation_96_s_per_cell=100, evaluation_384_s_per_cell=400, backup_s=20,
    )["feasible"] is False


def test_evaluation_uses_matching_weight_task_and_keeps_attempt_cohorts():
    intermediate = evaluation_command(run_spec(0), "checkpoint100.pt", "out100", 100)
    final = evaluation_command(run_spec(2), "checkpoint250.pt", "out250", 250)
    smoke = evaluation_command(run_spec(1, iterations=2, worlds=32), "model_1.pt", "out-smoke", 2, smoke=True)
    assert "Unitree-Z1-Hammer-Quintic-ThreeStarts-SplineSpeedCurriculum-Observation-PathWeight-1x" in intermediate
    assert intermediate[intermediate.index("--num-envs") + 1] == "96"
    assert intermediate[intermediate.index("--seed") + 1] == "20261011"
    assert "Unitree-Z1-Hammer-Quintic-ThreeStarts-SplineSpeedCurriculum-Observation-PathWeight-20x" in final
    assert final[final.index("--num-envs") + 1] == "384"
    assert final[final.index("--seed") + 1] == "20261012"
    assert smoke[smoke.index("--mode") + 1] == "smoke"


def test_ninth_training_cannot_ignore_first_wave_evaluation_delay():
    # Eight GPUs: training6250s, setup/reload40s, first-wave evaluation1200s.
    # Wall10510s fits3h, but training7490s exceeds2h even without queue delay.
    estimate = budget_estimate(
        [10.0, 10.0, 10.0], initialization_s_per_cell=10,
        evaluation_96_s_per_cell=192, evaluation_384_s_per_cell=768, backup_s=20,
        concurrent_cells=8,
    )
    assert estimate["waves"] == 2
    assert estimate["wall_seconds"] < estimate["wall_budget_seconds"]
    assert estimate["feasible"] is False
    assert estimate["last_training_completion_seconds"] == 7490


def test_late_allocation_reserve_counts_against_training_deadline():
    # Eight GPUs: schedule6240s plus reserved1800s allocation wait exceeds2h.
    estimate = budget_estimate(
        [8.0, 8.0, 8.0], initialization_s_per_cell=10,
        evaluation_96_s_per_cell=192, evaluation_384_s_per_cell=768, backup_s=20,
        concurrent_cells=8,
    )
    assert estimate["wall_seconds"] < estimate["wall_budget_seconds"]
    assert estimate["feasible"] is False
    assert estimate["training_deadline_projection_seconds"] == 8040


def test_setup_and_reload_allowances_count_against_training_deadline():
    estimate = budget_estimate(
        [16.8] * 3, initialization_s_per_cell=100,
        evaluation_96_s_per_cell=1, evaluation_384_s_per_cell=1, backup_s=20,
    )
    assert estimate["initialization_seconds"] == 200
    assert estimate["training_deadline_projection_seconds"] == 7250
    assert estimate["wall_seconds"] < estimate["wall_budget_seconds"]
    assert estimate["feasible"] is False


def test_running_weight_cell_stops_when_a_sibling_marks_the_campaign(tmp_path):
    from scripts.z1_spline_tracking_weight_study import bounded_checkpoint_saves
    from src.tasks.hammer.rl.runner import HammerOnPolicyRunner

    runner = object.__new__(HammerOnPolicyRunner)
    original_save = HammerOnPolicyRunner.save
    with pytest.raises(RuntimeError, match="campaign stopped"):
        with bounded_checkpoint_saves((99,), campaign=tmp_path):
            runner.save(str(tmp_path / "model_0.pt"))
            (tmp_path / "STOP.json").write_text('{"error_type": "FloatingPointError"}\n')
            runner.save(str(tmp_path / "model_1.pt"))
    assert HammerOnPolicyRunner.save is original_save
    assert not (tmp_path / "model_0.pt").exists()
    assert not (tmp_path / "model_1.pt").exists()


@pytest.fixture
def qualified_weight_campaign(tmp_path):
    identity = {"sha256": "a" * 64, "files": {}}
    records = {
        "PRETRAINING_GATES_PASS.json": {"gate": "PASS", "source_identity": identity["sha256"]},
        "startup/manifest.json": {},
        "qualification-tests.xml": {},
        "fixed-trajectory-audit.json": {},
    }
    for arm in VARIANTS:
        records[f"smoke/{arm}/completion.json"] = {"status": "smoke_pass"}
        records[f"benchmark/{arm}/completion.json"] = {"status": "benchmark_pass"}
        for phase, attempts in (("evaluation-benchmark", 96), ("evaluation384-benchmark", 384)):
            records[f"{phase}/{arm}/timing.json"] = {
                "variant": arm, "attempts": attempts, "seconds": 100.0,
                "source_identity": identity,
            }
    evidence = {}
    for relative, record in records.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record))
        evidence[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    (tmp_path / "STARTUP_PASS.json").write_text(json.dumps({
        "gate": "PASS", "source_identity": identity,
    }))
    (tmp_path / "QUALIFICATION_PASS.json").write_text(json.dumps({
        "gate": "PASS", "source_identity": identity, "variants": list(VARIANTS),
        "max_concurrent_gpus": 9, "evidence_sha256": evidence,
        "budget_estimate": budget_estimate(
            [13.0] * 3, initialization_s_per_cell=41,
            evaluation_96_s_per_cell=807, evaluation_384_s_per_cell=1452, backup_s=600,
        ),
    }))
    return tmp_path, identity


def test_launch_accepts_source_matched_pretraining_and_exact_cohort_timings(qualified_weight_campaign):
    require_gates(*qualified_weight_campaign)


@pytest.mark.parametrize("missing", ["PRETRAINING_GATES_PASS.json"] + [
    f"evaluation384-benchmark/{arm}/timing.json" for arm in VARIANTS
])
def test_launch_requires_pretraining_and_every_final_cohort_timing(qualified_weight_campaign, missing):
    root, identity = qualified_weight_campaign
    path = root / "QUALIFICATION_PASS.json"
    qualification = json.loads(path.read_text())
    del qualification["evidence_sha256"][missing]
    path.write_text(json.dumps(qualification))
    with pytest.raises(ValueError, match="evidence manifest is incomplete"):
        require_gates(root, identity)


@pytest.mark.parametrize("relative,field,value", [
    ("PRETRAINING_GATES_PASS.json", "gate", "FAIL"),
    ("PRETRAINING_GATES_PASS.json", "source_identity", "b" * 64),
    ("evaluation-benchmark/1x/timing.json", "source_identity", {}),
    ("evaluation384-benchmark/20x/timing.json", "source_identity", {}),
    ("evaluation384-benchmark/5x/timing.json", "attempts", 96),
    ("evaluation384-benchmark/5x/timing.json", "variant", "1x"),
    ("evaluation384-benchmark/5x/timing.json", "seconds", 0),
    ("evaluation384-benchmark/5x/timing.json", "seconds", float("nan")),
])
def test_launch_rejects_hash_bound_but_invalid_qualification_records(
    qualified_weight_campaign, relative, field, value,
):
    root, identity = qualified_weight_campaign
    path = root / relative
    record = json.loads(path.read_text())
    record[field] = value
    path.write_text(json.dumps(record))
    qualification_path = root / "QUALIFICATION_PASS.json"
    qualification = json.loads(qualification_path.read_text())
    qualification["evidence_sha256"][relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    qualification_path.write_text(json.dumps(qualification))
    with pytest.raises(ValueError, match="pretraining|cohort timing"):
        require_gates(root, identity)


@pytest.mark.parametrize("field,value", [
    ("max_concurrent_gpus", 8),
    ("training_deadline_projection_seconds", 7201),
    ("wall_seconds", 10801),
])
def test_launch_rejects_wrong_cap_or_deadline_even_with_a_true_feasible_flag(
    qualified_weight_campaign, field, value,
):
    root, identity = qualified_weight_campaign
    path = root / "QUALIFICATION_PASS.json"
    qualification = json.loads(path.read_text())
    qualification["budget_estimate"][field] = value
    path.write_text(json.dumps(qualification))
    with pytest.raises(ValueError, match="budget"):
        require_gates(root, identity)


def test_launch_rejects_final_cohort_timing_changed_after_sealing(qualified_weight_campaign):
    root, identity = qualified_weight_campaign
    path = root / "evaluation384-benchmark/20x/timing.json"
    timing = json.loads(path.read_text())
    timing["seconds"] = 1.0
    path.write_text(json.dumps(timing))
    with pytest.raises(ValueError, match="evidence changed"):
        require_gates(root, identity)


def test_running_evaluator_stops_after_sibling_failure_and_reaps_child(tmp_path):
    from scripts.z1_spline_tracking_weight_study import run_evaluation

    ready, finished = tmp_path / "ready", tmp_path / "finished"
    command = [sys.executable, "-c",
               "import os,time; from pathlib import Path; "
               f"Path({str(ready)!r}).write_text(str(os.getpid())); time.sleep(3); "
               f"Path({str(finished)!r}).write_text('finished')"]

    def fail_sibling():
        for _ in range(500):
            if ready.exists():
                (tmp_path / "STOP.json").write_text('{"error_type":"FloatingPointError"}')
                return
            time.sleep(.01)

    sibling = threading.Thread(target=fail_sibling)
    sibling.start()
    try:
        with pytest.raises(RuntimeError, match="campaign stopped"):
            run_evaluation(command, campaign=tmp_path, start=None)
    finally:
        sibling.join(timeout=6)
    assert not sibling.is_alive()
    assert ready.is_file() and not finished.exists()
    with pytest.raises(ProcessLookupError):
        os.kill(int(ready.read_text()), 0)


def test_existing_stop_prevents_starting_another_evaluation(tmp_path):
    from scripts.z1_spline_tracking_weight_study import run_evaluation

    (tmp_path / "STOP.json").write_text("{}")
    marker = tmp_path / "must-not-start"
    command = [sys.executable, "-c", f"from pathlib import Path; Path({str(marker)!r}).touch()"]
    with pytest.raises(RuntimeError, match="campaign stopped"):
        run_evaluation(command, campaign=tmp_path, start=None)
    assert not marker.exists()


def test_campaign_deadline_terminates_and_reaps_running_evaluation(tmp_path):
    from scripts.z1_spline_tracking_weight_study import CAMPAIGN_BUDGET_SECONDS, run_evaluation

    ready = tmp_path / "ready"
    command = [sys.executable, "-c", "import os,time; from pathlib import Path; "
               f"Path({str(ready)!r}).write_text(str(os.getpid())); time.sleep(3)"]
    start = time.time() - CAMPAIGN_BUDGET_SECONDS + .5
    with pytest.raises(subprocess.TimeoutExpired):
        run_evaluation(command, campaign=tmp_path, start=start)
    assert ready.is_file()
    with pytest.raises(ProcessLookupError):
        os.kill(int(ready.read_text()), 0)


@pytest.mark.parametrize("epoch", [True, None, "100.0", float("nan"), float("inf"), -1, 0, "future"])
def test_campaign_clock_rejects_invalid_or_future_epochs(tmp_path, epoch):
    from scripts.z1_spline_tracking_weight_study import campaign_start

    if epoch == "future":
        epoch = time.time() + 3600
    (tmp_path / "campaign-start.json").write_text(json.dumps({
        "epoch": epoch, "budget_seconds": 10800, "training_reserve_seconds": 7200,
        "clock_origin": "first_training_Slurm_allocation",
    }))
    with pytest.raises(ValueError, match="campaign clock epoch"):
        campaign_start(tmp_path)


def test_campaign_clock_preserves_a_valid_existing_past_epoch(tmp_path):
    from scripts.z1_spline_tracking_weight_study import campaign_start

    (tmp_path / "campaign-start.json").write_text(json.dumps({
        "epoch": 100.0, "budget_seconds": 10800, "training_reserve_seconds": 7200,
        "clock_origin": "first_training_Slurm_allocation",
    }))
    assert campaign_start(tmp_path) == 100.0


def test_launch_preflight_failure_stops_siblings_and_preserves_first_failure(qualified_weight_campaign):
    from scripts.z1_spline_tracking_weight_study import main

    root, _ = qualified_weight_campaign
    arguments = ["--phase", "train", "--index", "0", "--campaign", str(root)]
    # Fixture source differs from the actual worktree: this must fail before learning.
    with pytest.raises(ValueError, match="source-matched"):
        main(arguments)
    first = (root / "STOP.json").read_bytes()
    assert json.loads(first)["error_type"] == "ValueError"
    assert not (root / "runs").exists()
    with pytest.raises(RuntimeError, match="campaign stopped"):
        main(arguments)
    assert (root / "STOP.json").read_bytes() == first
