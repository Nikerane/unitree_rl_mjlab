"""Contract tests for the one-policy-per-checkpoint Vega baseline array."""

import importlib
import json
from pathlib import Path
import subprocess
import sys

import pytest


def runner():
    return importlib.import_module("scripts.vega_impact_speed_baseline")


def frozen_contract():
    return {
        "speed_mode": "policy",
        "speed_bounds_mps": [1.5, 2.2],
        "speed_cost": {"coefficient": 0.8493676},
        "controller_identity": "sampled_vic500_v1",
        "action_type": "joint_position_variable_impedance_sampled_pd",
        "sampled_pd": {
            "version": "variable_impedance_pd500_v1",
            "gain_mode": "variable",
            "physics_dt_s": 0.00025,
            "policy_dt_s": 0.02,
        },
        "safety": {
            "cat_soft": {
                "imp_limit": [0.369, 0.246, 0.738, 0.369, 0.246, 0.0164],
                "limit": 3.1415,
                "use_vel": True,
                "use_impulse": True,
                "imp_max_p": 0.2,
                "vel_detection": "substep",
            },
            "substep_impulse": {"event_window_substeps": 200},
        },
    }


def valid_summary(checkpoint_hash, *, worlds=3):
    routes = {str(sign): {"attempts": worlds // 3,
                          "route_label": label}
              for sign, label in ((-1, "left"), (0, "center"), (1, "right"))}
    return {
        "task": "Unitree-Z1-Hammer-Quintic-ThreeStarts-ImpactSpeed",
        "mode": "policy",
        "seed": 20260928,
        "actor_status": "checkpoint",
        "checkpoint_sha256": checkpoint_hash,
        "learning_updates": 0,
        "contact_safety_summary_enabled": True,
        "comparisons": [],
        "conditions": [{
            "goal_mps": None,
            "condition_role": "single_condition",
            "contract": frozen_contract(),
            "measurement": {
                "protocol": "common-window",
                "success_reset_override": True,
                "physics_dt_s": 0.00025,
                "termination_check_cadence_s": 0.02,
                "required_window_samples": 200,
                "window_duration_s": 0.05,
                "path_bins": 16,
                "impulse_dose": 0.2,
                "load_signal": "per-physics SubstepImpulseAccumulator.impulse: max(current rolling Lambda, current control-step peak)",
            },
            "selector_validation": {
                "first_episode_count": worlds,
                "expected_per_episode": 1,
                "episodes_with_expected_count": worlds,
                "total_selections": worlds,
            },
            "route_stratified": {
                "first_episode_count": worlds,
                "route_counts": {"-1": worlds // 3, "0": worlds // 3, "1": worlds // 3},
                "required_route_signs": [-1, 0, 1],
                "routes": routes,
            },
            "contact_safety_timing": {
                "schema_version": "contact_safety_timing_v1",
                "first_episode_count": worlds,
                "timed_episode_count": worlds,
                "completed_episode_count": worlds,
                "missing_episode_count": 0,
                "observer_source_sha256": "a" * 64,
            },
        }],
    }


def prepare_checkpoint(tmp_path, monkeypatch):
    module = runner()
    spec = module.checkpoint_spec(0)
    checkpoint = tmp_path / "training" / "runs" / f"run-{spec['run_index']}" / "train" / "model_49.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"pinned policy checkpoint")
    digest = module.file_sha256(checkpoint)
    specs = (dict(spec, expected_sha256=digest), *module.CHECKPOINTS[1:])
    monkeypatch.setattr(module, "CHECKPOINTS", specs)
    evaluator = tmp_path / "evaluate_impact_speed.py"
    evaluator.write_text("frozen evaluator")
    return checkpoint, evaluator, specs[0]


def test_array_slots_are_the_three_pinned_policy_checkpoints():
    module = runner()
    assert [(spec["run_index"], spec["seed"]) for spec in
            (module.checkpoint_spec(index) for index in range(3))] == [(1, 10), (3, 11), (5, 12)]
    with pytest.raises(ValueError, match="0..2"):
        module.checkpoint_spec(3)
    with pytest.raises(ValueError, match="0..2"):
        module.checkpoint_spec(True)


def test_command_is_one_autonomous_common_window_policy_evaluation(tmp_path):
    command = runner().evaluation_command(
        tmp_path / "model_49.pt", tmp_path / "seed-10/common-window",
        tmp_path / "evaluate_impact_speed.py",
    )
    assert command[command.index("--mode") + 1] == "policy"
    assert command[command.index("--num-envs") + 1] == "384"
    assert command[command.index("--seed") + 1] == "20260928"
    assert command[command.index("--measurement-protocol") + 1] == "common-window"
    assert command[command.index("--sampled-pd500-gain-mode") + 1] == "variable"
    assert "--contact-safety-summary" in command
    assert "--goals" not in command
    assert "--sampled-pd500" in command
    assert command[command.index("--device") + 1] == "cuda:0"


def test_summary_contract_rejects_paired_arms_or_fixed_goal():
    module = runner()
    spec = module.checkpoint_spec(0)
    module.validate_summary(valid_summary(spec["expected_sha256"]),
                            spec["expected_sha256"], expected_worlds=3)

    paired = valid_summary(spec["expected_sha256"])
    paired["mode"] = "paired"
    with pytest.raises(ValueError, match="identity|single autonomous"):
        module.validate_summary(paired, spec["expected_sha256"], expected_worlds=3)

    fixed = valid_summary(spec["expected_sha256"])
    fixed["conditions"][0]["goal_mps"] = 1.85
    with pytest.raises(ValueError, match="external speed"):
        module.validate_summary(fixed, spec["expected_sha256"], expected_worlds=3)


def test_runner_records_frozen_identity_and_refuses_overwrite(tmp_path, monkeypatch):
    module = runner()
    _, evaluator, spec = prepare_checkpoint(tmp_path, monkeypatch)
    monkeypatch.setattr(module, "EVALUATION_WORLDS", 3)
    training = tmp_path / "training"
    output = tmp_path / "campaign"

    calls = []

    def fake_run(command, *, check):
        assert check is True
        calls.append(command)
        directory = Path(command[command.index("--output") + 1])
        directory.mkdir(parents=True)
        (directory / "episodes.jsonl").write_text("{}\n")
        (directory / "summary.json").write_text(json.dumps(valid_summary(spec["expected_sha256"], worlds=3)))

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    manifest = module.run_evaluation(0, training, output, evaluator)

    result_dir = output / "evaluations/seed-10"
    saved = json.loads((result_dir / "completion.json").read_text())
    assert len(calls) == 1
    assert manifest["status"] == "completed"
    assert saved["measurement_protocol"] == "common-window"
    assert saved["learning_updates"] == 0
    assert len(saved["episodes_sha256"]) == 64
    assert len(saved["summary_sha256"]) == 64
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        module.run_evaluation(0, training, output, evaluator)
    assert len(calls) == 1


def test_runner_rejects_wrong_checkpoint_before_creating_output(tmp_path, monkeypatch):
    module = runner()
    spec = module.checkpoint_spec(0)
    checkpoint = tmp_path / "training" / "runs" / f"run-{spec['run_index']}" / "train" / "model_49.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"wrong checkpoint")

    with pytest.raises(ValueError, match="checkpoint hash mismatch"):
        module.run_evaluation(0, tmp_path / "training", tmp_path / "campaign",
                              tmp_path / "evaluate.py")
    assert not (tmp_path / "campaign").exists()


def test_staged_overlay_imports_exact_evaluator_dependencies_and_hashes(tmp_path):
    root = Path(__file__).resolve().parents[1]
    overlay = tmp_path / "overlay"
    stage = importlib.import_module("scripts.stage_impact_speed_baseline_overlay")

    result = stage.stage_overlay(root, overlay, [root], Path(sys.executable))

    assert result["overlay"] == str(overlay.resolve())
    assert (overlay / "scripts/__init__.py").is_file()
    assert stage.verify_manifest(overlay) == result["files"]
    for name in stage.DEPENDENCY_MODULES:
        assert result["module_hashes"][name] == result["files"][f"scripts/{name}.py"]
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        stage.stage_overlay(root, overlay, [root], Path(sys.executable))


def test_slurm_job_stages_overlay_and_caps_all_three_checkpoints_at_30_minutes():
    root = Path(__file__).resolve().parents[1]
    script = (root / "scripts/slurm/vega_impact_speed_policy_baseline.sbatch").read_text()

    assert "#SBATCH --time=00:30:00" in script
    assert "#SBATCH --array" not in script
    assert 'for TASK_INDEX in 0 1 2; do' in script
    assert 'export PYTHONPATH="$CAMPAIGN/overlay:$SOURCE:$TEST_DEPS"' in script
    assert '"$STAGE_TOOL" --verify-only --overlay "$CAMPAIGN/overlay"' in script
    assert script.index("--verify-only") < script.index("for TASK_INDEX in 0 1 2; do")
