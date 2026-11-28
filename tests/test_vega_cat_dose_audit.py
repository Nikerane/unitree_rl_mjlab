"""Contract tests for the frozen-policy Vega CaT dose attribution array."""

import importlib
import json

import pytest


def campaign():
    return importlib.import_module("scripts.vega_cat_dose_audit")


def summary_fixture():
    module = campaign()
    return {
        "task": module.TASK, "seed": module.EVALUATION_SEED,
        "actor_status": "checkpoint", "mode": "policy", "learning_updates": 0,
        "checkpoint_sha256": "a" * 64, "cat_dose_audit_enabled": True,
        "cat_dose_target_max_p": .75,
        "conditions": [{
            "goal_mps": None,
            "contract": {
                "speed_mode": "policy",
                "speed_bounds_mps": [1.5, 2.2],
                "action_dim": 13,
                "action_term_dims": [6, 6, 1],
                "action_terms": ["joint_position", "joint_stiffness", "strike_speed"],
                "action_type": "joint_position_variable_impedance_sampled_pd",
                "controller_identity": "sampled_vic500_v1",
                "sampled_pd": {"gain_mode": "variable", "version": "variable_impedance_pd500_v1"},
                "safety": {"cat_soft": {
                    "max_p": .5, "min_p": 0., "tau": .95, "imp_max_p": .2,
                    "limit": 3.1415, "use_vel": True, "use_impulse": True,
                    "vel_detection": "substep",
                    "imp_limit": [.369, .246, .738, .369, .246, .0164],
                }, "substep_impulse": {"event_window_substeps": 200}},
            },
            "measurement": {"protocol": "native"},
            "selector_validation": {
                "first_episode_count": 384, "expected_per_episode": 1,
                "episodes_with_expected_count": 384, "total_selections": 384,
            },
            "checkpoint_transfer": {
                "loaded_model_components": ["actor"],
                "restored_runner_state": ["common_step_counter"],
                "exact_impact_speed_contract_validated": True,
                "checkpoint_contract_sha256": "b" * 64,
                "cat_ema_state": "fresh evaluator environment; not part of actor inference weights",
            },
            "cat_dose_audit": {
                "baseline_velocity_max_p": .5,
                "offline_counterfactual_velocity_max_p": .75,
                "load_max_p_changed": False, "dynamics_or_policy_changed": False,
                "learning_updates": 0,
                "coverage": {"worlds": module.EVALUATION_WORLDS,
                             "complete_episodes": module.EVALUATION_WORLDS,
                             "incomplete_episodes": 0},
            },
            "route_stratified": {"route_counts": {"-1": 128, "0": 128, "1": 128}},
            "cat_dose_trace": "cat-dose-trace.pt",
        }],
    }


def test_array_command_is_one_autonomous_native_no_learning_replay(tmp_path):
    module = campaign()
    command = module.evaluation_command(
        tmp_path / "model_49.pt", tmp_path / "evaluation", tmp_path / "evaluator.py"
    )

    assert command[command.index("--mode") + 1] == "policy"
    assert command[command.index("--num-envs") + 1] == "384"
    assert command[command.index("--measurement-protocol") + 1] == "native"
    assert command[command.index("--cat-dose-target-max-p") + 1] == "0.75"
    assert command.count("--cat-dose-audit") == 1
    assert "--goals" not in command and "train" not in command


def test_summary_validator_accepts_only_complete_all_route_fixed_trace_evidence():
    module = campaign()
    module.validate_summary(summary_fixture(), "a" * 64)
    for mutate in (
        lambda value: value.update(learning_updates=1),
        lambda value: value.update(cat_dose_target_max_p=.8),
        lambda value: value["conditions"][0]["contract"]["safety"]["cat_soft"].update(max_p=.75),
        lambda value: value["conditions"][0]["cat_dose_audit"]["coverage"].update(incomplete_episodes=1),
        lambda value: value["conditions"][0]["checkpoint_transfer"].update(
            restored_runner_state=[]),
        lambda value: value["conditions"][0]["route_stratified"]["route_counts"].pop("1"),
    ):
        evidence = summary_fixture()
        mutate(evidence)
        with pytest.raises(ValueError, match="frozen CaT dose audit contract violation"):
            module.validate_summary(evidence, "a" * 64)


def test_campaign_checks_checkpoint_hash_and_records_trace_provenance(tmp_path, monkeypatch):
    module = campaign()
    spec = module.checkpoint_spec(0)
    checkpoint = tmp_path / "training" / "runs" / f"run-{spec['run_index']}" / "train" / "model_49.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"frozen actor checkpoint")
    def patched_spec(index):
        if index != 0:
            raise ValueError("array index must be 0..2")
        return {**spec, "expected_sha256": module.file_sha256(checkpoint)}

    monkeypatch.setattr(module, "checkpoint_spec", patched_spec)
    evaluator = tmp_path / "overlay" / "evaluate_impact_speed.py"
    evaluator.parent.mkdir()
    evaluator.write_text("evaluator overlay\n")

    def fake_run(command, *, check):
        assert check is True
        output = module.Path(command[command.index("--output") + 1])
        output.mkdir(parents=True)
        trace = output / "condition-0" / "cat-dose-trace.pt"
        trace.parent.mkdir()
        trace.write_bytes(b"serialized trace")
        summary = summary_fixture()
        summary["checkpoint_sha256"] = module.file_sha256(checkpoint)
        (output / "summary.json").write_text(json.dumps(summary))

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    manifest = module.run_evaluation(0, tmp_path / "training", tmp_path / "campaign", evaluator)

    assert manifest["status"] == "completed"
    assert manifest["learning_updates"] == 0
    assert manifest["component_trace_sha256"] == module.file_sha256(
        tmp_path / "campaign" / "audits" / f"seed-{spec['seed']}" / "evaluation" /
        "condition-0" / "cat-dose-trace.pt"
    )
    assert (tmp_path / "campaign" / "audits" / f"seed-{spec['seed']}" / "completion.json").is_file()
