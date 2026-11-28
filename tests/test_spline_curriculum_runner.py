"""Pilot boundary contracts, independent of cluster execution."""

import importlib
import json
from copy import deepcopy

import pytest


def pilot():
    name = "scripts.vega_spline_speed_curriculum"
    assert importlib.util.find_spec(name) is not None, "isolated pilot runner is missing"
    return importlib.import_module(name)


def test_bounded_fresh_pair_and_explicit_later_budget():
    module = pilot()
    specs = [module.run_spec(i) for i in range(2)]
    assert [(s["speed_mode"], s["seed"], s["iterations"], s["worlds"]) for s in specs] == [
        ("external", 20, 100, 1024), ("policy", 20, 100, 1024)]
    assert module.run_spec(1, iterations=500)["iterations"] == 500
    with pytest.raises(ValueError):
        module.run_spec(2)
    for spec in specs:
        cfg = module.training_config(spec)
        assert cfg.speed_bounds == (1., 1.5) and cfg.speed_cost == .8493676
        assert cfg.sampled_pd500 and cfg.sampled_pd500_gain_mode == "variable"
        assert cfg.agent.resume is False and cfg.qualification_checkpoint is None
        assert cfg.agent.max_iterations == 100 and cfg.env.scene.num_envs == 1024


@pytest.mark.parametrize("mode", ["external", "policy"])
def test_evaluation_reuses_new_task_common_window_and_full_six_joint_observer(mode, tmp_path):
    module = pilot()
    from scripts.evaluate_impact_speed import parse_args
    args = parse_args(module.evaluation_command(tmp_path / "model_99.pt", tmp_path / "eval", mode)[2:])
    assert args.task == "Unitree-Z1-Hammer-Quintic-ThreeStarts-SplineSpeedCurriculum"
    assert args.speed_bounds == [1., 1.5] and args.speed_cost == .8493676
    assert args.measurement_protocol == "common-window" and args.contact_safety_summary
    assert args.goals == ([1., 1.25, 1.5] if mode == "external" else None)


@pytest.mark.parametrize("mode", ["external", "policy"])
def test_short_smoke_checks_plumbing_without_requesting_complete_safety_records(mode, tmp_path):
    from scripts.evaluate_impact_speed import parse_args
    args = parse_args(pilot().evaluation_command(tmp_path / "model_1.pt", tmp_path / "eval", mode, smoke=True)[2:])
    assert args.mode == "smoke" and args.num_envs == 8
    assert args.measurement_protocol == "common-window"
    assert args.contact_safety_summary is False


def test_smoke_gate_rejects_absent_or_changed_source(tmp_path):
    module = pilot()
    source = tmp_path / "source"
    (source / "src").mkdir(parents=True)
    code = source / "src" / "toy.py"
    code.write_text("a = 1\n")
    identity = module.source_identity(source)
    smoke = tmp_path / "smoke"
    smoke.mkdir()
    with pytest.raises(ValueError, match="smoke"):
        module.require_smoke_pass(smoke, identity)
    (smoke / "PASS").write_text(json.dumps({"source_identity": identity, "task": module.TASK,
        "modes": ["external", "policy"], "iterations": 2, "worlds": 32}))
    module.require_smoke_pass(smoke, identity)
    code.write_text("a = 2\n")
    with pytest.raises(ValueError, match="source"):
        module.require_smoke_pass(smoke, module.source_identity(source))


@pytest.mark.parametrize("filename", ["joint_positions.json", "robot.xml", "robot.stl"])
def test_smoke_gate_rejects_changed_runtime_data(tmp_path, filename):
    module = pilot()
    source = tmp_path / "source"
    (source / "src").mkdir(parents=True)
    data = source / "src" / filename
    data.write_text('{"joints": [0.0]}\n')
    identity = module.source_identity(source)
    smoke = tmp_path / "smoke"
    smoke.mkdir()
    (smoke / "PASS").write_text(json.dumps({"source_identity": identity, "task": module.TASK,
        "modes": ["external", "policy"], "iterations": 2, "worlds": 32}))
    module.require_smoke_pass(smoke, identity)
    data.write_text('{"joints": [0.1]}\n')
    with pytest.raises(ValueError, match="source"):
        module.require_smoke_pass(smoke, module.source_identity(source))


def test_source_identity_includes_external_asset_bytes(tmp_path):
    module = pilot()
    source = tmp_path / "source"
    source.mkdir()
    assets = tmp_path / "safe_impact_manipulation" / "hammer_z1_env" / "assets"
    assets.mkdir(parents=True)
    mesh = assets / "robot.stl"
    mesh.write_bytes(b"mesh v1")
    identity = module.source_identity(source)
    assert "../safe_impact_manipulation/hammer_z1_env/assets/robot.stl" in identity["files"]
    mesh.write_bytes(b"mesh v2")
    assert module.source_identity(source) != identity


def test_smoke_pass_is_invalidated_by_imported_evaluation_package_change(tmp_path):
    module = pilot()
    source = tmp_path / "source"
    package = source / "evaluation" / "joint_position"
    package.mkdir(parents=True)
    dependency = package / "qualify_joint_action.py"
    dependency.write_text("VALUE = 1\n")
    identity = module.source_identity(source)
    smoke = tmp_path / "smoke"
    smoke.mkdir()
    (smoke / "PASS").write_text(json.dumps({"source_identity": identity, "task": module.TASK,
        "modes": ["external", "policy"], "iterations": 2, "worlds": 32}))
    module.require_smoke_pass(smoke, identity)
    dependency.write_text("VALUE = 2\n")
    with pytest.raises(ValueError, match="source"):
        module.require_smoke_pass(smoke, module.source_identity(source))


def safety_record():
    names = [f"joint{i}" for i in range(6)]
    return {"schema_version": "contact_safety_timing_v1", "sample_count": 200,
        "physics_dt_s": .002, "accepted_contact_sample": 100,
        "joint_velocity": {"joint_names": names, "limit_rad_s": 3.14,
            "peak_abs_rad_s": [1.] * 6, "first_crossing_sample": [None] * 6},
        "joint_load": {"joint_names": names, "caps_nms": [1.] * 6,
            "peak_nms": [.5] * 6, "first_crossing_sample": [None] * 6}}


@pytest.mark.parametrize("change", [
    {"sample_count": 1, "accepted_contact_sample": 1},
    {"schema_version": "other"}, {"physics_dt_s": float("nan")},
    {"sample_count": 123}, {"accepted_contact_sample": None},
    {"joint_velocity": {"peak_abs_rad_s": [float("nan")] * 6}},
    {"joint_velocity": {"peak_abs_rad_s": [4.] * 6}},
    {"joint_load": {"peak_nms": [2.] * 6}},
    {"joint_load": {"caps_nms": [float("nan")] * 6}},
    {"joint_load": {"joint_names": ["different"] * 6}},
    {"joint_load": {"first_crossing_sample": [None]}},
    {"joint_velocity": {"first_crossing_sample": [1] + [None] * 5}},
])
def test_incomplete_or_inconsistent_safety_evidence_cannot_pass(change):
    timing = deepcopy(safety_record())
    for key, value in change.items():
        if isinstance(value, dict):
            timing[key].update(value)
        else:
            timing[key] = value
    row = dict(route_sign=0, goal_mps=1.25, hit=True, complete=True, episode=0,
               measured_mps=1.25, contact_safety_timing=timing, measurement={
        "precontact_path": dict(coverage=1., observed_bin_rms_m=0., observed_bin_max_m=0.),
        "common_window": {"window_complete": True}})
    stratum = pilot().stratify_results([row])["strata"]["R0/mid"]
    assert stratum["joint_safety_unknown"] == 1
    assert stratum["composite_successes"] == 0


@pytest.mark.parametrize("timing", [None, {}])
def test_missing_safety_records_are_unknown_even_with_complete_speed_and_path(timing):
    row = dict(route_sign=0, goal_mps=1.25, hit=True, complete=True, episode=0,
               measured_mps=1.25, contact_safety_timing=timing, measurement={
        "precontact_path": dict(coverage=1., observed_bin_rms_m=0., observed_bin_max_m=0.),
        "common_window": {"window_complete": True}})
    stratum = pilot().stratify_results([row])["strata"]["R0/mid"]
    assert stratum["joint_safety_unknown"] == 1
    assert stratum["physics_safety_observed_attempts"] == 0
    assert stratum["composite_successes"] == 0


def test_result_strata_keep_misses_and_unknown_safety_in_denominators():
    module = pilot()
    def row(goal, hit, complete, rms=.003, speed=None, crossing=False):
        result = dict(route_sign=-1, goal_mps=goal, hit=hit, complete=complete,
                      measured_mps=speed, episode=0, measurement={
            "precontact_path": dict(coverage=1., observed_bin_rms_m=rms, observed_bin_max_m=.004),
            "common_window": {"window_complete": complete}})
        if complete:
            result["contact_safety_timing"] = safety_record()
            if crossing:
                result["contact_safety_timing"]["joint_velocity"]["peak_abs_rad_s"][0] = 4.
                result["contact_safety_timing"]["joint_velocity"]["first_crossing_sample"][0] = 1
        return result
    report = module.stratify_results([row(1., True, True, speed=1.02),
                                     row(1., False, True), row(1., True, False, speed=1.03),
                                     row(1.5, True, True, speed=1.49, crossing=True)])
    low = report["strata"]["R-/low"]
    assert low["attempts"] == 3 and low["hits"] == 2 and low["misses"] == 1
    assert low["censored_attempts"] == 1 and low["joint_safety_unknown"] == 1
    assert low["composite_successes"] == 1 and low["composite_success_rate"] == pytest.approx(1/3)
    assert report["strata"]["R-/high"]["composite_successes"] == 0
    assert len(report["strata"]) == 9


@pytest.mark.integration
def test_live_checkpoint_identity_includes_entire_curriculum_reward_profile():
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg
    import src.tasks
    from src.tasks.hammer.mdp.spline_curriculum import TASK
    from src.tasks.hammer.mdp.sampled_pd500 import configure_sampled_pd500, install_sampled_pd500
    from src.tasks.hammer.rl.impact_speed_contract import build_impact_speed_metadata, validate_impact_speed_metadata
    cfg = load_env_cfg(TASK)
    cfg.scene.num_envs = 1
    configure_sampled_pd500(cfg, gain_mode="variable")
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        install_sampled_pd500(env, gain_mode="variable")
        saved = build_impact_speed_metadata(env, 1.)
        assert "reward_profile" in saved, "strict checkpoint identity misses new reward treatment"
        assert saved["reward_profile"]["name"] == "bounded_spline_speed_v1"
        assert saved["reward_profile"]["terms"]["spline_progress"]["weight"] == 1.
        env.reward_manager.get_term_cfg("spline_progress").weight = .5
        changed = build_impact_speed_metadata(env, 1.)
        with pytest.raises(ValueError, match="reward_profile"):
            validate_impact_speed_metadata(saved, changed)
    finally:
        env.close()
