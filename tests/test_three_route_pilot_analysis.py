"""Campaign-level behavior of the offline three-route pilot analysis."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

from docs.results.analyze_three_route_pilot import analyze_campaign


CAPS = [0.369, 0.246, 0.738, 0.369, 0.246, 0.0164]
LOAD_SIGNAL = ("per-physics SubstepImpulseAccumulator.impulse: "
               "max(current rolling Lambda, current control-step peak)")
ROUTE_POSITIONS = [
    [0.0, 1.549360913, -0.372460482, -1.198600431, -0.0013, 1.5544],
    [0.0, 1.606, -0.4301, -1.1976, -0.0013, 1.5544],
    [0.0, 1.658994499, -0.49142801, -1.189266489, -0.0013, 1.5544],
]


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n")


def _measurement(world, *, censored=False):
    exceeded = world == 0
    peaks = [0.5 if exceeded else 0.01] + [0.01] * 5
    interval = {
        "peak_nms": peaks, "utilization": [v / c for v, c in zip(peaks, CAPS)],
        "exceeded": [exceeded] + [False] * 5,
        "exceedance_samples": [2 if exceeded else 0] + [0] * 5,
        "exceedance_duration_s": [.0005 if exceeded else 0] + [0] * 5,
        "observed_samples": 200 if not censored else 100,
    }
    return {
        "miss": world == 2, "observed_samples": 200 if not censored else 100,
        "precontact_path": {"sample_count": 10, "rms_m": .01, "max_m": .02,
                            "coverage": .5, "observed_bin_rms_m": .015,
                            "observed_bin_max_m": .025, "skipped_bins": list(range(8, 16))},
        "common_window": {"required_samples": 200, "window_samples": 100 if censored else 200,
                          "window_complete": not censored, "censored": censored,
                          "observed_duration_s": .025 if censored else .05,
                          "censor_reason": "timeout" if censored else None,
                          "axial_positive_ns": 9.0 if censored else 12.0},
        "loads": {"cap_nms": CAPS, "cadence_s": .00025, "signal": LOAD_SIGNAL,
                  "episode": interval,
                  "common_window": dict(interval, observed_samples=100 if censored else 200)},
        "native": {"delivered_impulse_ns": 11.0, "finalized": world != 2, "stop_reason": 0},
    }


def _campaign(tmp_path, worlds=3):
    contract = {"speed_bounds_mps": [1.5, 2.2], "speed_mode": None,
                "controller_identity": "sampled_vic500_v1",
                "action_type": "joint_position_variable_impedance_sampled_pd",
                "sampled_pd": {"version": "variable_impedance_pd500_v1", "gain_mode": "variable",
                               "physics_dt_s": .00025, "pd_dt_s": .002, "policy_dt_s": .02,
                               "C": 1.25, "mapping_family": "author_v1_exponential",
                               "kp": [256, 384, 384, 256, 192, 128], "kd": [6.4] * 6,
                               "torque_hold": "zero_order_hold_without_native_feedback",
                               "p_bounds": [-1.0, 1.0], "control_ids": [0, 5, 1, 2, 3, 4],
                               "effort_limits_nm": [30, 60, 30, 30, 30, 30]},
                "sampled_vic_treatment": {
                    "reference": {"path_shape": "quintic", "overshoot_m": .02,
                                  "followthrough_mode": "vertical", "horizontal_detour_m": 0.0,
                                  "fixed_route_sign": None, "route_joint_positions_rad": ROUTE_POSITIONS},
                    "guidance": {"weight": .2, "width_m": .05,
                                 "impl": "src.tasks.hammer.mdp.rewards.ImitationPriorTerm"}},
                "speed_cost": {"coefficient": .8493676},
                "safety": {"cat_soft": {"imp_limit": CAPS, "use_vel": True,
                                        "use_impulse": True, "imp_max_p": .2,
                                        "limit": 3.1415, "max_p": .5, "min_p": 0.0,
                                        "tau": .95, "vel_detection": "substep", "imp_seed": .001},
                           "substep_impulse": {"event_window_substeps": 200}}}
    for run in range(6):
        mode = "external" if run % 2 == 0 else "policy"
        seed = 10 + run // 2
        run_dir = tmp_path / "runs" / f"run-{run}"
        live = dict(contract, speed_mode=mode)
        digest = f"checkpoint-{run}"
        _write_json(run_dir / "completion.json", {
            "speed_mode": mode, "seed": seed, "gain_mode": "variable", "iterations": 50,
            "worlds": 1024, "checkpoint_sha256": digest, "evaluation": "completed",
            "smoke": False, "iteration": 49, "fresh_initialization": True,
            "checkpoint_transfer": "none", "strict_reload": {"strict_reload": "passed",
                "pending_at_reset": 8 if mode == "policy" else 0,
                "active_speed_mask_count": 8 if mode == "policy" else 0,
                "latch_stable_after_selection": True, "live_contract": live},
            "training_selector_telemetry": {
                "selection_source": "saved_distribution_activity_mask",
                "speed_bounds_mps": [1.5, 2.2],
                "inspected_saved_windows_selection_count": 3 if mode == "policy" else 0,
                "inspected_saved_windows": [
                    {"checkpoint": "model_0.pt", "iteration": 0,
                     "rollout_window": "rollout_storage_saved_at_iteration_0",
                     "selection_count": 1 if mode == "policy" else 0,
                     "selected_speed_mps": {}},
                    {"checkpoint": "model_49.pt", "iteration": 49,
                     "rollout_window": "rollout_storage_saved_at_iteration_49",
                     "selection_count": 2 if mode == "policy" else 0,
                     "selected_speed_mps": {}},
                ]},
        })
        for protocol in ("native", "common-window"):
            conditions = []
            rows = []
            goals = (1.5, 1.85, 2.2) if mode == "external" else (None,)
            for condition, goal in enumerate(goals):
                group = []
                for world in range(worlds):
                    route = (-1, 0, 1)[world % 3]
                    requested = goal if goal is not None else 1.85
                    measurement = _measurement(world, censored=(world == 2))
                    row = {"condition": condition, "world": world, "episode": 0,
                           "episode_id": f"{world}:0", "reset_hash": f"reset-{world}",
                           "route_sign": route, "goal_mps": requested,
                           "selected_goal_mps": requested if mode == "policy" else None,
                           "selected_raw": 0.0 if mode == "policy" else None,
                           "measured_mps": None if world == 2 else requested - .1,
                           "selection_count": int(mode == "policy"), "hit": world != 2,
                           "miss": world == 2, "complete": True, "incomplete": False,
                           "finalized": world != 2, "productive": world != 2,
                           "charge_count": 1,
                           "measurement": measurement}
                    group.append(row)
                    rows.append(row)
                route_reports = {}
                for sign in (-1, 0, 1):
                    subset = [r for r in group if r["route_sign"] == sign]
                    measured = [r["measured_mps"] for r in subset if r["measured_mps"] is not None]
                    route_reports[str(sign)] = {
                        "attempts": len(subset), "hits": sum(r["hit"] for r in subset),
                        "misses": sum(r["miss"] for r in subset),
                        "selector_selections": sum(r["selection_count"] for r in subset),
                        "requested_goal_mps": {"mean": requested, "count": len(subset)},
                        "selected_goal_mps": {"mean": requested if mode == "policy" else None,
                                              "count": len(subset) if mode == "policy" else 0},
                        "achieved_speed_mps": {"mean": sum(measured) / len(measured) if measured else None,
                                               "count": len(measured)},
                        "complete_common_windows": sum(r["measurement"]["common_window"]["window_complete"]
                                                       for r in subset),
                        "positive_axial_impulse_50ms_ns": {"mean": 12.0 if sign != 1 else None,
                                                           "count": sum(r["measurement"]["common_window"]["window_complete"]
                                                                        for r in subset)},
                        "any_joint_load_cap_exceedance_attempts": sum(any(r["measurement"]["loads"]["episode"]["exceeded"])
                                                                  for r in subset),
                        "precontact_observed_bin_rms_mm": {"mean": 15.0, "count": len(subset)},
                    }
                conditions.append({"goal_mps": goal, "contract": live,
                    "reset_hashes": [r["reset_hash"] for r in group],
                    "first_episode_route_signs": [r["route_sign"] for r in group],
                    "selector_validation": {"first_episode_count": worlds,
                        "expected_per_episode": int(mode == "policy"),
                        "episodes_with_expected_count": worlds,
                        "total_selections": worlds if mode == "policy" else 0},
                    "route_stratified": {"first_episode_count": worlds,
                        "route_counts": {str(s): sum(r["route_sign"] == s for r in group)
                                         for s in (-1, 0, 1)},
                        "required_route_signs": [-1, 0, 1], "routes": route_reports},
                })
            # A later episode must not enter any denominator.
            rows.append(dict(rows[0], episode=1, episode_id="0:1", reset_hash=None,
                             measured_mps=99.0))
            evaluation = run_dir / f"eval-{protocol}"
            evaluation.mkdir(parents=True)
            (evaluation / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            for condition in conditions:
                condition["measurement"] = {"protocol": protocol,
                    "success_reset_override": protocol == "common-window",
                    "required_window_samples": 200, "physics_dt_s": .00025,
                    "window_duration_s": .05, "load_signal": LOAD_SIGNAL,
                    "path_bins": 16, "impulse_dose": .2}
            _write_json(evaluation / "summary.json", {
                "task": "Unitree-Z1-Hammer-Quintic-ThreeStarts-ImpactSpeed",
                "mode": mode, "seed": 20260925, "checkpoint_sha256": digest,
                "learning_updates": 0, "conditions": conditions,
            })
    return tmp_path


def test_cli_reports_first_episode_strata_and_partial_windows(tmp_path):
    campaign = _campaign(tmp_path)
    utility = Path(__file__).resolve().parents[1] / "docs/results/analyze_three_route_pilot.py"
    proc = subprocess.run([sys.executable, str(utility), str(campaign),
                           "--worlds-per-condition", "3"], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["first_attempts_by_protocol"] == {"native": 36, "common-window": 36}
    group = next(s for s in data["strata"] if (s["seed"], s["mode"], s["protocol"], s["goal_mps"], s["route_sign"])
                 == (10, "external", "native", 1.5, -1))
    assert group["attempts"] == 1
    assert group["speed"]["achieved_mps"]["count"] == 1
    assert group["speed"]["absolute_error_mps"]["mean"] == pytest.approx(.1)
    assert group["loads"]["episode"]["any_joint_exceedance_attempts"] == 1
    assert group["loads"]["episode"]["joints"][0]["exceedance_attempts"] == 1
    pooled = next(s for s in data["seed_pooled"] if (s["seed"], s["mode"], s["protocol"], s["goal_mps"])
                  == (10, "external", "native", 1.5))
    assert pooled["attempts"] == 3
    assert pooled["impulse_50ms_ns"]["complete_windows"] == 2
    assert pooled["impulse_50ms_ns"]["censored_windows"] == 1
    assert pooled["impulse_50ms_ns"]["positive_axial"]["mean"] == 12.0
    assert pooled["speed"]["achieved_mps"]["count"] == 2
    assert data["pairing"]["all_initial_states_paired"] is True
    assert data["training_selector_evidence"]["run-1"]["inspected_saved_windows_selection_count"] == 3
    assert data["checkpoint_identity"]["scope"] == "completion and evaluation hash declarations agree; model bytes were not read"
    assert "joint velocity" in data["limitations"][0]


def test_rejects_missing_world_and_summary_disagreement(tmp_path):
    campaign = _campaign(tmp_path)
    path = campaign / "runs/run-0/eval-native/episodes.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows if not (r["condition"] == 0 and r["world"] == 0 and r["episode"] == 0)))
    with pytest.raises(ValueError, match="384|worlds|first episodes"):
        analyze_campaign(campaign, worlds_per_condition=3)


def test_rejects_cap_and_checkpoint_identity_changes(tmp_path):
    campaign = _campaign(tmp_path)
    path = campaign / "runs/run-0/eval-native/summary.json"
    summary = json.loads(path.read_text())
    summary["checkpoint_sha256"] = "wrong"
    _write_json(path, summary)
    with pytest.raises(ValueError, match="checkpoint"):
        analyze_campaign(campaign, worlds_per_condition=3)
    summary["checkpoint_sha256"] = "checkpoint-0"
    _write_json(path, summary)
    path = campaign / "runs/run-0/eval-native/episodes.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["measurement"]["loads"]["cap_nms"][0] = 9.0
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="cap"):
        analyze_campaign(campaign, worlds_per_condition=3)


def test_rejects_route_summary_and_selector_disagreement(tmp_path):
    campaign = _campaign(tmp_path)
    path = campaign / "runs/run-0/eval-native/summary.json"
    summary = json.loads(path.read_text())
    summary["conditions"][0]["route_stratified"]["routes"]["-1"]["hits"] = 0
    _write_json(path, summary)
    with pytest.raises(ValueError, match="route outcomes"):
        analyze_campaign(campaign, worlds_per_condition=3)
    summary["conditions"][0]["route_stratified"]["routes"]["-1"]["hits"] = 1
    _write_json(path, summary)
    path = campaign / "runs/run-1/eval-native/episodes.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["selection_count"] = 0
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="selector count"):
        analyze_campaign(campaign, worlds_per_condition=3)


def test_rejects_route_speed_summary_disagreement(tmp_path):
    campaign = _campaign(tmp_path)
    path = campaign / "runs/run-0/eval-native/summary.json"
    summary = json.loads(path.read_text())
    summary["conditions"][0]["route_stratified"]["routes"]["-1"]["achieved_speed_mps"]["mean"] = 2.2
    _write_json(path, summary)
    with pytest.raises(ValueError, match="achieved speed summary"):
        analyze_campaign(campaign, worlds_per_condition=3)


def test_censored_window_exceedance_remains_in_attempt_denominator(tmp_path):
    campaign = _campaign(tmp_path)
    path = campaign / "runs/run-0/eval-native/episodes.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        if row["condition"] == 0 and row["world"] == 2 and row["episode"] == 0:
            for interval in ("episode", "common_window"):
                load = row["measurement"]["loads"][interval]
                load["peak_nms"][0] = 0.5
                load["utilization"][0] = 0.5 / CAPS[0]
                load["exceeded"][0] = True
                load["exceedance_samples"][0] = 2
                load["exceedance_duration_s"][0] = .0005
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    summary_path = campaign / "runs/run-0/eval-native/summary.json"
    summary = json.loads(summary_path.read_text())
    summary["conditions"][0]["route_stratified"]["routes"]["1"]["any_joint_load_cap_exceedance_attempts"] = 1
    _write_json(summary_path, summary)
    report = analyze_campaign(campaign, worlds_per_condition=3)
    group = next(s for s in report["strata"] if (s["seed"], s["mode"], s["protocol"], s["goal_mps"], s["route_sign"])
                 == (10, "external", "native", 1.5, 1))
    assert group["impulse_50ms_ns"]["complete_windows"] == 0
    assert group["loads"]["common_window"]["observed_attempts"] == 1
    assert group["loads"]["common_window"]["complete_window_attempts"] == 0
    assert group["loads"]["common_window"]["any_joint_exceedance_attempts"] == 1


@pytest.mark.parametrize("field,value", [
    ("protocol", "common-window"), ("success_reset_override", True),
    ("required_window_samples", 100), ("physics_dt_s", .0005),
    ("window_duration_s", .025), ("load_signal", "unknown"),
])
def test_rejects_measurement_protocol_or_cadence_drift(tmp_path, field, value):
    campaign = _campaign(tmp_path)
    path = campaign / "runs/run-0/eval-native/summary.json"
    summary = json.loads(path.read_text())
    summary["conditions"][0]["measurement"][field] = value
    _write_json(path, summary)
    with pytest.raises(ValueError, match="measurement protocol|window|physics|load signal"):
        analyze_campaign(campaign, worlds_per_condition=3)


def test_rejects_self_consistent_short_window(tmp_path):
    campaign = _campaign(tmp_path)
    path = campaign / "runs/run-0/eval-native/episodes.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["measurement"]["common_window"].update(required_samples=100, window_samples=100)
    rows[0]["measurement"]["loads"]["common_window"]["observed_samples"] = 100
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="200|window"):
        analyze_campaign(campaign, worlds_per_condition=3)


@pytest.mark.parametrize("run,count", [(0, 1), (1, 0)])
def test_rejects_training_selector_mode_mismatch(tmp_path, run, count):
    campaign = _campaign(tmp_path)
    path = campaign / "runs" / f"run-{run}" / "completion.json"
    completion = json.loads(path.read_text())
    telemetry = completion["training_selector_telemetry"]
    telemetry["inspected_saved_windows_selection_count"] = count
    telemetry["inspected_saved_windows"][0]["selection_count"] = count
    telemetry["inspected_saved_windows"][1]["selection_count"] = 0
    _write_json(path, completion)
    with pytest.raises(ValueError, match="training selector"):
        analyze_campaign(campaign, worlds_per_condition=3)


@pytest.mark.parametrize("field,value", [
    ("speed_cost", 0.1), ("guidance_width", .1),
    ("route_geometry", "straight"), ("safety_dose", 0.0),
])
def test_rejects_frozen_contract_drift(tmp_path, field, value):
    campaign = _campaign(tmp_path)
    for protocol in ("native", "common-window"):
        summary_path = campaign / "runs/run-0" / f"eval-{protocol}" / "summary.json"
        summary = json.loads(summary_path.read_text())
        for condition in summary["conditions"]:
            contract = condition["contract"]
            if field == "speed_cost": contract["speed_cost"]["coefficient"] = value
            if field == "guidance_width": contract["sampled_vic_treatment"]["guidance"]["width_m"] = value
            if field == "route_geometry": contract["sampled_vic_treatment"]["reference"]["path_shape"] = value
            if field == "safety_dose": contract["safety"]["cat_soft"]["imp_max_p"] = value
        _write_json(summary_path, summary)
    completion_path = campaign / "runs/run-0/completion.json"
    completion = json.loads(completion_path.read_text())
    contract = completion["strict_reload"]["live_contract"]
    if field == "speed_cost": contract["speed_cost"]["coefficient"] = value
    if field == "guidance_width": contract["sampled_vic_treatment"]["guidance"]["width_m"] = value
    if field == "route_geometry": contract["sampled_vic_treatment"]["reference"]["path_shape"] = value
    if field == "safety_dose": contract["safety"]["cat_soft"]["imp_max_p"] = value
    _write_json(completion_path, completion)
    with pytest.raises(ValueError, match="contract|speed cost|guidance|route|safety"):
        analyze_campaign(campaign, worlds_per_condition=3)


def test_rejects_measured_speed_without_finalized_hit(tmp_path):
    campaign = _campaign(tmp_path)
    path = campaign / "runs/run-0/eval-native/episodes.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["finalized"] = False
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="measured speed"):
        analyze_campaign(campaign, worlds_per_condition=3)


def test_rejects_tiny_j6_cap_drift(tmp_path):
    campaign = _campaign(tmp_path)
    path = campaign / "runs/run-0/eval-native/episodes.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["measurement"]["loads"]["cap_nms"][5] = CAPS[5] + 1e-8
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="J6 cap"):
        analyze_campaign(campaign, worlds_per_condition=3)


def test_rejects_cross_run_contract_drift_outside_anchored_fields(tmp_path):
    campaign = _campaign(tmp_path)
    completion_path = campaign / "runs/run-1/completion.json"
    completion = json.loads(completion_path.read_text())
    completion["strict_reload"]["live_contract"]["plant_identity"] = "different"
    _write_json(completion_path, completion)
    for protocol in ("native", "common-window"):
        summary_path = campaign / "runs/run-1" / f"eval-{protocol}" / "summary.json"
        summary = json.loads(summary_path.read_text())
        summary["conditions"][0]["contract"]["plant_identity"] = "different"
        _write_json(summary_path, summary)
    with pytest.raises(ValueError, match="differs across runs"):
        analyze_campaign(campaign, worlds_per_condition=3)


def test_rejects_unapproved_supplied_source_manifest(tmp_path):
    campaign = _campaign(tmp_path)
    (campaign / "source-4b1bf7e.sha256").write_text("not the approved inventory\n")
    with pytest.raises(ValueError, match="source manifest hash"):
        analyze_campaign(campaign, worlds_per_condition=3)


def test_rejects_uniform_sampled_gain_and_cat_config_drift(tmp_path):
    campaign = _campaign(tmp_path)
    for run in range(6):
        completion_path = campaign / "runs" / f"run-{run}" / "completion.json"
        completion = json.loads(completion_path.read_text())
        contract = completion["strict_reload"]["live_contract"]
        contract["sampled_pd"]["C"] = 1.4
        contract["safety"]["cat_soft"]["tau"] = .8
        _write_json(completion_path, completion)
        for protocol in ("native", "common-window"):
            summary_path = campaign / "runs" / f"run-{run}" / f"eval-{protocol}" / "summary.json"
            summary = json.loads(summary_path.read_text())
            for condition in summary["conditions"]:
                condition["contract"]["sampled_pd"]["C"] = 1.4
                condition["contract"]["safety"]["cat_soft"]["tau"] = .8
            _write_json(summary_path, summary)
    with pytest.raises(ValueError, match="sampled VIC|safety"):
        analyze_campaign(campaign, worlds_per_condition=3)


def test_rejects_finalized_event_with_null_measured_speed(tmp_path):
    campaign = _campaign(tmp_path)
    path = campaign / "runs/run-0/eval-native/episodes.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["measured_mps"] = None
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="finalized.*measured speed"):
        analyze_campaign(campaign, worlds_per_condition=3)
