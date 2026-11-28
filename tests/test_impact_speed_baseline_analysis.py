"""Behavioral tests for the versioned single-policy route baseline report."""

import copy
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch


CAPS = [0.369, 0.246, 0.738, 0.369, 0.246, 0.0164]
JOINTS = ["J1", "J2", "J3", "J4", "J5", "J6"]
LOAD_SIGNAL = (
    "per-physics SubstepImpulseAccumulator.impulse: "
    "max(current rolling Lambda, current control-step peak)"
)


def _torch_physics_duration(samples):
    return float((torch.tensor([samples], dtype=torch.long) * 0.00025)[0])
SPEED_COST = 0.8493676
CHECKPOINT_HASHES = {
    10: "5d106461e602fbbfe5a1ab9c97b4d860298bfb3760ec6384a3fdb1dc3eb43f54",
    11: "89cd86ca904854a39143a173e0a77217ed5b82710b509b0b90a696dd07dcd689",
    12: "bdb0bc0a7c4445a29b2b75fb06b654d30c44627a07b8bdfaaef9276d36ac1ead",
}


def analyzer():
    return importlib.import_module("scripts.analyze_impact_speed_baseline")


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False) + "\n")


def _joint_loads(peaks, observed_samples):
    return {
        "peak_nms": peaks,
        "utilization": [peak / cap for peak, cap in zip(peaks, CAPS)],
        "exceeded": [peak > cap for peak, cap in zip(peaks, CAPS)],
        "exceedance_samples": [5 if peak > cap else 0 for peak, cap in zip(peaks, CAPS)],
        # StrikeEvaluationCollector multiplies an int64 tensor by a Python float;
        # torch emits the resulting duration in float32.
        "exceedance_duration_s": [_torch_physics_duration(5) if peak > cap else 0.0
                                   for peak, cap in zip(peaks, CAPS)],
        "observed_samples": observed_samples,
    }


def _attempt(world, route, *, complete=True, accepted=True, velocity_peak=2.0,
             load_peak=0.01, samples=320, steps=4, depth_m=0.004,
             common_window_complete=True, window_samples=None, speed_incomplete=False,
             goal_mps=1.85):
    velocity = [velocity_peak] + [1.0] * 5
    velocity_crossed = [101 if value > 3.1415 else None for value in velocity]
    load_peaks = [load_peak] + [0.01] * 5
    load_crossed = [101 if value > cap else None for value, cap in zip(load_peaks, CAPS)]
    accepted_sample = 25 if accepted else None
    row_steps = steps
    if window_samples is None:
        window_samples = (200 if common_window_complete else
                          min(199, max(0, samples - accepted_sample + 1)) if accepted else 0)
    measurement_samples = window_samples
    episode_load = _joint_loads(load_peaks, samples)
    common_load_peaks = load_peaks if measurement_samples else [0.0] * 6
    common_load = _joint_loads(common_load_peaks, measurement_samples)
    return {
        "condition": 0,
        "world": world,
        "episode": 0,
        "episode_id": f"{world}:0",
        "route_sign": route,
        "complete": complete,
        "steps": row_steps,
        "hit": accepted,
        "miss": not accepted,
        "incomplete": speed_incomplete,
        "finalized": accepted and not speed_incomplete,
        "productive": accepted and not speed_incomplete,
        "charge_count": 1,
        "goal_mps": goal_mps,
        "selected_goal_mps": goal_mps,
        "selected_raw": 0.0,
        "selection_count": 1,
        "measured_mps": 1.72 if accepted and not speed_incomplete else None,
        "tracking_rms_mm": 6.0,
        "tracking_max_mm": 12.0,
        "nail_depth_peak_m": depth_m,
        "measurement": {
            "miss": not accepted,
            "native": {"finalized": accepted and not speed_incomplete},
            "common_window": {
                "required_samples": 200,
                "window_samples": measurement_samples,
                "window_complete": common_window_complete,
                "censored": not common_window_complete,
                "observed_duration_s": measurement_samples * 0.00025,
                "censor_reason": None if common_window_complete else "measurement_window_incomplete",
                "axial_positive_ns": 0.12 if common_window_complete else 0.04,
            },
            "loads": {
                "cap_nms": CAPS,
                "cadence_s": 0.00025,
                "signal": LOAD_SIGNAL,
                "episode": episode_load,
                "common_window": common_load,
            },
            "precontact_path": {
                "sample_count": 32,
                "rms_m": 0.006,
                "max_m": 0.012,
                "coverage": 0.5,
                "observed_bin_rms_m": 0.008,
                "observed_bin_max_m": 0.012,
                "skipped_bins": list(range(8, 16)),
                "bins": ([
                    {"sample_count": count, "rms_m": (128 ** 0.5) / 1000,
                     "max_m": 0.012}
                    for count in (2, 2, 2, 3)
                ] + [
                    {"sample_count": count, "rms_m": 0.0, "max_m": 0.0}
                    for count in (5, 6, 6, 6)
                ] + [
                    {"sample_count": 0, "rms_m": None, "max_m": None}
                    for _ in range(8)
                ]),
            },
        },
        "contact_safety_timing": {
            "schema_version": "contact_safety_timing_v1",
            "sample_count": samples,
            "episode_steps": row_steps,
            "physics_dt_s": 0.00025,
            "accepted_contact_sample": accepted_sample,
            "first_raw_contact_sample": accepted_sample,
            "termination_reasons": "success" if complete and accepted else (
                "timeout" if complete else "evaluation_horizon"
            ),
            "joint_velocity": {
                "joint_names": JOINTS,
                "limit_rad_s": 3.1415,
                "peak_abs_rad_s": velocity,
                "exceedance_samples": [5 if value > 3.1415 else 0 for value in velocity],
                "first_crossing_sample": velocity_crossed,
            },
            "joint_load": {
                "joint_names": JOINTS,
                "caps_nms": CAPS,
                "peak_nms": load_peaks,
                "exceedance_samples": [5 if value > cap else 0 for value, cap in zip(load_peaks, CAPS)],
                "first_crossing_sample": load_crossed,
            },
        },
    }


def _contract():
    return {
        "speed_mode": "policy",
        "speed_bounds_mps": [1.5, 2.2],
        "speed_cost": {"coefficient": SPEED_COST},
        "controller_identity": "sampled_vic500_v1",
        "action_type": "joint_position_variable_impedance_sampled_pd",
        "sampled_pd": {
            "version": "variable_impedance_pd500_v1",
            "gain_mode": "variable",
            "physics_dt_s": 0.00025,
            "pd_dt_s": 0.002,
            "policy_dt_s": 0.02,
        },
        "safety": {
            "cat_soft": {
                "imp_limit": CAPS,
                "limit": 3.1415,
                "use_vel": True,
                "use_impulse": True,
                "imp_max_p": 0.2,
                "vel_detection": "substep",
            },
            "substep_impulse": {"event_window_substeps": 200},
        },
    }


def _route_summary(rows):
    routes = {}
    for route in (-1, 0, 1):
        group = [row for row in rows if row["route_sign"] == route]
        complete_depths = [row["nail_depth_peak_m"] * 1000 for row in group if row["complete"]]
        censored_depths = [row["nail_depth_peak_m"] * 1000 for row in group if not row["complete"]]
        measured = [row["measured_mps"] for row in group if row["measured_mps"] is not None]
        path = [row["measurement"]["precontact_path"]["observed_bin_rms_m"] * 1000 for row in group]
        routes[str(route)] = {
            "attempts": len(group),
            "hits": sum(row["hit"] for row in group),
            "misses": sum(row["miss"] for row in group),
            "selector_selections": len(group),
            "requested_goal_mps": {"mean": 1.85, "count": len(group)},
            "selected_goal_mps": {"mean": 1.85, "count": len(group)},
            "achieved_speed_mps": {"mean": sum(measured) / len(measured) if measured else None,
                                    "count": len(measured)},
            "peak_sampled_nail_depth_mm": {
                "mean": sum(complete_depths) / len(complete_depths) if complete_depths else None,
                "count": len(complete_depths),
            },
            "complete_depth_attempts": len(complete_depths),
            "censored_depth_attempts": len(group) - len(complete_depths),
            "censored_observed_peak_depth_mm": {
                "mean": sum(censored_depths) / len(censored_depths) if censored_depths else None,
                "count": len(censored_depths),
            },
            "complete_common_windows": sum(row["measurement"]["common_window"]["window_complete"]
                                            for row in group),
            "positive_axial_impulse_50ms_ns": {"mean": 0.12, "count": sum(
                row["measurement"]["common_window"]["window_complete"] for row in group
            )},
            "any_joint_load_cap_exceedance_attempts": sum(
                any(row["measurement"]["loads"]["episode"]["exceeded"]) for row in group
            ),
            "precontact_observed_bin_rms_mm": {"mean": sum(path) / len(path), "count": len(path)},
        }
    return {
        "first_episode_count": len(rows),
        "route_counts": {str(route): sum(row["route_sign"] == route for row in rows)
                         for route in (-1, 0, 1)},
        "required_route_signs": [-1, 0, 1],
        "peak_sampled_nail_depth_mm": {"mean": sum(row["nail_depth_peak_m"] * 1000
                                                     for row in rows if row["complete"])
                                        / sum(row["complete"] for row in rows),
                                        "count": sum(row["complete"] for row in rows)},
        "complete_depth_attempts": sum(row["complete"] for row in rows),
        "censored_depth_attempts": sum(not row["complete"] for row in rows),
        "censored_observed_peak_depth_mm": {
            "mean": next((row["nail_depth_peak_m"] * 1000 for row in rows if not row["complete"]), None),
            "count": sum(not row["complete"] for row in rows),
        },
        "routes": routes,
    }


def _campaign(tmp_path, *, checkpoint_rows=None):
    checkpoint_rows = checkpoint_rows or {
        10: [_attempt(0, -1), _attempt(1, 0, accepted=False, depth_m=0.012,
                                      common_window_complete=False),
             _attempt(2, 1, complete=False, speed_incomplete=True, samples=64, steps=2,
                      depth_m=0.020, common_window_complete=False)],
        11: [_attempt(0, -1), _attempt(1, 0), _attempt(2, 1)],
        12: [_attempt(0, -1), _attempt(1, 0), _attempt(2, 1)],
    }
    run_indices = {10: 1, 11: 3, 12: 5}
    for seed, rows in checkpoint_rows.items():
        digest = CHECKPOINT_HASHES[seed]
        route = _route_summary(rows)
        result_dir = tmp_path / "evaluations" / f"seed-{seed}"
        eval_dir = result_dir / "common-window"
        eval_dir.mkdir(parents=True)
        completion = {
            "schema_version": "z1_impact_speed_policy_baseline_run_v1",
            "status": "completed",
            "training_run_index": run_indices[seed],
            "training_seed": seed,
            "checkpoint_sha256": digest,
            "evaluation_seed": 20260928,
            "worlds": len(rows),
            "measurement_protocol": "common-window",
            "learning_updates": 0,
        }
        (eval_dir / "episodes.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        summary = {
            "task": "Unitree-Z1-Hammer-Quintic-ThreeStarts-ImpactSpeed",
            "mode": "policy",
            "seed": 20260928,
            "actor_status": "checkpoint",
            "checkpoint_sha256": digest,
            "learning_updates": 0,
            "contact_safety_summary_enabled": True,
            "completed_episodes": sum(row["complete"] for row in rows),
            "timeout_count": sum(row["timeout"] if "timeout" in row else False for row in rows),
            "conditions": [{
                "goal_mps": None,
                "condition_role": "single_condition",
                "contract": _contract(),
                "measurement": {
                    "protocol": "common-window",
                    "success_reset_override": True,
                    "physics_dt_s": 0.00025,
                    "termination_check_cadence_s": 0.02,
                    "required_window_samples": 200,
                    "window_duration_s": 0.05,
                    "path_bins": 16,
                    "impulse_dose": 0.2,
                    "load_signal": LOAD_SIGNAL,
                },
                "selector_validation": {
                    "first_episode_count": len(rows),
                    "expected_per_episode": 1,
                    "episodes_with_expected_count": len(rows),
                    "total_selections": len(rows),
                },
                "contact_safety_timing": {
                    "schema_version": "contact_safety_timing_v1",
                    "first_episode_count": len(rows),
                    "timed_episode_count": len(rows),
                    "completed_episode_count": sum(row["complete"] for row in rows),
                    "missing_episode_count": 0,
                    "observer_source_sha256": "a" * 64,
                },
                "route_stratified": route,
            }],
        }
        _write_json(eval_dir / "summary.json", summary)
        completion["summary_sha256"] = hashlib.sha256((eval_dir / "summary.json").read_bytes()).hexdigest()
        completion["episodes_sha256"] = hashlib.sha256((eval_dir / "episodes.jsonl").read_bytes()).hexdigest()
        _write_json(result_dir / "completion.json", completion)
    return tmp_path


def test_report_keeps_misses_positive_depth_and_marks_unobserved_safety_unknown(tmp_path):
    report = analyzer().analyze_campaign(_campaign(tmp_path), expected_worlds=3)

    assert report["schema"] == "z1_impact_speed_policy_baseline_v1"
    seed10 = next(row for row in report["checkpoints"] if row["training_seed"] == 10)
    assert seed10["attempted"] == 3
    assert seed10["accepted_contact_attempts"] == 2
    assert seed10["no_contact_task_misses"] == 1
    assert seed10["speed_event_incomplete"] == 1
    assert seed10["common_window_censored"] == 2
    assert seed10["completed_episodes"] == 2
    assert seed10["censored_episodes"] == 1
    assert seed10["complete_depth_attempts"] == 2
    assert seed10["complete_case_peak_sampled_nail_depth_mm"]["mean"] == pytest.approx(8.0)
    assert seed10["censored_observed_peak_depth_mm"]["mean"] == pytest.approx(20.0)
    assert seed10["nail_depth_by_all_six_limit_status"]["pass"]["attempts"] == 2
    assert seed10["nail_depth_by_all_six_limit_status"]["pass"][
        "complete_case_peak_sampled_nail_depth_mm"]["mean"] == pytest.approx(8.0)
    assert seed10["nail_depth_by_all_six_limit_status"]["pass"]["productive_safe_hits"] == 1
    assert sum(seed10["nail_depth_by_all_six_limit_status"][status]["attempts"]
               for status in ("pass", "fail", "unknown")) == seed10["attempted"]

    miss = next(row for row in report["per_attempt"] if row["training_seed"] == 10 and row["world"] == 1)
    assert miss["task_outcome"] == "completed_no_accepted_contact_miss"
    assert miss["overall_all_six_joint_limits"] == "pass"
    assert miss["productive"] is False
    assert miss["peak_sampled_nail_depth_mm"] == pytest.approx(12.0)

    censored = next(row for row in report["per_attempt"] if row["training_seed"] == 10 and row["world"] == 2)
    assert censored["all_six_velocity_status"] == "unknown"
    assert censored["all_six_production_load_status"] == "unknown"
    assert censored["overall_all_six_joint_limits"] == "unknown"
    assert censored["observed_peak_sampled_nail_depth_mm"] == pytest.approx(20.0)


def test_observed_crossing_fails_censored_attempt_and_joint_limits_stay_on_same_row(tmp_path):
    rows = {
        10: [_attempt(0, -1, velocity_peak=3.2), _attempt(1, 0, load_peak=0.4),
             _attempt(2, 1)],
        11: [_attempt(0, -1), _attempt(1, 0), _attempt(2, 1)],
        12: [_attempt(0, -1), _attempt(1, 0), _attempt(2, 1)],
    }
    report = analyzer().analyze_campaign(_campaign(tmp_path, checkpoint_rows=rows), expected_worlds=3)

    seed10 = next(row for row in report["checkpoints"] if row["training_seed"] == 10)
    assert seed10["attempts_all_six_velocity"]["fail"] == 1
    assert seed10["attempts_all_six_production_load"]["fail"] == 1
    assert seed10["attempts_all_six_joint_limits"]["pass"] == 1
    assert seed10["attempts_all_six_joint_limits"]["fail"] == 2
    velocity_failure = next(row for row in report["per_attempt"] if row["training_seed"] == 10 and row["world"] == 0)
    load_failure = next(row for row in report["per_attempt"] if row["training_seed"] == 10 and row["world"] == 1)
    assert velocity_failure["all_six_velocity_status"] == "fail"
    assert velocity_failure["all_six_production_load_status"] == "pass"
    assert load_failure["all_six_velocity_status"] == "pass"
    assert load_failure["all_six_production_load_status"] == "fail"


def test_torch_float32_exceedance_duration_is_valid(tmp_path):
    rows = {
        10: [_attempt(0, -1, load_peak=0.4), _attempt(1, 0), _attempt(2, 1)],
        11: [_attempt(0, -1), _attempt(1, 0), _attempt(2, 1)],
        12: [_attempt(0, -1), _attempt(1, 0), _attempt(2, 1)],
    }

    report = analyzer().analyze_campaign(
        _campaign(tmp_path, checkpoint_rows=rows), expected_worlds=3,
    )

    attempt = next(row for row in report["per_attempt"]
                   if row["training_seed"] == 10 and row["world"] == 0)
    assert attempt["all_six_production_load_status"] == "fail"


@pytest.mark.parametrize("sample_count", [1, 2, 5, 9, 10, 11, 15, 34, 200, 80000])
def test_physics_duration_matches_native_torch_promotion(sample_count):
    value = _torch_physics_duration(sample_count)

    analyzer()._close_physics_duration(value, sample_count, "test duration")


def test_float32_encoded_policy_upper_speed_bound_is_valid(tmp_path):
    rows = {
        10: [_attempt(0, -1, goal_mps=2.200000047683716),
             _attempt(1, 0), _attempt(2, 1)],
        11: [_attempt(0, -1), _attempt(1, 0), _attempt(2, 1)],
        12: [_attempt(0, -1), _attempt(1, 0), _attempt(2, 1)],
    }

    report = analyzer().analyze_campaign(
        _campaign(tmp_path, checkpoint_rows=rows), expected_worlds=3,
    )

    attempt = next(row for row in report["per_attempt"]
                   if row["training_seed"] == 10 and row["world"] == 0)
    assert attempt["selected_terminal_speed_mps"] == pytest.approx(2.200000047683716)


def test_common_window_load_cannot_exceed_enclosing_episode_load(tmp_path):
    contradictory = _attempt(0, -1)
    common = contradictory["measurement"]["loads"]["common_window"] = copy.deepcopy(
        contradictory["measurement"]["loads"]["common_window"]
    )
    common["peak_nms"][0] = 0.4
    common["utilization"][0] = 0.4 / CAPS[0]
    common["exceeded"][0] = True
    common["exceedance_samples"][0] = 5
    common["exceedance_duration_s"][0] = _torch_physics_duration(5)
    rows = {
        10: [contradictory, _attempt(1, 0), _attempt(2, 1)],
        11: [_attempt(0, -1), _attempt(1, 0), _attempt(2, 1)],
        12: [_attempt(0, -1), _attempt(1, 0), _attempt(2, 1)],
    }

    with pytest.raises(ValueError, match="common-window.*episode|episode.*common-window|subset"):
        analyzer().analyze_campaign(
            _campaign(tmp_path, checkpoint_rows=rows), expected_worlds=3,
        )


def test_hit_with_partial_contact_window_is_unknown_even_when_episode_is_complete(tmp_path):
    rows = {
        10: [_attempt(0, -1, samples=320, steps=4, window_samples=64,
                      common_window_complete=False),
             _attempt(1, 0), _attempt(2, 1)],
        11: [_attempt(0, -1), _attempt(1, 0), _attempt(2, 1)],
        12: [_attempt(0, -1), _attempt(1, 0), _attempt(2, 1)],
    }
    report = analyzer().analyze_campaign(_campaign(tmp_path, checkpoint_rows=rows), expected_worlds=3)

    attempt = next(row for row in report["per_attempt"]
                   if row["training_seed"] == 10 and row["world"] == 0)
    assert attempt["episode_complete"] is True
    assert attempt["common_window_censored"] is True
    assert attempt["safety_coverage_complete"] is False
    assert attempt["all_six_velocity_status"] == "unknown"
    assert attempt["all_six_production_load_status"] == "unknown"


def test_completed_contact_window_cannot_exceed_episode_samples_after_onset(tmp_path):
    rows = {
        10: [_attempt(0, -1, samples=160, steps=2, window_samples=200,
                      common_window_complete=True), _attempt(1, 0), _attempt(2, 1)],
        11: [_attempt(0, -1), _attempt(1, 0), _attempt(2, 1)],
        12: [_attempt(0, -1), _attempt(1, 0), _attempt(2, 1)],
    }

    with pytest.raises(ValueError, match="contact-window|onset|available samples"):
        analyzer().analyze_campaign(_campaign(tmp_path, checkpoint_rows=rows), expected_worlds=3)


def test_clamped_depth_bound_and_distinct_spline_diagnostics_are_preserved(tmp_path):
    campaign = _campaign(tmp_path)
    path = campaign / "evaluations/seed-10/common-window/episodes.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["nail_depth_peak_m"] = 0.050
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    summary_path = campaign / "evaluations/seed-10/common-window/summary.json"
    summary = json.loads(summary_path.read_text())
    route = summary["conditions"][0]["route_stratified"]
    route["routes"]["-1"]["peak_sampled_nail_depth_mm"] = {"mean": 50.0, "count": 1}
    route["peak_sampled_nail_depth_mm"] = {"mean": 31.0, "count": 2}
    _write_json(summary_path, summary)
    completion_path = campaign / "evaluations/seed-10/completion.json"
    completion = json.loads(completion_path.read_text())
    completion["episodes_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    completion["summary_sha256"] = hashlib.sha256(summary_path.read_bytes()).hexdigest()
    _write_json(completion_path, completion)
    with pytest.raises(ValueError, match="32 mm|clamp|depth"):
        analyzer().analyze_campaign(campaign, expected_worlds=3)

    campaign = _campaign(tmp_path / "valid")
    report = analyzer().analyze_campaign(campaign, expected_worlds=3)
    attempt = report["per_attempt"][0]
    assert attempt["policy_latched_full_episode_spline_error_rms_mm"] == pytest.approx(6.0)
    assert attempt["policy_latched_full_episode_spline_error_max_mm"] == pytest.approx(12.0)
    assert attempt["precontact_geometric_path_rms_mm"] == pytest.approx(6.0)
    assert attempt["precontact_geometric_path_max_mm"] == pytest.approx(12.0)
    assert attempt["precontact_path_bin_coverage"] == pytest.approx(0.5)
    assert attempt["precontact_observed_bin_rms_mm"] == pytest.approx(8.0)


def test_exact_float32_representation_of_32mm_clamp_is_accepted(tmp_path):
    depth_at_float32_clamp = 0.03200000151991844
    rows = {
        10: [_attempt(0, -1, depth_m=depth_at_float32_clamp),
             _attempt(1, 0), _attempt(2, 1)],
        11: [_attempt(0, -1), _attempt(1, 0), _attempt(2, 1)],
        12: [_attempt(0, -1), _attempt(1, 0), _attempt(2, 1)],
    }

    report = analyzer().analyze_campaign(
        _campaign(tmp_path, checkpoint_rows=rows), expected_worlds=3,
    )

    attempt = next(row for row in report["per_attempt"]
                   if row["training_seed"] == 10 and row["world"] == 0)
    assert attempt["peak_sampled_nail_depth_mm"] == pytest.approx(32.00000151991844)


def test_raw_rows_reject_inconsistent_observed_load_crossing_before_aggregation(tmp_path):
    campaign = _campaign(tmp_path)
    path = campaign / "evaluations/seed-10/common-window/episodes.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["measurement"]["loads"]["episode"]["exceeded"][0] = True
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    completion_path = campaign / "evaluations/seed-10/completion.json"
    completion = json.loads(completion_path.read_text())
    completion["episodes_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    _write_json(completion_path, completion)

    with pytest.raises(ValueError, match="exceedance|peak|crossing"):
        analyzer().analyze_campaign(campaign, expected_worlds=3)


def test_incomplete_no_contact_is_censored_not_a_completed_task_miss(tmp_path):
    rows = {
        10: [_attempt(0, -1), _attempt(1, 0, accepted=False, depth_m=0.012,
                                      common_window_complete=False),
             _attempt(2, 1, complete=False, accepted=False, samples=64, steps=2,
                      depth_m=0.020, common_window_complete=False)],
        11: [_attempt(0, -1), _attempt(1, 0), _attempt(2, 1)],
        12: [_attempt(0, -1), _attempt(1, 0), _attempt(2, 1)],
    }
    report = analyzer().analyze_campaign(_campaign(tmp_path, checkpoint_rows=rows), expected_worlds=3)

    seed10 = next(row for row in report["checkpoints"] if row["training_seed"] == 10)
    assert seed10["completed_no_contact_task_misses"] == 1
    assert seed10["censored_no_contact_attempts"] == 1
    censored = next(row for row in report["per_attempt"]
                    if row["training_seed"] == 10 and row["world"] == 2)
    assert censored["task_outcome"] == "censored_no_contact_observed"
    assert censored["productive"] is False


def test_cli_runs_versioned_baseline_input_mode(tmp_path):
    campaign = _campaign(tmp_path)
    utility = Path(__file__).resolve().parents[1] / "scripts/analyze_impact_speed_baseline.py"
    proc = subprocess.run([sys.executable, str(utility), str(campaign), "--expected-worlds", "3"],
                          capture_output=True, text=True)

    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report["schema"] == "z1_impact_speed_policy_baseline_v1"
    assert len(report["per_attempt"]) == 9
