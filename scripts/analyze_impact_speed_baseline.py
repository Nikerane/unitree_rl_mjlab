"""Validate and summarize the versioned autonomous-policy impact baseline.

This is intentionally separate from the historical six-run pilot analyzer.
It reads one common-window evaluation for each of the three pinned policy
checkpoints; it never loads a model or starts a simulator.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import struct
import sys


TASK = "Unitree-Z1-Hammer-Quintic-ThreeStarts-ImpactSpeed"
SCHEMA = "z1_impact_speed_policy_baseline_v1"
RUN_SCHEMA = "z1_impact_speed_policy_baseline_run_v1"
EVALUATION_SEED = 20260928
EVALUATION_WORLDS = 384
PROTOCOL = "common-window"
BOUNDS_MPS = (1.5, 2.2)


def _float32(value: float) -> float:
    return struct.unpack("=f", struct.pack("=f", float(value)))[0]


BOUNDS_FLOAT32_MPS = tuple(_float32(bound) for bound in BOUNDS_MPS)
SPEED_COST = 0.8493676
PHYSICS_DT_S = 0.00025
POLICY_DT_S = 0.02
SUBSTEPS_PER_POLICY_STEP = 80
VELOCITY_LIMIT_RAD_S = 3.1415
NAIL_DEPTH_CLAMP_M = 0.032
NAIL_DEPTH_CLAMP_MAX_M = _float32(NAIL_DEPTH_CLAMP_M)
CAPS_NMS = (0.369, 0.246, 0.738, 0.369, 0.246, 0.0164)
ROUTES = (-1, 0, 1)
LOAD_SIGNAL = (
    "per-physics SubstepImpulseAccumulator.impulse: "
    "max(current rolling Lambda, current control-step peak)"
)
CHECKPOINTS = (
    {"training_run_index": 1, "training_seed": 10,
     "checkpoint_sha256": "5d106461e602fbbfe5a1ab9c97b4d860298bfb3760ec6384a3fdb1dc3eb43f54"},
    {"training_run_index": 3, "training_seed": 11,
     "checkpoint_sha256": "89cd86ca904854a39143a173e0a77217ed5b82710b509b0b90a696dd07dcd689"},
    {"training_run_index": 5, "training_seed": 12,
     "checkpoint_sha256": "bdb0bc0a7c4445a29b2b75fb06b654d30c44627a07b8bdfaaef9276d36ac1ead"},
)


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _is_number(value) -> bool:
    return (type(value) in (int, float) and math.isfinite(value))


def _number(value, label: str, *, minimum: float | None = None) -> float:
    _require(_is_number(value), f"{label}: expected a finite number")
    result = float(value)
    if minimum is not None:
        _require(result >= minimum, f"{label}: expected >= {minimum}")
    return result


def _close(actual, expected, label: str, *, tolerance: float = 1e-9) -> None:
    _require(_is_number(actual) and math.isclose(
        float(actual), expected, rel_tol=tolerance, abs_tol=tolerance,
    ), f"{label}: expected {expected}, got {actual}")


def _close_physics_duration(actual, samples: int, label: str) -> None:
    """Accept Python-double or producer-native float32 serialization of N * physics dt."""
    _require(_is_number(actual), f"{label}: expected a finite duration")
    expected_double = samples * PHYSICS_DT_S
    # Tensor * Python-scalar promotion converts both the integral tensor and
    # the timestep to float32 before multiplication in StrikeEvaluationCollector.
    expected_torch_float32 = _float32(_float32(float(samples)) * _float32(PHYSICS_DT_S))
    valid = any(math.isclose(float(actual), expected, rel_tol=1e-12, abs_tol=1e-12)
                for expected in (expected_double, expected_torch_float32))
    _require(valid,
             f"{label}: expected duration for {samples} physics samples, got {actual}")


def _read_json(path: Path) -> dict:
    value = json.loads(Path(path).read_text())
    _require(isinstance(value, dict), f"{path}: expected a JSON object")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_rows(path: Path) -> list[dict]:
    rows = []
    with Path(path).open() as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: malformed episode JSON") from exc
            _require(isinstance(row, dict), f"{path}:{line_number}: episode row must be an object")
            rows.append(row)
    _require(bool(rows), f"{path}: no episode rows")
    return rows


def _validate_contract(contract: dict, label: str) -> tuple[float, list[float]]:
    try:
        _require(contract["speed_mode"] == "policy"
                 and contract["speed_bounds_mps"] == list(BOUNDS_MPS),
                 f"{label}: autonomous speed contract mismatch")
        _close(contract["speed_cost"]["coefficient"], SPEED_COST,
               f"{label}: speed cost", tolerance=1e-12)
        _require(contract["controller_identity"] == "sampled_vic500_v1"
                 and contract["action_type"] == "joint_position_variable_impedance_sampled_pd",
                 f"{label}: sampled variable-impedance controller mismatch")
        sampled = contract["sampled_pd"]
        _require(sampled["version"] == "variable_impedance_pd500_v1"
                 and sampled["gain_mode"] == "variable",
                 f"{label}: variable sampled-PD contract mismatch")
        _close(sampled["physics_dt_s"], PHYSICS_DT_S, f"{label}: physics cadence", tolerance=1e-12)
        _close(sampled["policy_dt_s"], POLICY_DT_S, f"{label}: policy cadence", tolerance=1e-12)
        cat = contract["safety"]["cat_soft"]
        caps = cat["imp_limit"]
        _require(isinstance(caps, list) and len(caps) == 6
                 and all(_is_number(value) for value in caps)
                 and tuple(float(value) for value in caps) == CAPS_NMS,
                 f"{label}: production-load cap vector mismatch")
        _require(cat["use_vel"] is True and cat["use_impulse"] is True
                 and cat["vel_detection"] == "substep",
                 f"{label}: one or more production safety channels are disabled")
        _close(cat["limit"], VELOCITY_LIMIT_RAD_S, f"{label}: joint-velocity limit", tolerance=1e-12)
        _close(cat["imp_max_p"], 0.2, f"{label}: CaT impulse setting", tolerance=1e-12)
        _require(contract["safety"]["substep_impulse"]["event_window_substeps"] == 200,
                 f"{label}: production-load window mismatch")
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"{label}: frozen policy/safety contract is incomplete") from exc
    return VELOCITY_LIMIT_RAD_S, [float(value) for value in caps]


def _validate_manifest(completion: dict, spec: dict, result_dir: Path,
                        summary_path: Path, episodes_path: Path,
                        expected_worlds: int, label: str) -> None:
    _require(completion.get("schema_version") == RUN_SCHEMA
             and completion.get("status") == "completed"
             and completion.get("training_run_index") == spec["training_run_index"]
             and completion.get("training_seed") == spec["training_seed"]
             and completion.get("checkpoint_sha256") == spec["checkpoint_sha256"]
             and completion.get("evaluation_seed") == EVALUATION_SEED
             and completion.get("worlds") == expected_worlds
             and completion.get("measurement_protocol") == PROTOCOL
             and completion.get("learning_updates") == 0,
             f"{label}: completion manifest identity or evaluation contract mismatch")
    _require(completion.get("summary_sha256") == _sha256(summary_path),
             f"{label}: summary checksum mismatch")
    _require(completion.get("episodes_sha256") == _sha256(episodes_path),
             f"{label}: episode-row checksum mismatch")


def _validate_six_vector(values, label: str, *, nonnegative: bool = True) -> list[float]:
    _require(isinstance(values, list) and len(values) == 6,
             f"{label}: expected six ordered joint values")
    result = [_number(value, f"{label} J{joint + 1}", minimum=0.0 if nonnegative else None)
              for joint, value in enumerate(values)]
    return result


def _validate_attempt(row: dict, *, expected_worlds: int, velocity_limit: float,
                      caps: list[float], joint_names: list[str] | None,
                      label: str) -> tuple[dict, list[str]]:
    _require(row.get("condition") == 0 and row.get("episode") == 0,
             f"{label}: expected the first episode of the single autonomous condition")
    world = row.get("world")
    _require(type(world) is int and 0 <= world < expected_worlds
             and row.get("episode_id") == f"{world}:0",
             f"{label}: invalid first-attempt identity")
    route = row.get("route_sign")
    _require(type(route) is int and route in ROUTES, f"{label}: invalid spline route")
    for key in ("complete", "hit", "miss", "incomplete", "finalized", "productive"):
        _require(type(row.get(key)) is bool, f"{label}: {key} must be boolean")
    _require(not (row["miss"] and row["incomplete"]),
             f"{label}: speed event cannot be both miss and incomplete")
    _require(row["hit"] is not bool(row["measurement"].get("miss")),
             f"{label}: accepted-contact and onset-miss indicators disagree")
    _require(type(row.get("steps")) is int and row["steps"] > 0,
             f"{label}: invalid policy-step count")
    _require(row.get("selection_count") == 1,
             f"{label}: autonomous policy must select one terminal-speed target")
    goal = _number(row.get("goal_mps"), f"{label}: terminal-speed goal")
    selected = _number(row.get("selected_goal_mps"), f"{label}: selected terminal speed")
    _require(BOUNDS_FLOAT32_MPS[0] - 1e-8 <= goal <= BOUNDS_FLOAT32_MPS[1] + 1e-8
             and BOUNDS_FLOAT32_MPS[0] - 1e-8 <= selected <= BOUNDS_FLOAT32_MPS[1] + 1e-8,
             f"{label}: selected speed is outside frozen bounds")
    _close(goal, selected, f"{label}: selected and latched speed differ", tolerance=1e-7)

    measurement = row.get("measurement")
    _require(isinstance(measurement, dict), f"{label}: measurement evidence is missing")
    common = measurement.get("common_window")
    _require(isinstance(common, dict), f"{label}: common-window evidence is missing")
    _require(common.get("required_samples") == 200
             and type(common.get("window_samples")) is int
             and 0 <= common["window_samples"] <= 200
             and common.get("window_complete") is (common["window_samples"] == 200)
             and common.get("censored") is (common["window_samples"] < 200),
             f"{label}: common-window censoring evidence is inconsistent")
    _close(common.get("observed_duration_s"), common["window_samples"] * PHYSICS_DT_S,
           f"{label}: common-window observed duration", tolerance=1e-12)
    if common["window_complete"]:
        _require(common.get("censor_reason") is None,
                 f"{label}: complete common window has a censor reason")
    else:
        _require(bool(common.get("censor_reason")),
                 f"{label}: censored common window lacks a reason")

    path = measurement.get("precontact_path")
    _require(isinstance(path, dict), f"{label}: geometric precontact path evidence is missing")
    path_samples = path.get("sample_count")
    _require(type(path_samples) is int and path_samples >= 0,
             f"{label}: invalid geometric precontact sample count")
    path_rms, path_max = path.get("rms_m"), path.get("max_m")
    if path_samples:
        path_rms = _number(path_rms, f"{label}: geometric precontact path RMS", minimum=0.0)
        path_max = _number(path_max, f"{label}: geometric precontact path maximum", minimum=0.0)
    else:
        _require(path_rms is None and path_max is None,
                 f"{label}: empty geometric path must have null RMS and maximum")
    coverage = _number(path.get("coverage"), f"{label}: geometric path bin coverage", minimum=0.0)
    _require(coverage <= 1.0, f"{label}: geometric path bin coverage exceeds one")
    skipped_bins, bins = path.get("skipped_bins"), path.get("bins")
    _require(isinstance(skipped_bins, list) and all(type(item) is int for item in skipped_bins)
             and skipped_bins == sorted(set(skipped_bins))
             and all(0 <= item < 16 for item in skipped_bins)
             and isinstance(bins, list) and len(bins) == 16,
             f"{label}: geometric path bins/skipped-bin record is invalid")
    for index, item in enumerate(bins):
        _require(isinstance(item, dict) and type(item.get("sample_count")) is int
                 and item["sample_count"] >= 0,
                 f"{label}: invalid geometric path bin {index}")
        if item["sample_count"]:
            _number(item.get("rms_m"), f"{label}: geometric path bin {index} RMS", minimum=0.0)
            _number(item.get("max_m"), f"{label}: geometric path bin {index} maximum", minimum=0.0)
            _require(index not in skipped_bins,
                     f"{label}: populated geometric path bin is marked skipped")
        else:
            _require(item.get("rms_m") is None and item.get("max_m") is None
                     and index in skipped_bins,
                     f"{label}: empty geometric path bin is not marked skipped")
    _close(coverage, (16 - len(skipped_bins)) / 16,
           f"{label}: geometric path bin coverage")
    _require(sum(item["sample_count"] for item in bins) == path_samples,
             f"{label}: geometric path bin counts disagree with precontact sample count")
    observed_bin_rms = path.get("observed_bin_rms_m")
    observed_bin_max = path.get("observed_bin_max_m")
    if len(skipped_bins) < 16:
        observed_bin_rms = _number(observed_bin_rms, f"{label}: observed-bin path RMS", minimum=0.0)
        observed_bin_max = _number(observed_bin_max, f"{label}: observed-bin path maximum", minimum=0.0)
        observed = [item for item in bins if item["sample_count"]]
        expected_bin_rms = math.sqrt(sum(item["rms_m"] ** 2 for item in observed) / len(observed))
        _close(observed_bin_rms, expected_bin_rms,
               f"{label}: observed-bin path RMS consistency")
        _close(observed_bin_max, max(item["max_m"] for item in observed),
               f"{label}: observed-bin path maximum consistency")
        expected_path_rms = math.sqrt(sum(
            item["sample_count"] * item["rms_m"] ** 2 for item in observed
        ) / path_samples)
        _close(path_rms, expected_path_rms, f"{label}: precontact path RMS consistency")
        _close(path_max, max(item["max_m"] for item in observed),
               f"{label}: precontact path maximum consistency")
    else:
        _require(observed_bin_rms is None and observed_bin_max is None,
                 f"{label}: no observed path bins must have null summaries")

    loads = measurement.get("loads")
    _require(isinstance(loads, dict), f"{label}: production-load evidence is missing")
    _require(loads.get("cap_nms") == caps and loads.get("signal") == LOAD_SIGNAL,
             f"{label}: production-load caps or signal changed")
    _close(loads.get("cadence_s"), PHYSICS_DT_S, f"{label}: production-load cadence", tolerance=1e-12)
    episode_load = loads.get("episode")
    common_load = loads.get("common_window")
    _require(isinstance(episode_load, dict) and isinstance(common_load, dict),
             f"{label}: episode/common-window load records are missing")

    def validate_load_interval(item: dict, name: str,
                               expected_samples: int | None = None) -> tuple[list[float], list[int]]:
        observed = item.get("observed_samples")
        _require(type(observed) is int and observed >= 0
                 and (expected_samples is None or observed == expected_samples),
                 f"{label}: {name} load observation sample count disagrees with its window")
        if name == "episode":
            _require(observed > 0, f"{label}: no episode-wide production-load samples were recorded")
        interval_peaks = _validate_six_vector(item.get("peak_nms"), f"{label}: {name} load peaks")
        utilizations = _validate_six_vector(item.get("utilization"),
                                             f"{label}: {name} load utilization")
        exceeded = item.get("exceeded")
        samples = item.get("exceedance_samples")
        durations = item.get("exceedance_duration_s")
        _require(isinstance(exceeded, list) and len(exceeded) == 6
                 and all(type(value) is bool for value in exceeded)
                 and isinstance(samples, list) and len(samples) == 6
                 and isinstance(durations, list) and len(durations) == 6,
                 f"{label}: {name} load crossing vectors must contain six joints")
        for joint, (peak, cap, utilization, did_exceed, count, duration) in enumerate(
                zip(interval_peaks, caps, utilizations, exceeded, samples, durations)):
            _close(utilization, peak / cap, f"{label}: {name} J{joint + 1} utilization")
            _require(did_exceed is (peak > cap),
                     f"{label}: {name} J{joint + 1} crossing disagrees with peak")
            _require(type(count) is int and 0 <= count <= observed
                     and bool(count) is did_exceed,
                     f"{label}: {name} J{joint + 1} crossing count is inconsistent")
            _close_physics_duration(
                duration, count, f"{label}: {name} J{joint + 1} exceedance duration",
            )
        return interval_peaks, samples

    load_peaks, episode_exceedances = validate_load_interval(episode_load, "episode")
    common_load_peaks, common_exceedances = validate_load_interval(
        common_load, "common-window", common["window_samples"],
    )
    for joint, (whole_peak, window_peak, whole_count, window_count) in enumerate(zip(
            load_peaks, common_load_peaks, episode_exceedances, common_exceedances)):
        _require(window_peak <= whole_peak + 1e-12,
                 f"{label}: common-window J{joint + 1} load peak exceeds enclosing episode")
        _require(window_count <= whole_count,
                 f"{label}: common-window J{joint + 1} exceedance count exceeds enclosing episode")

    timing = row.get("contact_safety_timing")
    _require(isinstance(timing, dict) and timing.get("schema_version") == "contact_safety_timing_v1",
             f"{label}: per-attempt contact/safety timing record is missing")
    sample_count = timing.get("sample_count")
    episode_steps = timing.get("episode_steps")
    _require(type(sample_count) is int and sample_count > 0
             and type(episode_steps) is int and episode_steps == row["steps"],
             f"{label}: contact-safety coverage does not match episode steps")
    _close(timing.get("physics_dt_s"), PHYSICS_DT_S,
           f"{label}: safety-observer physics cadence", tolerance=1e-12)
    _require(episode_load["observed_samples"] == sample_count
             and sample_count <= episode_steps * SUBSTEPS_PER_POLICY_STEP,
             f"{label}: safety observer and production-load coverage disagree")
    coverage_complete = (row["complete"] is True
                         and sample_count == episode_steps * SUBSTEPS_PER_POLICY_STEP)
    accepted_sample = timing.get("accepted_contact_sample")
    _require((accepted_sample is not None) is row["hit"],
             f"{label}: accepted-contact timing disagrees with attempt row")
    if accepted_sample is not None:
        _require(type(accepted_sample) is int and 1 <= accepted_sample <= sample_count,
                 f"{label}: accepted-contact sample is outside observed coverage")
        available_contact_samples = sample_count - accepted_sample + 1
        _require(common["window_samples"] <= available_contact_samples,
                 f"{label}: contact-window samples exceed available samples after onset")
        _require(not common["window_complete"] or available_contact_samples >= 200,
                 f"{label}: completed contact window exceeds available samples after onset")
    else:
        _require(common["window_samples"] == 0 and not common["window_complete"],
                 f"{label}: contact window cannot contain samples without an accepted onset")
    _require(bool(timing.get("termination_reasons")),
             f"{label}: contact-safety termination reason is missing")
    coverage_complete = coverage_complete and (not row["hit"] or common["window_complete"])

    velocity = timing.get("joint_velocity")
    load_timing = timing.get("joint_load")
    _require(isinstance(velocity, dict) and isinstance(load_timing, dict),
             f"{label}: all-six contact safety channels are required")
    names = velocity.get("joint_names")
    _require(isinstance(names, list) and len(names) == 6 and len(set(names)) == 6
             and load_timing.get("joint_names") == names,
             f"{label}: joint ordering is missing or inconsistent")
    if joint_names is not None:
        _require(names == joint_names, f"{label}: joint ordering changed between attempts")
    _close(velocity.get("limit_rad_s"), velocity_limit,
           f"{label}: joint-velocity threshold changed", tolerance=1e-12)
    _require(load_timing.get("caps_nms") == caps,
             f"{label}: observer production-load limits changed")
    velocity_peaks = _validate_six_vector(velocity.get("peak_abs_rad_s"),
                                          f"{label}: joint-velocity peaks")
    observed_load_peaks = _validate_six_vector(load_timing.get("peak_nms"),
                                                f"{label}: observer load peaks")
    velocity_crossings = velocity.get("first_crossing_sample")
    load_crossings = load_timing.get("first_crossing_sample")
    velocity_exposures = velocity.get("exceedance_samples")
    load_exposures = load_timing.get("exceedance_samples")
    for name, peaks, limits, crossing_samples, exposures in (
            ("velocity", velocity_peaks, [velocity_limit] * 6,
             velocity_crossings, velocity_exposures),
            ("load", observed_load_peaks, caps, load_crossings, load_exposures)):
        _require(isinstance(crossing_samples, list) and len(crossing_samples) == 6
                 and isinstance(exposures, list) and len(exposures) == 6,
                 f"{label}: observer {name} crossing vectors must contain six joints")
        for joint, (peak, limit, crossing, exposure) in enumerate(
                zip(peaks, limits, crossing_samples, exposures)):
            _require(type(exposure) is int and 0 <= exposure <= sample_count,
                     f"{label}: observer {name} J{joint + 1} exposure count is invalid")
            _require((crossing is not None) is (peak > limit) and bool(exposure) is (peak > limit),
                     f"{label}: observer {name} J{joint + 1} crossing disagrees with peak")
            if crossing is not None:
                _require(type(crossing) is int and 1 <= crossing <= sample_count,
                         f"{label}: observer {name} J{joint + 1} crossing exceeds coverage")
    for joint, (observed, production) in enumerate(zip(observed_load_peaks, load_peaks)):
        _close(observed, production, f"{label}: same-attempt J{joint + 1} load observer agreement")

    velocity_statuses = [
        "fail" if peak > velocity_limit else "pass" if coverage_complete else "unknown"
        for peak in velocity_peaks
    ]
    load_statuses = [
        "fail" if peak > cap else "pass" if coverage_complete else "unknown"
        for peak, cap in zip(load_peaks, caps)
    ]

    depth = _number(row.get("nail_depth_peak_m"), f"{label}: sampled nail depth", minimum=0.0)
    _require(depth <= NAIL_DEPTH_CLAMP_MAX_M,
             f"{label}: sampled nail depth exceeds the 32 mm physical clamp")
    selected_speed = _number(row.get("goal_mps"), f"{label}: selected terminal speed")
    measured_speed = row.get("measured_mps")
    if measured_speed is not None:
        measured_speed = _number(measured_speed, f"{label}: achieved pre-impact speed", minimum=0.0)
        _require(row["hit"] and row["finalized"] and not row["miss"] and not row["incomplete"],
                 f"{label}: achieved speed requires a finalized accepted contact event")
    tracking_rms = _number(row.get("tracking_rms_mm"),
                           f"{label}: policy-latched full-episode spline error RMS", minimum=0.0)
    tracking_max = _number(row.get("tracking_max_mm"),
                           f"{label}: policy-latched full-episode spline error maximum", minimum=0.0)
    _require(row["productive"] is False or row["hit"],
             f"{label}: no-contact task miss cannot be marked productive")
    speed_event_status = (
        "miss" if row["miss"] else "incomplete" if row["incomplete"] else
        "measured" if measured_speed is not None else "not_finalized"
    )
    task_outcome = (
        "accepted_contact" if row["hit"] else
        "completed_no_accepted_contact_miss" if row["complete"] else
        "censored_no_contact_observed"
    )
    overall_joint_status = _combine_statuses(velocity_statuses + load_statuses)
    productive_safe = bool(row["hit"] and row["productive"] and overall_joint_status == "pass")
    evidence = {
        "world": world,
        "route_sign": route,
        "accepted_contact": row["hit"],
        "task_outcome": task_outcome,
        "completed_no_contact_task_miss": task_outcome == "completed_no_accepted_contact_miss",
        "censored_no_contact_attempt": task_outcome == "censored_no_contact_observed",
        "speed_event_status": speed_event_status,
        "speed_event_miss": row["miss"],
        "speed_event_incomplete": row["incomplete"],
        "common_window_complete": common["window_complete"],
        "common_window_censored": common["censored"],
        "episode_complete": row["complete"],
        "episode_status": "completed" if row["complete"] else "censored",
        "safety_coverage_complete": coverage_complete,
        "safety_observed_physics_samples": sample_count,
        "safety_expected_physics_samples": episode_steps * SUBSTEPS_PER_POLICY_STEP,
        "all_six_velocity_status": _combine_statuses(velocity_statuses),
        "joint_velocity_status": velocity_statuses,
        "joint_velocity_peak_abs_rad_s": velocity_peaks,
        "velocity_limit_rad_s": velocity_limit,
        "all_six_production_load_status": _combine_statuses(load_statuses),
        "joint_production_load_status": load_statuses,
        "production_load_peak_nms": load_peaks,
        "production_load_caps_nms": caps,
        "overall_all_six_joint_limits": overall_joint_status,
        "productive": row["productive"],
        "productive_within_all_six_limits": productive_safe,
        "selected_terminal_speed_mps": selected_speed,
        "achieved_preimpact_speed_mps": measured_speed,
        "peak_sampled_nail_depth_mm": depth * 1000,
        "observed_peak_sampled_nail_depth_mm": depth * 1000,
        "policy_latched_full_episode_spline_error_rms_mm": tracking_rms,
        "policy_latched_full_episode_spline_error_max_mm": tracking_max,
        "precontact_geometric_path_rms_mm": None if path_rms is None else path_rms * 1000,
        "precontact_geometric_path_max_mm": None if path_max is None else path_max * 1000,
        "precontact_path_bin_coverage": coverage,
        "precontact_observed_bin_rms_mm": None if observed_bin_rms is None else observed_bin_rms * 1000,
        "precontact_observed_bin_max_mm": None if observed_bin_max is None else observed_bin_max * 1000,
        "precontact_skipped_bins": skipped_bins,
        "episode_steps": row["steps"],
    }
    return evidence, names


def _combine_statuses(statuses: list[str]) -> str:
    if "fail" in statuses:
        return "fail"
    if "unknown" in statuses:
        return "unknown"
    return "pass"


def _distribution(values) -> dict:
    numbers = sorted(float(value) for value in values if value is not None)
    _require(all(math.isfinite(value) for value in numbers), "nonfinite value in report distribution")
    return {
        "count": len(numbers),
        "mean": statistics.fmean(numbers) if numbers else None,
        "minimum": numbers[0] if numbers else None,
        "median": statistics.median(numbers) if numbers else None,
        "maximum": numbers[-1] if numbers else None,
    }


def _count_status(attempts: list[dict], field: str) -> dict:
    counts = {status: sum(row[field] == status for row in attempts)
              for status in ("pass", "fail", "unknown")}
    _require(sum(counts.values()) == len(attempts),
             f"{field}: status counts do not cover the attempt denominator")
    return counts


def _depth_by_limit_status(attempts: list[dict]) -> dict:
    result = {}
    for status in ("pass", "fail", "unknown"):
        group = [row for row in attempts if row["overall_all_six_joint_limits"] == status]
        completed = [row for row in group if row["episode_complete"]]
        censored = [row for row in group if not row["episode_complete"]]
        productive_safe_hits = [row for row in group if row["productive_within_all_six_limits"]]
        result[status] = {
            "attempts": len(group),
            "accepted_contact_attempts": sum(row["accepted_contact"] for row in group),
            "completed_no_contact_task_misses": sum(row["completed_no_contact_task_miss"] for row in group),
            "censored_no_contact_attempts": sum(row["censored_no_contact_attempt"] for row in group),
            "complete_depth_attempts": len(completed),
            "censored_depth_attempts": len(censored),
            "complete_case_peak_sampled_nail_depth_mm": _distribution(
                row["peak_sampled_nail_depth_mm"] for row in completed
            ),
            "censored_observed_peak_depth_mm": _distribution(
                row["observed_peak_sampled_nail_depth_mm"] for row in censored
            ),
            "productive_safe_hits": len(productive_safe_hits),
            "productive_safe_hit_peak_sampled_nail_depth_mm": _distribution(
                row["peak_sampled_nail_depth_mm"] for row in productive_safe_hits
            ),
        }
    _require(sum(row["attempts"] for row in result.values()) == len(attempts),
             "nail-depth/all-six-status strata do not cover the attempt denominator")
    return result


def _route_counts(attempts: list[dict]) -> dict:
    result = {}
    for route in ROUTES:
        group = [row for row in attempts if row["route_sign"] == route]
        result[str(route)] = {
            "route_sign": route,
            "route_label": {-1: "left", 0: "center", 1: "right"}[route],
            "attempted": len(group),
            "accepted_contact_attempts": sum(row["accepted_contact"] for row in group),
            "no_contact_task_misses": sum(row["completed_no_contact_task_miss"] for row in group),
            "completed_no_contact_task_misses": sum(row["completed_no_contact_task_miss"] for row in group),
            "censored_no_contact_attempts": sum(row["censored_no_contact_attempt"] for row in group),
            "speed_event_misses": sum(row["speed_event_miss"] for row in group),
            "speed_event_incomplete": sum(row["speed_event_incomplete"] for row in group),
            "common_window_censored": sum(row["common_window_censored"] for row in group),
            "completed_episodes": sum(row["episode_complete"] for row in group),
            "censored_episodes": sum(not row["episode_complete"] for row in group),
            "attempts_all_six_velocity": _count_status(group, "all_six_velocity_status"),
            "attempts_all_six_production_load": _count_status(group, "all_six_production_load_status"),
            "attempts_all_six_joint_limits": _count_status(group, "overall_all_six_joint_limits"),
            "nail_depth_by_all_six_limit_status": _depth_by_limit_status(group),
            "complete_depth_attempts": sum(row["episode_complete"] for row in group),
            "censored_depth_attempts": sum(not row["episode_complete"] for row in group),
            "complete_case_peak_sampled_nail_depth_mm": _distribution(
                row["peak_sampled_nail_depth_mm"] for row in group if row["episode_complete"]
            ),
            "censored_observed_peak_depth_mm": _distribution(
                row["peak_sampled_nail_depth_mm"] for row in group if not row["episode_complete"]
            ),
            "achieved_preimpact_speed_mps": _distribution(
                row["achieved_preimpact_speed_mps"] for row in group
            ),
            "selected_terminal_speed_mps": _distribution(
                row["selected_terminal_speed_mps"] for row in group
            ),
            "policy_latched_full_episode_spline_error_rms_mm": _distribution(
                row["policy_latched_full_episode_spline_error_rms_mm"] for row in group
            ),
            "policy_latched_full_episode_spline_error_max_mm": _distribution(
                row["policy_latched_full_episode_spline_error_max_mm"] for row in group
            ),
            "precontact_geometric_path_rms_mm": _distribution(
                row["precontact_geometric_path_rms_mm"] for row in group
            ),
            "precontact_geometric_path_max_mm": _distribution(
                row["precontact_geometric_path_max_mm"] for row in group
            ),
            "precontact_path_bin_coverage": _distribution(
                row["precontact_path_bin_coverage"] for row in group
            ),
            "precontact_observed_bin_rms_mm": _distribution(
                row["precontact_observed_bin_rms_mm"] for row in group
            ),
            "precontact_observed_bin_max_mm": _distribution(
                row["precontact_observed_bin_max_mm"] for row in group
            ),
        }
    return result


def _validate_summary(summary: dict, completion: dict, rows: list[dict], spec: dict,
                      expected_worlds: int, label: str) -> tuple[float, list[float]]:
    _require(summary.get("task") == TASK and summary.get("mode") == "policy"
             and summary.get("seed") == EVALUATION_SEED
             and summary.get("actor_status") == "checkpoint"
             and summary.get("checkpoint_sha256") == spec["checkpoint_sha256"]
             and summary.get("learning_updates") == 0
             and summary.get("contact_safety_summary_enabled") is True,
             f"{label}: summary identity, policy mode, or no-learning marker mismatch")
    conditions = summary.get("conditions")
    _require(isinstance(conditions, list) and len(conditions) == 1,
             f"{label}: baseline must contain exactly one autonomous-policy condition")
    condition = conditions[0]
    _require(condition.get("goal_mps") is None and condition.get("condition_role") == "single_condition",
             f"{label}: baseline unexpectedly fixes an external speed target")
    velocity_limit, caps = _validate_contract(condition.get("contract", {}), label)
    measurement = condition.get("measurement", {})
    _require(measurement.get("protocol") == PROTOCOL
             and measurement.get("success_reset_override") is True
             and measurement.get("required_window_samples") == 200
             and measurement.get("path_bins") == 16
             and measurement.get("load_signal") == LOAD_SIGNAL,
             f"{label}: common-window measurement contract mismatch")
    _close(measurement.get("physics_dt_s"), PHYSICS_DT_S,
           f"{label}: measurement physics cadence", tolerance=1e-12)
    _close(measurement.get("termination_check_cadence_s"), POLICY_DT_S,
           f"{label}: policy cadence", tolerance=1e-12)
    _close(measurement.get("window_duration_s"), 0.05,
           f"{label}: measurement window duration", tolerance=1e-12)
    _close(measurement.get("impulse_dose"), 0.2,
           f"{label}: impulse dose", tolerance=1e-12)

    first = [row for row in rows if row.get("episode") == 0]
    _require(len(first) == expected_worlds
             and {row.get("world") for row in first} == set(range(expected_worlds)),
             f"{label}: expected {expected_worlds} unique first attempts")
    route_summary = condition.get("route_stratified", {})
    _require(route_summary.get("required_route_signs") == list(ROUTES)
             and route_summary.get("first_episode_count") == expected_worlds,
             f"{label}: route summary does not cover the required first attempts")
    _require(all(sum(row.get("route_sign") == sign for row in first) > 0 for sign in ROUTES),
             f"{label}: one or more spline routes have no first attempts")
    _require(summary.get("completed_episodes") is None
             or type(summary["completed_episodes"]) is int,
             f"{label}: invalid episode completion count")
    timing_summary = condition.get("contact_safety_timing")
    _require(isinstance(timing_summary, dict)
             and timing_summary.get("schema_version") == "contact_safety_timing_v1"
             and timing_summary.get("first_episode_count") == expected_worlds
             and timing_summary.get("timed_episode_count") == expected_worlds
             and timing_summary.get("missing_episode_count") == 0,
             f"{label}: first-attempt safety timing summary is incomplete")
    observer_hash = timing_summary.get("observer_source_sha256")
    _require(isinstance(observer_hash, str) and len(observer_hash) == 64
             and all(char in "0123456789abcdef" for char in observer_hash.lower()),
             f"{label}: safety observer source hash is missing")
    return velocity_limit, caps


def _validate_route_summary(summary: dict, attempts: list[dict], label: str) -> None:
    condition = summary["conditions"][0]
    routes = condition["route_stratified"].get("routes")
    _require(isinstance(routes, dict) and set(routes) == {str(route) for route in ROUTES},
             f"{label}: route summary is missing a required path")
    _require(condition["route_stratified"].get("route_counts") == {
        str(route): sum(row["route_sign"] == route for row in attempts) for route in ROUTES
    }, f"{label}: summary route denominators disagree with episode rows")
    for route in ROUTES:
        group = [row for row in attempts if row["route_sign"] == route]
        reported = routes[str(route)]
        _require(reported.get("attempts") == len(group)
                 and reported.get("hits") == sum(row["accepted_contact"] for row in group)
                 and reported.get("misses") == sum(row["speed_event_miss"] for row in group)
                 and reported.get("selector_selections") == len(group),
                 f"{label}: route {route} outcome totals disagree with raw attempts")
        _require(reported.get("complete_depth_attempts") == sum(row["episode_complete"] for row in group)
                 and reported.get("censored_depth_attempts") == sum(not row["episode_complete"] for row in group),
                 f"{label}: route {route} depth denominators disagree with raw attempts")
        depth = reported.get("peak_sampled_nail_depth_mm", {})
        expected_depth = _distribution(row["peak_sampled_nail_depth_mm"] for row in group
                                       if row["episode_complete"])
        _require(depth.get("count") == expected_depth["count"],
                 f"{label}: route {route} complete depth denominator disagrees")
        if expected_depth["mean"] is None:
            _require(depth.get("mean") is None, f"{label}: empty complete depth mean must be null")
        else:
            _close(depth.get("mean"), expected_depth["mean"],
                   f"{label}: route {route} complete depth mean")


def _summarize_checkpoint(spec: dict, attempts: list[dict], *, rows: list[dict],
                          summary: dict, expected_worlds: int) -> dict:
    _validate_route_summary(summary, attempts, f"seed-{spec['training_seed']}")
    route_groups = _route_counts(attempts)
    by_route = {str(route): route_groups[str(route)] for route in ROUTES}
    complete = [row for row in attempts if row["episode_complete"]]
    censored = [row for row in attempts if not row["episode_complete"]]
    report = {
        "training_seed": spec["training_seed"],
        "training_run_index": spec["training_run_index"],
        "checkpoint_sha256": spec["checkpoint_sha256"],
        "attempted": len(attempts),
        "accepted_contact_attempts": sum(row["accepted_contact"] for row in attempts),
        "no_contact_task_misses": sum(row["completed_no_contact_task_miss"] for row in attempts),
        "completed_no_contact_task_misses": sum(
            row["completed_no_contact_task_miss"] for row in attempts
        ),
        "censored_no_contact_attempts": sum(row["censored_no_contact_attempt"] for row in attempts),
        "speed_event_misses": sum(row["speed_event_miss"] for row in attempts),
        "speed_event_incomplete": sum(row["speed_event_incomplete"] for row in attempts),
        "common_window_censored": sum(row["common_window_censored"] for row in attempts),
        "completed_episodes": len(complete),
        "censored_episodes": len(censored),
        "attempts_all_six_velocity": _count_status(attempts, "all_six_velocity_status"),
        "attempts_all_six_production_load": _count_status(attempts, "all_six_production_load_status"),
        "attempts_all_six_joint_limits": _count_status(attempts, "overall_all_six_joint_limits"),
        "nail_depth_by_all_six_limit_status": _depth_by_limit_status(attempts),
        "complete_depth_attempts": len(complete),
        "censored_depth_attempts": len(censored),
        "complete_case_peak_sampled_nail_depth_mm": _distribution(
            row["peak_sampled_nail_depth_mm"] for row in complete
        ),
        "censored_observed_peak_depth_mm": _distribution(
            row["peak_sampled_nail_depth_mm"] for row in censored
        ),
        "achieved_preimpact_speed_mps": _distribution(
            row["achieved_preimpact_speed_mps"] for row in attempts
        ),
        "selected_terminal_speed_mps": _distribution(
            row["selected_terminal_speed_mps"] for row in attempts
        ),
        "policy_latched_full_episode_spline_error_rms_mm": _distribution(
            row["policy_latched_full_episode_spline_error_rms_mm"] for row in attempts
        ),
        "policy_latched_full_episode_spline_error_max_mm": _distribution(
            row["policy_latched_full_episode_spline_error_max_mm"] for row in attempts
        ),
        "precontact_geometric_path_rms_mm": _distribution(
            row["precontact_geometric_path_rms_mm"] for row in attempts
        ),
        "precontact_geometric_path_max_mm": _distribution(
            row["precontact_geometric_path_max_mm"] for row in attempts
        ),
        "precontact_path_bin_coverage": _distribution(
            row["precontact_path_bin_coverage"] for row in attempts
        ),
        "precontact_observed_bin_rms_mm": _distribution(
            row["precontact_observed_bin_rms_mm"] for row in attempts
        ),
        "precontact_observed_bin_max_mm": _distribution(
            row["precontact_observed_bin_max_mm"] for row in attempts
        ),
        "by_route": by_route,
        "denominator_semantics": "all first episodes; all status counts sum to attempted, and safety statuses are classified per attempt before aggregation",
        "nail_depth_semantics": (
            "peak clamped nail depth sampled once per policy transition (50 Hz in this task); "
            "complete-case mean is not retained/final depth or a physics-rate maximum; censored "
            "attempts retain observed peaks separately, misses may have positive depth, and the "
            "physical clamp is 32 mm including its float32-representable endpoint"
        ),
        "spline_error_semantics": (
            "policy-latched full-episode RMS/max are sampled reference-position errors at policy "
            "rate; precontact geometric path RMS/max and per-height-bin coverage are separate "
            "physics-sample diagnostics that exclude post-contact follow-through"
        ),
    }
    _require(report["attempted"] == expected_worlds,
             f"seed-{spec['training_seed']}: report denominator mismatch")
    timing_summary = summary["conditions"][0]["contact_safety_timing"]
    _require(timing_summary.get("completed_episode_count") == report["completed_episodes"],
             f"seed-{spec['training_seed']}: completed episode count disagrees with safety observer")
    return report


def analyze_campaign(campaign: Path, *, expected_worlds: int = EVALUATION_WORLDS) -> dict:
    """Validate each raw first-attempt row before producing checkpoint/route summaries."""
    campaign = Path(campaign)
    _require(type(expected_worlds) is int and expected_worlds >= 3,
             "expected_worlds must include at least one world on each route")
    per_attempt = []
    checkpoints = []
    source_artifacts = {}
    reference_joint_names = None
    for spec in CHECKPOINTS:
        label = f"seed-{spec['training_seed']}"
        result_dir = campaign / "evaluations" / label
        completion_path = result_dir / "completion.json"
        eval_dir = result_dir / PROTOCOL
        summary_path = eval_dir / "summary.json"
        episodes_path = eval_dir / "episodes.jsonl"
        completion = _read_json(completion_path)
        summary = _read_json(summary_path)
        _validate_manifest(completion, spec, result_dir, summary_path,
                           episodes_path, expected_worlds, label)
        all_rows = _read_rows(episodes_path)
        keys = []
        for row in all_rows:
            world, episode = row.get("world"), row.get("episode")
            _require(type(world) is int and 0 <= world < expected_worlds
                     and type(episode) is int and episode >= 0,
                     f"{label}: invalid world/episode identity in raw rows")
            _require(row.get("episode_id") == f"{world}:{episode}",
                     f"{label}: episode id disagrees with raw world/episode identity")
            keys.append((world, episode))
        _require(len(keys) == len(set(keys)), f"{label}: duplicate raw world/episode row")
        first = [row for row in all_rows if row["episode"] == 0]
        velocity_limit, caps = _validate_summary(
            summary, completion, first, spec, expected_worlds, label,
        )
        _require(summary_path.is_file() and episodes_path.is_file(),
                 f"{label}: evaluation artifacts are missing")
        validated = []
        for row in first:
            evidence, names = _validate_attempt(
                row, expected_worlds=expected_worlds, velocity_limit=velocity_limit,
                caps=caps, joint_names=reference_joint_names, label=f"{label} world {row.get('world')}",
            )
            if reference_joint_names is None:
                reference_joint_names = names
            validated.append({
                "training_seed": spec["training_seed"],
                "training_run_index": spec["training_run_index"],
                "checkpoint_sha256": spec["checkpoint_sha256"],
                **evidence,
            })
        _require(len({row["world"] for row in validated}) == expected_worlds,
                 f"{label}: duplicate or missing first attempts")
        _require({row["route_sign"] for row in validated} == set(ROUTES),
                 f"{label}: not all three spline routes are represented")
        checkpoint_report = _summarize_checkpoint(
            spec, validated, rows=all_rows, summary=summary, expected_worlds=expected_worlds,
        )
        checkpoints.append(checkpoint_report)
        per_attempt.extend(validated)
        source_artifacts[label] = {
            "completion_sha256": _sha256(completion_path),
            "summary_sha256": _sha256(summary_path),
            "episodes_sha256": _sha256(episodes_path),
            "observer_source_sha256": summary["conditions"][0]["contact_safety_timing"][
                "observer_source_sha256"
            ],
        }

    return {
        "schema": SCHEMA,
        "task": TASK,
        "evaluation_seed": EVALUATION_SEED,
        "measurement_protocol": PROTOCOL,
        "attempts_per_checkpoint": expected_worlds,
        "checkpoints": checkpoints,
        "per_attempt": per_attempt,
        "source_artifacts": source_artifacts,
        "joint_names": reference_joint_names,
        "limits": {"joint_velocity_rad_s": VELOCITY_LIMIT_RAD_S,
                   "production_load_nms": list(CAPS_NMS)},
        "safety_status_semantics": (
            "A sampled observed crossing is fail even if the episode is censored. A channel is "
            "pass only when the episode completed and every expected physics sample was observed; "
            "for an accepted strike, pass also requires the full 200-sample (50 ms) common window "
            "after accepted onset; without a crossing, incomplete episode or contact-window "
            "coverage is unknown. All-six outcomes are combined within each attempt row before "
            "counts are aggregated."
        ),
        "task_outcome_semantics": (
            "A completed attempt without accepted contact is a task miss; an incomplete attempt "
            "without observed accepted contact is censored, not a completed miss. Positive sampled "
            "nail depth may occur without accepted contact. Contact, speed-event completion, nail "
            "depth, and same-attempt combined all-six safety status are reported separately."
        ),
        "scope": "descriptive simulator evaluation only; this is not hardware safety certification or a learned optimum",
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path,
                        help="new baseline campaign containing evaluations/seed-10, seed-11, and seed-12")
    parser.add_argument("--expected-worlds", type=int, default=EVALUATION_WORLDS,
                        help="expected first attempts per checkpoint; default is 384")
    args = parser.parse_args(argv)
    try:
        report = analyze_campaign(args.campaign, expected_worlds=args.expected_worlds)
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        print(f"invalid baseline evidence: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
