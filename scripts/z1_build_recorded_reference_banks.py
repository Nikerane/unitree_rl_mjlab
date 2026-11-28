"""Package approved Z1 trajectory splits from the immutable geometry and reset audits."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from src.tasks.hammer.mdp.human_reference import reference_spec
from src.tasks.hammer.mdp.timed_reference_bank import (
    ARCHIVED_RESET_SOURCE,
    BROAD_AUDIT_SHA256,
    CLIP_IDS,
    DATA_DIR,
    GEOMETRY_ARCHIVE_SHA256,
    NATIVE_REFERENCE_SHA256,
    NATIVE_RESET_SOURCE,
    NATIVE_START_IDS,
    POLICY_DT,
    SCHEMA,
    SOURCE_ANALYSIS_SHA256,
    SOURCE_DT,
    SOURCE_RECORDING_SHA256,
    SPLITS,
    float32_joints,
    payload_digest,
)


ROOT = Path(__file__).resolve().parents[1]
AUDITS = Path(".superpowers/sdd")
GEOMETRY_PATH = AUDITS / "2026-11-17-z1-recovery-dose-noise/trajectory-qualification/original-scale-all25-references.json"
BROAD_AUDIT_PATH = AUDITS / "2026-11-21-z1-broader-command-audit/results.json"


def _read_verified(path, expected_digest, label):
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != expected_digest:
        raise ValueError(f"{label} digest differs from the approved input")
    return json.loads(raw)


def _json_bytes(value):
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _clip_record(clip_id, original, measured):
    episode = int(clip_id[1:]) - 1
    points = original["points_m"]
    joined_fields = ("demonstration", "source_episode_zero_based", "source_frames", "apex_index")
    if (original["demonstration"] != episode + 1 or original["source_episode_zero_based"] != episode or
        any(original[key] != measured[key] for key in joined_fields) or
        original["scale"] != 1.0 or measured["original_scale"] != 1.0 or
        points[0] != measured["original_start_xyz_m"] or points[-1] != measured["original_endpoint_xyz_m"]):
        raise ValueError(f"Geometry and broader audit do not identify the same source excerpt for {clip_id}")

    if clip_id in NATIVE_START_IDS:
        native = reference_spec(clip_id)
        if (native["data_sha256"] != NATIVE_REFERENCE_SHA256 or
            any(original[key] != native[key] for key in ("points_m", "source_frames", "apex_index"))):
            raise ValueError(f"Native start and archived source geometry differ for {clip_id}")
        joints = float32_joints(native["start_q_rad"])
        reset_source, reset_digest = NATIVE_RESET_SOURCE, NATIVE_REFERENCE_SHA256
    else:
        pose = measured["archived_mechanical_path"]["archived_first_pose"]
        joints = pose["reset_q_float32_rad"]
        if (tuple(joints) != float32_joints(joints) or pose["qvel_rad_s"] != [0.0] * 6 or
            pose["enabled_contacts"] or not pose["reset_q_within_mechanical_limits"]):
            raise ValueError(f"Archived float32 start did not pass static pose checks for {clip_id}")
        reset_source, reset_digest = ARCHIVED_RESET_SOURCE, BROAD_AUDIT_SHA256

    geometry = {
        "id": clip_id,
        "source_episode_zero_based": episode,
        "source_frames": original["source_frames"],
        "points_m": points,
        "apex_index": original["apex_index"],
    }
    return dict(
        geometry,
        reset_q_rad=joints,
        provenance={
            "geometry_archive_sha256": GEOMETRY_ARCHIVE_SHA256,
            "source_recording_sha256": SOURCE_RECORDING_SHA256,
            "source_analysis_sha256": SOURCE_ANALYSIS_SHA256,
            "geometry_sha256": payload_digest(geometry),
            "broader_audit_sha256": BROAD_AUDIT_SHA256,
            "reset_source": reset_source,
            "reset_source_sha256": reset_digest,
            "reset_q_sha256": payload_digest(joints),
        },
    )


def build_reference_banks(geometry_path, audit_path, output_dir):
    """Regenerate the four role payloads and their protocol manifest deterministically."""
    archive = _read_verified(geometry_path, GEOMETRY_ARCHIVE_SHA256, "geometry archive")
    audit = _read_verified(audit_path, BROAD_AUDIT_SHA256, "broader audit")
    source_hashes = {
        "first-strikes-all25.npz": SOURCE_RECORDING_SHA256,
        "analysis.json": SOURCE_ANALYSIS_SHA256,
    }
    if (archive["schema"] != "z1_original_scale_reference_bank_v1" or archive["source_hashes"] != source_hashes or
        audit["schema"] != "z1_broader_command_audit_v1" or audit["simulated_steps"] != 0 or
        audit["source_sha256"][GEOMETRY_PATH.as_posix()] != GEOMETRY_ARCHIVE_SHA256 or
        (audit["source_dt_s"], audit["policy_dt_s"], audit["active_runtime_physics_dt_s"]) !=
        (SOURCE_DT, POLICY_DT, 0.002)):
        raise ValueError("The immutable audits do not identify the approved trajectory geometry and clock")
    records = {
        clip_id: _clip_record(clip_id, original, measured)
        for clip_id, original, measured in zip(CLIP_IDS, archive["references"], audit["results"], strict=True)
    }

    files = {}
    bank_index = {}
    for cohort, roles in SPLITS.items():
        for role, ids in roles.items():
            name = f"{cohort}_{role}"
            filename = f"{name}.json"
            files[filename] = _json_bytes({
                "schema": SCHEMA,
                "cohort": cohort,
                "role": role,
                "source_dt_s": SOURCE_DT,
                "policy_dt_s": POLICY_DT,
                "scale": 1.0,
                "clips": [records[clip_id] for clip_id in ids],
            })
            bank_index[name] = {
                "cohort": cohort, "role": role, "file": filename, "ids": ids,
                "sha256": sha256(files[filename]).hexdigest(),
            }

    masked_u04 = audit["results"][3]["archived_mechanical_path"]["archived_first_pose"]["masked_block_distance"]
    if masked_u04["status"] != "penetration" or masked_u04["separation_estimate_m"] >= 0.0:
        raise ValueError("Missing U04 masked-board start-pose disclosure")
    files["manifest.json"] = _json_bytes({
        "schema": "z1_recorded_tracking_manifest_v1",
        "banks": bank_index,
        "inputs": {
            "geometry_archive_sha256": GEOMETRY_ARCHIVE_SHA256,
            "broader_audit_sha256": BROAD_AUDIT_SHA256,
            "native_reference_sha256": NATIVE_REFERENCE_SHA256,
            **source_hashes,
        },
        "source_time": {
            "sample_period_s": SOURCE_DT,
            "episode_clock": "source_frame_times_sample_period",
            "excerpt_clock": "source_frame_minus_first_excerpt_frame_times_sample_period",
            "apex_index_origin": "zero_based_in_excerpt",
        },
        "geometry": {
            "units": "m",
            "scale": 1.0,
            "point": "registered_recorded_hammer_head_center",
            "translation": "subtract_own_endpoint_and_add_world_reset_reference_nail_top",
            "timed_interpolation": "linear_between_consecutive_samples_clamped_at_clip_endpoints",
        },
        "start_pose_disclosures": {
            "U04": {
                "masked_board_overlap_m": -masked_u04["separation_estimate_m"],
                "geometry": masked_u04["closest_robot_geom"],
                "enabled_initial_contact": False,
            },
            "reset_joint_velocity_rad_s": [0.0] * 6,
            "static_ik_certifies_dynamic_tracking": False,
            "static_ik_certifies_speed_compliance": False,
            "static_ik_certifies_valid_face_contact": False,
        },
        "approved_protocol": {
            "seeds": [2026110201, 2026110202, 2026110203],
            "cohorts": {
                "pilot": {"ppo_updates": 500, "final_checkpoint": 499},
                "main": {"ppo_updates": 2000, "final_checkpoint": 1999},
            },
            "worlds": 1024,
            "rollout_controls_per_update": 24,
            "training_selection": "uniform_at_each_reset_with_dedicated_seeded_generator",
            "evaluation_selection": "explicit_fixed_assignment_from_test_bank",
            "position_action_mapping": "z1_mechanical_midpoint_v1",
            "gain_mode": "B_variable",
            "physics_dt_s": 0.002,
            "pd_hz": 500,
            "policy_dt_s": POLICY_DT,
            "decimation": 10,
            "observation_width": 56,
            "preview_offsets_s": [0.02, 0.04, 0.08, 0.16],
            "recorded_phase": "linear_from_minus_one_to_one_clamped",
            "termination": "first_contact_plus_200ms",
            "fallback_s": 5.0,
            "finite_horizon": True,
            "effective_cat_delta": 0.0,
            "reward": {
                "tracking_weight": 0.5,
                "tracking_coefficient_m_inverse_squared": 100.0,
                "time_factor_s": POLICY_DT,
                "last_scored_control": "inclusive_ceil_excerpt_duration_over_policy_dt",
                "after_cutoff": 0.0,
                "impulse_payment": False,
            },
        },
    })
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, raw in files.items():
        (output_dir / filename).write_bytes(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, default=ROOT / GEOMETRY_PATH)
    parser.add_argument("--audit", type=Path, default=ROOT / BROAD_AUDIT_PATH)
    parser.add_argument("--output", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    build_reference_banks(args.geometry, args.audit, args.output)


if __name__ == "__main__":
    main()
