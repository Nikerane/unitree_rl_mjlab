"""Compare original vs row-zero reset-target hold on one saved baseline action tape."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
from functools import partial

import torch

from scripts.cat_rollout_audit_schema import (
    EXPECTED_CAPS,
    EXPECTED_VELOCITY_LIMIT,
    NUM_STEPS,
    tensor_sha256,
    run_spec,
    contract_hash_without_velocity_dose,
    validate_rollout_manifest,
    validate_episode_reset_alignment,
)


TASK = "Unitree-Z1-Hammer-Quintic-ThreeStarts-ImpactSpeed"
BOUNDS = (1.5, 2.2)
SPEED_COST = .8493676
REPLAY_COUNT = 2
ACTION_DIM = 13
WORLD_COUNT = 96


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

RECORDED_FIELDS = (
    "path_error_m",
    "geometric_path_error_m",
    "joint_target_error_rad",
    "route_sign",
    "started",
    "first_contact_time_s",
    "delivered_impulse_ns",
    "joint_impulse_nms",
    "impulse_exceeded",
    "cat_delta",
    "desired_speed_mps",
    "cat_velocity_margin_per_joint",
    "cat_velocity_normalizer_per_joint",
    "cat_impulse_margin_per_joint",
    "cat_impulse_cmax_per_joint",
    "cat_impulse_seeded_per_joint",
    "cat_impulse_batch_max_margin_per_joint",
    "cat_impulse_batch_max_world_index_per_joint",
    "cat_impulse_batch_max_violated_per_joint",
    "delta_velocity_per_joint",
    "delta_impulse_per_joint",
    "cat_winner_constraint",
    "cat_winner_joint",
)


def load_fixed_action_tape(
    completion_path: Path,
    rollout_path: Path,
    *,
    expected_seed: int,
    expected_run_index: int,
    expected_checkpoint_sha256: str,
) -> dict:
    """Load only a complete, integrity-matched 96-world `.5` action tape."""
    completion_path, rollout_path = Path(completion_path), Path(rollout_path)
    manifest = json.loads(completion_path.read_text())
    if not isinstance(manifest, dict):
        raise ValueError("source completion manifest must be a JSON object")
    if (manifest.get("schema_version") != "cat_rollout_audit_v1"
            or manifest.get("status") != "completed"
            or manifest.get("run_class") != "bounded_qualification"):
        raise ValueError("source action tape must come from a completed bounded baseline rollout")
    if manifest.get("max_p") != .5:
        raise ValueError("fixed-action replay accepts only the baseline .5 dose")
    if (manifest.get("seed") != expected_seed
            or manifest.get("run_index") != expected_run_index
            or manifest.get("checkpoint_sha256") != expected_checkpoint_sha256):
        raise ValueError("source completion seed, run, or checkpoint differs from the requested baseline")
    if (manifest.get("worlds") != WORLD_COUNT
            or manifest.get("num_steps_per_env") != NUM_STEPS
            or manifest.get("action_dim") != ACTION_DIM):
        raise ValueError("source action tape has an unsupported world, horizon, or action shape")

    payload = torch.load(rollout_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("actions"), torch.Tensor):
        raise ValueError("source rollout must contain a saved actions tensor")
    actions = payload["actions"]
    expected_shape = (NUM_STEPS, WORLD_COUNT, ACTION_DIM)
    if tuple(actions.shape) != expected_shape:
        raise ValueError(f"source action tensor must have shape {expected_shape}")
    if not torch.is_floating_point(actions) or not bool(torch.isfinite(actions).all()):
        raise ValueError("source action tensor must contain finite floating-point actions")
    actual_digest = tensor_sha256(actions)
    if manifest.get("action_rollout_sha256") != actual_digest:
        raise ValueError("source action_rollout_sha256 does not match the saved actions")

    if not all(isinstance(key, str) and isinstance(value, torch.Tensor)
               for key, value in payload.items()):
        raise ValueError("source rollout payload must contain only named tensors")
    payload_digest = tensor_sha256(*(payload[key] for key in sorted(payload)))
    if manifest.get("rollout_tensors_sha256") != payload_digest:
        raise ValueError("source rollout_tensors_sha256 does not match the full tensor payload")
    boundary = {}
    for name in ("native_dones", "episode_index", "episode_control_step",
                 "first_episode_mask", "timeouts"):
        value = payload.get(name)
        if value is None:
            raise ValueError(f"source rollout missing episode boundary tensor: {name}")
        if value.shape == (NUM_STEPS, WORLD_COUNT, 1):
            value = value[..., 0]
        if value.shape != (NUM_STEPS, WORLD_COUNT):
            raise ValueError(f"source {name} must align by control row and world")
        boundary[name] = value
    validate_episode_reset_alignment(
        boundary["episode_index"], boundary["native_dones"], boundary["timeouts"],
    )
    expected_step = torch.zeros(WORLD_COUNT, dtype=torch.long)
    for row in range(NUM_STEPS):
        if not torch.equal(boundary["episode_control_step"][row], expected_step):
            raise ValueError("source episode_control_step does not match native done boundaries")
        expected_step = torch.where(boundary["native_dones"][row].bool(), 0, expected_step + 1)
    source_valid = boundary["episode_index"] == 0
    if not torch.equal(boundary["first_episode_mask"], source_valid):
        raise ValueError("source first_episode_mask differs from episode_index")
    done = boundary["native_dones"].bool()
    first_done = torch.where(done.any(0), done.long().argmax(0), -1)

    reset_hashes = manifest.get("reset_hashes")
    route_signs = manifest.get("initial_route_signs")
    if (not isinstance(reset_hashes, list) or len(reset_hashes) != WORLD_COUNT
            or not all(isinstance(value, str) and len(value) == 64 for value in reset_hashes)):
        raise ValueError("source manifest must contain one SHA-256 reset hash per world")
    if (not isinstance(route_signs, list) or len(route_signs) != WORLD_COUNT
            or any(value not in (-1, 0, 1) for value in route_signs)):
        raise ValueError("source manifest must contain one valid route sign per world")
    return {
        "manifest": manifest,
        "actions": actions,
        "source_boundaries": boundary,
        "source_valid": source_valid,
        "source_first_done_row": first_done,
        "rollout_tensors_sha256": payload_digest,
        "action_sha256": actual_digest,
        "source_max_p": .5,
        "completion_sha256": file_sha256(completion_path),
        "rollout_file_sha256": file_sha256(rollout_path),
    }


def replay_row_support(source_valid: torch.Tensor, native_dones: torch.Tensor) -> torch.Tensor:
    """Keep terminal rows; stop evidence only on subsequent rows."""
    if source_valid.shape != native_dones.shape or source_valid.ndim != 2:
        raise ValueError("source support and replay dones must align by row/world")
    preceding_done = torch.zeros_like(native_dones, dtype=torch.bool)
    preceding_done[1:] = native_dones[:-1].bool().cumsum(0) > 0
    return source_valid.bool() & ~preceding_done


def _read_physical_snapshot(env):
    from scripts.impact_speed_observer import physical_snapshot

    return physical_snapshot(env, include_cat_dose_audit=True)


def _checkpoint_path(training_campaign: Path, spec: dict) -> Path:
    return (Path(training_campaign) / "runs" / f"run-{spec['run_index']}"
            / "train" / "model_49.pt")


def _validate_live_contract(env, wrapped, spec: dict, source_contract_sha256: str) -> dict:
    from src.tasks.hammer.rl.impact_speed_contract import build_impact_speed_metadata
    from scripts.vega_cat_rollout_audit import apply_velocity_dose_override

    dose_override = apply_velocity_dose_override(env, .5, checkpoint_max_p=.5)
    contract = build_impact_speed_metadata(env, wrapped.clip_actions)
    cat = contract["safety"]["cat_soft"]
    if (cat["imp_limit"] != EXPECTED_CAPS or cat["limit"] != EXPECTED_VELOCITY_LIMIT
            or cat["max_p"] != .5 or cat["use_vel"] is not True
            or cat["use_impulse"] is not True):
        raise ValueError("live CaT/physical safety contract differs from the reviewed baseline")
    if contract["action_type"] != "joint_position_variable_impedance_sampled_pd":
        raise ValueError("learned joint-impedance action contract changed")
    if contract["speed_mode"] != "policy" or contract["speed_bounds_mps"] != list(BOUNDS):
        raise ValueError("autonomous terminal-speed selection contract changed")
    contract_sha256 = contract_hash_without_velocity_dose(contract)
    if contract_sha256 != source_contract_sha256:
        raise ValueError("live impact/safety contract differs from the source action rollout")
    if spec["max_p"] != .5:
        raise ValueError("fixed-action replay must not target an alternate CaT dose")
    return {
        "contract": contract,
        "contract_sha256": contract_sha256,
        "dose_override": dose_override,
    }


def _run_one_replay(
    replay_index: int,
    spec: dict,
    tape: dict,
    training_campaign: Path,
    output: Path,
    *,
    device: str,
) -> dict:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
    from mjlab.utils.torch import configure_torch_backends
    import src.tasks  # noqa: F401
    from scripts.contact_trace import ContactTrace
    from scripts.impact_speed_observer import FirstActionSnapshot, PreResetSnapshot
    from scripts.vega_cat_rollout_audit import (
        _buffer_hash,
        _parameter_hash,
        _reset_hashes,
        runtime_identity,
    )
    from src.tasks.hammer.mdp.strike_evaluation import MeasurementProtocol, configure_strike_evaluation
    from src.tasks.hammer.rl.impact_speed_wrapper import (
        configure_impact_speed_controller,
        configure_impact_speed_experiment,
        install_impact_speed_controller,
        wrap_impact_speed_env,
    )

    if replay_index not in range(REPLAY_COUNT):
        raise ValueError("replay_index must be zero or one")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = _checkpoint_path(training_campaign, spec)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"frozen policy checkpoint is missing: {checkpoint}")
    checkpoint_hash = file_sha256(checkpoint)
    if checkpoint_hash != spec["expected_checkpoint_sha256"]:
        raise ValueError("frozen policy checkpoint differs from the reviewed three-route run")

    configure_torch_backends()
    torch.manual_seed(spec["seed"])
    torch.cuda.manual_seed_all(spec["seed"])
    env_cfg = load_env_cfg(TASK, play=False)
    agent_cfg = load_rl_cfg(TASK)
    configure_impact_speed_experiment(env_cfg, bounds=BOUNDS, cost=SPEED_COST, mode="policy")
    configure_impact_speed_controller(env_cfg, sampled_pd500=True, gain_mode="variable")
    configure_strike_evaluation(env_cfg)
    env_cfg.scene.num_envs = WORLD_COUNT
    env_cfg.seed = spec["seed"]
    env_cfg.metrics["cat_soft"].params["max_p"] = .5
    agent_cfg.seed = spec["seed"]
    if (agent_cfg.algorithm.class_name != "src.tasks.hammer.rl.cat_ppo:CatPPO"
            or agent_cfg.num_steps_per_env != NUM_STEPS):
        raise ValueError("reviewed CatPPO runner contract or rollout horizon changed")

    env = ManagerBasedRlEnv(env_cfg, device=device)
    try:
        install_impact_speed_controller(env, sampled_pd500=True, gain_mode="variable")
        wrapped = wrap_impact_speed_env(env, clip_actions=agent_cfg.clip_actions)
        runner_cls = load_runner_cls(TASK)
        if runner_cls is None:
            raise ValueError("reviewed task has no registered runner")
        runner = runner_cls(wrapped, asdict(agent_cfg), device=device)
        runner.load(str(checkpoint), strict=True, map_location=device)
        algorithm = runner.alg
        if algorithm.__class__.__name__ != "CatPPO":
            raise ValueError("strict-loaded runner is not CatPPO")
        live = _validate_live_contract(
            env, wrapped, spec, tape["manifest"]["baseline_contract_sha256"],
        )
        runtime = runtime_identity(device)
        obs, _ = wrapped.reset()
        obs = obs.to(device)
        reset_hashes = _reset_hashes(env, obs)
        route_signs = env._strike_reference.route_signs().detach().cpu().tolist()
        source_manifest = tape["manifest"]
        if reset_hashes != source_manifest["reset_hashes"]:
            raise ValueError("fixed-action replay reset hashes differ from the saved source rollout")
        if route_signs != source_manifest["initial_route_signs"]:
            raise ValueError("fixed-action replay route assignment differs from the source rollout")

        parameter_hash_before = _parameter_hash(algorithm)
        buffer_hash_before = _buffer_hash(algorithm)
        torch.manual_seed(10_000 + spec["seed"])
        torch.cuda.manual_seed_all(10_000 + spec["seed"])
        current_episode = torch.zeros(WORLD_COUNT, dtype=torch.long, device=device)
        current_episode_step = torch.zeros_like(current_episode)
        trace = ContactTrace(env, max_policy_steps=NUM_STEPS)
        capture = PreResetSnapshot(env, reader=_read_physical_snapshot)
        evidence_rows = []
        first_action = FirstActionSnapshot(env)
        replay_done_history = torch.zeros(NUM_STEPS, WORLD_COUNT, dtype=torch.bool)
        with (torch.inference_mode(), first_action, trace, capture,
              MeasurementProtocol(env, "native")):
            for step in range(NUM_STEPS):
                valid = replay_row_support(tape["source_valid"], replay_done_history)[step]
                trace.active &= valid.to(device)
                # Inactive worlds continue with zero filler, never episode-1 tape actions.
                action = torch.where(valid[:, None], tape["actions"][step], 0.).to(device)
                if step == 0:
                    first_action.set_action(action)
                next_obs, _reward, done, _extras = wrapped.step(action)
                next_obs, done = next_obs.to(device), done.to(device)
                done_vector = done.reshape(-1).bool()
                replay_done_history[step] = done_vector.detach().cpu()
                trace.finish_step(done_vector, capture.latest_evaluation)
                physical = capture.latest
                if physical is None:
                    raise ValueError("fixed-action replay missed its pre-reset physical snapshot")
                row = {name: physical[name].detach().cpu().clone() for name in RECORDED_FIELDS}
                row.update({
                    "actions": action.detach().cpu().clone(),
                    "valid": valid.clone(),
                    "source_valid": tape["source_valid"][step].clone(),
                    "source_cutoff_after_row": (tape["source_first_done_row"] == step),
                    "source_native_dones": tape["source_boundaries"]["native_dones"][step].bool().clone(),
                    "source_timeouts": tape["source_boundaries"]["timeouts"][step].bool().clone(),
                    "source_episode_index": tape["source_boundaries"]["episode_index"][step].clone(),
                    "source_episode_control_step": tape["source_boundaries"]["episode_control_step"][step].clone(),
                    "replay_native_terminal_on_support": done_vector.detach().cpu() & valid,
                    "native_dones": done_vector.detach().cpu().clone(),
                    "episode_index": current_episode.detach().cpu().clone(),
                    "episode_control_step": current_episode_step.detach().cpu().clone(),
                })
                evidence_rows.append(row)
                current_episode_step += 1
                current_episode += done_vector.long()
                current_episode_step = torch.where(done_vector, 0, current_episode_step)
                obs = next_obs

        first_action.save(output / "startup")
        startup_tensors = first_action.tensors()
        if not torch.equal(startup_tensors["first_action_raw"], tape["actions"][0]):
            raise RuntimeError("first-action snapshot differs from the unmodified source tape row")
        parameter_hash_after = _parameter_hash(algorithm)
        buffer_hash_after = _buffer_hash(algorithm)
        if parameter_hash_before != parameter_hash_after:
            raise RuntimeError("policy parameters changed during fixed-action replay")
        if buffer_hash_before != buffer_hash_after:
            raise RuntimeError("policy buffers changed during fixed-action replay")
        if len(evidence_rows) != NUM_STEPS:
            raise RuntimeError("fixed-action replay did not complete all source action steps")
        tensors = {
            key: torch.stack([row[key] for row in evidence_rows])
            for key in evidence_rows[0]
        }
        evidence_path = output / "replay-evidence.pt"
        torch.save(tensors, evidence_path)
        trace.save(output / "contact-trace")
        trace_metadata_path = output / "contact-trace" / "contact-trace.json"
        trace_metadata = json.loads(trace_metadata_path.read_text())
        trace_metadata["invalid_world_semantics"] = (
            "zero placeholder after source episode-0 cutoff or first replay native done; "
            "terminal control row remains included; consult valid mask"
        )
        trace_metadata_path.write_text(json.dumps(trace_metadata, indent=2) + "\n")
        trace_tensors = trace.tensors()
        trace_hash = tensor_sha256(*(trace_tensors[key] for key in sorted(trace_tensors)))
        evidence_hash = tensor_sha256(*(tensors[key] for key in sorted(tensors)))
        manifest = {
            "schema_version": "cat_fixed_action_replay_v3",
            "status": "completed",
            "replay_index": replay_index,
            "replay_mode": "baseline_fixed_action",
            "intervention": "none",
            "source_first_done_row": tape["source_first_done_row"].tolist(),
            "source_rollout_tensors_sha256": tape["rollout_tensors_sha256"],
            "startup_snapshot_sha256": tensor_sha256(*(startup_tensors[k] for k in sorted(startup_tensors))),
            "startup_snapshot_metadata": "startup/first-action-snapshot.json",
            "valid_world_rows": int(tensors["valid"].sum()),
            "censoring_semantics": "valid includes source terminal row and replay terminal row, excludes every later row; source_cutoff_after_row is administrative and is never a replay done; native_dones contains actual runtime dones even outside valid support",
            "trace_support_semantics": "valid excludes source-cutoff worlds before their next physics step, in addition to native first-episode termination",
            "interpretation": "same-mode fixed-action repeatability diagnostic; no CaT-credit or dose-effect claim",
            **spec,
            "worlds": WORLD_COUNT,
            "steps": NUM_STEPS,
            "source_action_sha256": tape["action_sha256"],
            "source_completion_sha256": tape["completion_sha256"],
            "source_rollout_file_sha256": tape["rollout_file_sha256"],
            "source_action_run_manifest_sha256": source_manifest.get("source_manifest_sha256"),
            "replay_source_manifest_sha256": file_sha256(
                Path(os.environ["Z1_AUDIT_SOURCE_MANIFEST"])
            ),
            "replay_code_sha256": file_sha256(Path(__file__)),
            "observer_code_sha256": file_sha256(
                Path(__file__).with_name("impact_speed_observer.py")
            ),
            "checkpoint_sha256": checkpoint_hash,
            "runtime_identity": runtime,
            "initial_reset_hashes_match_source": True,
            "initial_route_signs_match_source": True,
            "initial_reset_hashes_sha256": hashlib.sha256(
                "".join(reset_hashes).encode()
            ).hexdigest(),
            "actor_critic_parameters_unchanged": True,
            "actor_critic_buffers_unchanged": True,
            "optimizer_update_called": False,
            "policy_inference_called": False,
            "action_semantics": "unshifted source actions on valid episode-0 support; raw gain/speed components unchanged; B replaces only six delivered position targets throughout row 0; censored worlds receive zero filler and are excluded",
            "dose_override": live["dose_override"],
            "baseline_contract_sha256": live["contract_sha256"],
            "replay_evidence_sha256": evidence_hash,
            "contact_trace_sha256": trace_hash,
            "contact_trace_metadata": "contact-trace/contact-trace.json",
        }
        (output / "completion.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n"
        )
        return manifest
    finally:
        env.close()



def _startup_check(snapshot: dict) -> dict:
    """Reconstruct requested (unclipped) PD torque from independent captures."""
    reset_q = snapshot["reset_joint_position_rad"]
    q = snapshot["first_preintegration_joint_position_rad"]
    velocity = snapshot["first_preintegration_joint_velocity_rad_s"]
    target = snapshot["first_delivered_joint_target_rad"]
    kp, kd = snapshot["first_applied_kp"], snapshot["first_applied_kd"]
    requested = snapshot["first_requested_torque_nm"]
    action = snapshot["first_action_raw"]
    values = (reset_q, q, velocity, target, kp, kd, requested, action)
    if (reset_q.ndim != 2 or reset_q.shape[1] != 6
            or any(v.shape != reset_q.shape for v in values[:-1])
            or action.ndim != 2 or action.shape[0] != reset_q.shape[0]
            or not torch.isfinite(action).all()
            or any(not torch.isfinite(v).all() for v in values[:-1])):
        raise ValueError("startup PD reconstruction requires finite ordered world-by-six captures")
    worlds = reset_q.shape[0]
    count = snapshot["first_controller_count"]
    elapsed = snapshot["first_physics_time_s"]
    updates = snapshot["first_controller_updates"]
    prior_valid = snapshot["reset_prior_controller_sample_valid"]
    if any(value.shape != (worlds,) for value in (count, elapsed, updates, prior_valid)):
        raise ValueError("startup controller timing fields must contain one value per world")
    first_count_zero = bool((count == 0).all())
    first_time_zero = bool((elapsed == 0).all())
    first_update_once = bool((updates == 1).all())
    no_prior_sample = not bool(prior_valid.bool().any())
    reconstructed = kp.double() * (target.double() - q.double()) - kd.double() * velocity.double()
    error = requested.double() - reconstructed
    close = torch.isclose(requested.double(), reconstructed, atol=1e-5, rtol=1e-5)
    state_matches = (torch.equal(reset_q, q) and torch.equal(
        snapshot["reset_joint_velocity_rad_s"], velocity))
    return {
        "reset_to_first_target_delta_rad_by_world_joint": (target - reset_q).tolist(),
        "first_position_error_rad_by_world_joint": (target - q).tolist(),
        "reconstructed_requested_torque_nm_by_world_joint": reconstructed.tolist(),
        "requested_torque_error_nm_by_world_joint": error.tolist(),
        "requested_torque_match_by_world_joint": close.tolist(),
        "requested_torque_matches_pd": bool(close.all()),
        "requested_torque_max_abs_error_nm": float(error.abs().max()),
        "first_preintegration_state_matches_reset": bool(state_matches),
        "first_controller_count_all_zero": first_count_zero,
        "first_physics_time_all_zero": first_time_zero,
        "first_controller_updates_all_one": first_update_once,
        "reset_has_no_prior_controller_sample": no_prior_sample,
        "checks_passed": (bool(close.all()) and state_matches
                           and first_count_zero and first_time_zero and first_update_once
                           and no_prior_sample),
    }


def _velocity_replica_summary(trace, evidence, common, *, start, stop, stride):
    velocity = trace["joint_velocity_rad_s"]
    if velocity.shape != (*common.shape, 6):
        raise ValueError("velocity trace must contain six ordered joints per sample/world")
    if not torch.isfinite(velocity[common]).all():
        raise ValueError("observed velocity trace contains nonfinite values")
    absolute = velocity.abs()
    crossed = (absolute > EXPECTED_VELOCITY_LIMIT) & common[..., None]
    previous = torch.zeros_like(crossed)
    previous[1:] = crossed[:-1]
    onsets = crossed & ~previous
    mask = common[start:stop]
    observed = mask.any(0)
    complete = mask.all(0)
    local_crossed = crossed[start:stop]
    peaks = torch.where(mask[..., None], absolute[start:stop], -torch.inf).amax(0)
    counts = local_crossed.sum(0)
    onset_counts = onsets[start:stop].sum(0)
    times = trace["sample_time_s"][start:stop]
    if times.shape != mask.shape or not torch.isfinite(times[mask]).all():
        raise ValueError("physics sample times must align with observed velocity samples")
    first_times = torch.where(local_crossed, times[..., None], torch.inf).amin(0)

    def nullable(values):
        return [[float(value) if torch.isfinite(value) else None for value in row]
                for row in values]

    # A saved success sample is one-based; only credit its exact observed sample.
    sample_ids = torch.arange(start + 1, stop + 1)[:, None]
    success = ((trace["native_success_sample"][None, :] == sample_ids) & mask).any(0)
    accepted = (trace["accepted_onset"][start:stop].bool() & mask).any(0)
    terminals = torch.zeros_like(common)
    terminals[stride - 1::stride] = evidence["native_dones"].bool()
    terminal = (terminals[start:stop] & mask).any(0)
    per_joint = []
    for joint in range(6):
        crossing_worlds = counts[:, joint] > 0
        observed_peaks = peaks[observed, joint]
        observed_times = first_times[:, joint]
        finite_times = observed_times[torch.isfinite(observed_times)]
        per_joint.append({
            "joint": f"joint{joint + 1}",
            "observed_worlds": int(observed.sum()),
            "crossing_worlds": int(crossing_worlds.sum()),
            "crossing_samples": int(counts[:, joint].sum()),
            "crossing_onsets": int(onset_counts[:, joint].sum()),
            "peak_observed_abs_rad_s": float(observed_peaks.max()) if observed_peaks.numel() else None,
            "first_observed_crossing_time_s": float(finite_times.min()) if finite_times.numel() else None,
            "complete_worlds_without_observed_crossing": int((complete & ~crossing_worlds).sum()),
            "censored_worlds_without_observed_crossing": int((~complete & ~crossing_worlds).sum()),
        })
    return {
        "per_joint": per_joint,
        "peak_abs_rad_s_by_world_joint": nullable(peaks),
        "crossing_samples_by_world_joint": counts.tolist(),
        "crossing_onsets_by_world_joint": onset_counts.tolist(),
        "first_crossing_time_s_by_world_joint": nullable(first_times),
        "accepted_contact_worlds": int(accepted.sum()),
        "accepted_contact_by_world": accepted.tolist(),
        "native_success_worlds": int(success.sum()),
        "native_success_by_world": success.tolist(),
        "native_terminal_worlds": int(terminal.sum()),
        "native_terminal_by_world": terminal.tolist(),
    }


def _velocity_pair_summary(trace_a, trace_b, a, b, common, *, stride):
    worlds = common.shape[1]
    result = {
        "joint_names": [f"joint{i + 1}" for i in range(6)],
        "velocity_limit_rad_s": EXPECTED_VELOCITY_LIMIT,
        "time_semantics": "elapsed time after physics integration; row 0 includes (0, 0.020] s; later rows begin after 0.020 s",
        "crossing_semantics": "strict abs(qvel) > limit; samples count exposure; onsets count observed exceeded runs and do not recount a run continuing across release",
        "denominator_semantics": "complete means every planned physics sample in the segment lies on paired common support; censored includes partially observed and wholly unobserved worlds, including truncation by native termination; native terminal/success counts are separate; no crossing observed is never a safety pass",
        "contact_semantics": "first accepted onset or native success sample must occur inside this segment on common support",
        "segments": {},
    }
    for name, start, stop in (("row_0", 0, stride),
                              ("later_rows", stride, common.shape[0])):
        mask = common[start:stop]
        if mask.shape[0] == 0:
            raise ValueError("fixed-action comparison requires at least one later control row")
        observed, complete = mask.any(0), mask.all(0)
        cutoff_samples = torch.zeros_like(common)
        cutoff_samples[stride - 1::stride] = a["source_cutoff_after_row"].bool()
        result["segments"][name] = {
            "denominators": {
                "planned_worlds": worlds,
                "observed_worlds": int(observed.sum()),
                "complete_worlds": int(complete.sum()),
                "censored_worlds": int((~complete).sum()),
                "unobserved_worlds": int((~observed).sum()),
                "planned_samples_per_world": stop - start,
                "observed_world_samples": int(mask.sum()),
            },
            "observed_samples_by_world": mask.sum(0).tolist(),
            "complete_by_world": complete.tolist(),
            "source_cutoff_worlds_on_support": int((cutoff_samples[start:stop] & mask).any(0).sum()),
            "replica_a": _velocity_replica_summary(
                trace_a, a, common, start=start, stop=stop, stride=stride),
            "replica_b": _velocity_replica_summary(
                trace_b, b, common, start=start, stop=stop, stride=stride),
        }
    return result


def _pair_summary(replay_a: Path, replay_b: Path, action_sha256: str) -> dict:
    manifests = [json.loads((Path(path) / "completion.json").read_text())
                 for path in (replay_a, replay_b)]
    for manifest in manifests:
        if (not isinstance(manifest, dict)
                or manifest.get("schema_version") != "cat_fixed_action_replay_v3"
                or manifest.get("status") != "completed"
                or manifest.get("replay_mode") != "baseline_fixed_action"
                or manifest.get("intervention") != "none"
                or manifest.get("source_action_sha256") != action_sha256):
            raise ValueError("both replicas must be unmodified original replays of the same action tape")
    a = torch.load(Path(replay_a) / "replay-evidence.pt", map_location="cpu", weights_only=True)
    b = torch.load(Path(replay_b) / "replay-evidence.pt", map_location="cpu", weights_only=True)
    joint_names = [f"joint{index + 1}" for index in range(6)]
    trace_a = torch.load(
        Path(replay_a) / "contact-trace" / "contact-trace.pt",
        map_location="cpu",
        weights_only=True,
    )
    trace_b = torch.load(
        Path(replay_b) / "contact-trace" / "contact-trace.pt",
        map_location="cpu",
        weights_only=True,
    )
    if a["valid"].shape != b["valid"].shape:
        raise ValueError("replay support shapes differ")
    common = a["valid"].bool() & b["valid"].bool()
    if not common.any():
        raise ValueError("replays have no common first-episode support")
    result = {
        "schema_version": "cat_fixed_action_pair_summary_v3",
        "common_support_world_rows": int(common.sum()),
        "support_world_rows_a": int(a["valid"].sum()),
        "support_world_rows_b": int(b["valid"].sum()),
        "comparison_support": "intersection of source episode-0 and both replay first-episode supports, including terminal rows",
        "status": "completed",
        "same_saved_action_tape": True,
        "source_action_sha256": action_sha256,
        "all_same_shape": all(a[key].shape == b[key].shape for key in a),
        "channels": {},
        "impulse_margin_summary_by_joint": [],
    }
    for key in a:
        if a[key].shape != b[key].shape:
            raise ValueError(f"fixed-action evidence shape differs between replicas for {key}")
        world_aligned = a[key].ndim >= 2 and a[key].shape[:2] == common.shape
        left, right = ((a[key][common], b[key][common]) if world_aligned
                       else (a[key], b[key]))
        row = {
            "exactly_equal": bool(torch.equal(left, right)),
            "support_semantics": ("paired common world-row support" if world_aligned
                                  else "unmasked batch-shared evidence; may include zero-filler worlds"),
        }
        if torch.is_floating_point(a[key]):
            difference = (left - right).abs()
            row["max_abs_difference"] = float(difference.max()) if difference.numel() else 0.
            row["nonzero_difference_count"] = int((difference != 0).sum())
        result["channels"][key] = row

    for joint, name in enumerate(joint_names):
        margins = [a["cat_impulse_margin_per_joint"][..., joint][common],
                   b["cat_impulse_margin_per_joint"][..., joint][common]]
        result["impulse_margin_summary_by_joint"].append({
            "joint": name,
            "replica_a_positive_world_steps": int((margins[0] > 0.).sum()),
            "replica_b_positive_world_steps": int((margins[1] > 0.).sum()),
            "replica_a_max_positive_margin": float(margins[0].clamp_min(0.).max()),
            "replica_b_max_positive_margin": float(margins[1].clamp_min(0.).max()),
        })
    caps = torch.tensor(EXPECTED_CAPS, dtype=torch.float64)
    result["substep_load_summary_by_joint"] = []
    if trace_a["valid"].shape != trace_b["valid"].shape:
        raise ValueError("replay physics trace shapes differ")
    samples, worlds = trace_a["valid"].shape
    if worlds != common.shape[1] or samples % common.shape[0]:
        raise ValueError("physics trace does not align with control rows")
    substep_common = (trace_a["valid"].bool() & trace_b["valid"].bool()
                      & common.repeat_interleave(samples // common.shape[0], dim=0))
    result["common_support_physics_world_samples"] = int(substep_common.sum())
    result["velocity_outcomes"] = _velocity_pair_summary(
        trace_a, trace_b, a, b, substep_common, stride=samples // common.shape[0],
    )
    startup_a, startup_b = [torch.load(
        Path(path) / "startup" / "first-action-snapshot.pt",
        map_location="cpu", weights_only=True,
    ) for path in (replay_a, replay_b)]
    checks_a = _startup_check(startup_a)
    checks_b = _startup_check(startup_b)
    reset_matches = all(torch.equal(startup_a[key], startup_b[key]) for key in (
        "reset_joint_position_rad", "reset_joint_velocity_rad_s", "reset_ctrl_target_rad",
    ))
    first_action_matches = torch.equal(
        startup_a["first_action_raw"], startup_b["first_action_raw"],
    )
    first_gains_match = all(torch.equal(startup_a[key], startup_b[key]) for key in (
        "first_applied_kp", "first_applied_kd",
    ))
    first_targets_match = torch.equal(
        startup_a["first_delivered_joint_target_rad"],
        startup_b["first_delivered_joint_target_rad"],
    )
    first_requested_torque_matches = torch.equal(
        startup_a["first_requested_torque_nm"],
        startup_b["first_requested_torque_nm"],
    )
    reset_gains_match = all(torch.equal(startup_a[key], startup_b[key]) for key in (
        "reset_stiffness_action_raw", "reset_stiffness_coordinate",
        "reset_stiffness_kp", "reset_stiffness_kd",
    ))
    result["startup_checks"] = {
        "joint_names": joint_names,
        "torque_equation": "requested_torque = kp * (delivered_target - preintegration_qpos) - kd * preintegration_qvel; before clipping",
        "torque_tolerance": {"absolute_nm": 1e-5, "relative": 1e-5},
        "reset_state_matches_between_replicas": reset_matches,
        "first_raw_action_matches": first_action_matches,
        "first_gains_match": first_gains_match,
        "first_delivered_target_matches": first_targets_match,
        "first_requested_torque_matches": first_requested_torque_matches,
        "reset_gains_match": reset_gains_match,
        "replica_a": checks_a,
        "replica_b": checks_b,
        "all_checks_passed": (reset_matches and first_action_matches and first_gains_match
                              and first_targets_match and first_requested_torque_matches
                              and reset_gains_match and checks_a["checks_passed"]
                              and checks_b["checks_passed"]),
    }
    for joint, name in enumerate(joint_names):
        summaries = []
        for trace in (trace_a, trace_b):
            valid = substep_common
            loads = trace["joint_load_nms"][..., joint]
            observed = loads[valid]
            summaries.append({
                "samples_over_cap": int((observed > caps[joint]).sum()),
                "peak_observed_load_nms": float(observed.max()) if observed.numel() else None,
                "cap_nms": EXPECTED_CAPS[joint],
            })
        result["substep_load_summary_by_joint"].append({
            "joint": name,
            "replica_a": summaries[0],
            "replica_b": summaries[1],
        })
    result["interpretation"] = (
        "same-mode fixed-action A/A repeatability diagnostic on common first-episode support; "
        "one action tape and two sequential fresh environments; not a population repeatability estimate; "
        "no CaT-credit or dose-effect claim"
    )
    return result


def run_fixed_action_replay(
    index: int,
    training_campaign: Path,
    source_completion: Path,
    source_rollout: Path,
    output: Path,
    *,
    device: str = "cuda:0",
) -> dict:
    if index not in (0, 2, 4):
        raise ValueError("fixed-action replay requires a baseline .5 array index: 0, 2, or 4")
    spec = run_spec(index)
    if spec["max_p"] != .5:
        raise ValueError("fixed-action replay is baseline-only")
    tape = load_fixed_action_tape(
        source_completion,
        source_rollout,
        expected_seed=spec["seed"],
        expected_run_index=spec["run_index"],
        expected_checkpoint_sha256=spec["expected_checkpoint_sha256"],
    )
    validate_rollout_manifest(tape["manifest"])
    source_manifest_path = os.environ.get("Z1_AUDIT_SOURCE_MANIFEST")
    if not source_manifest_path or not Path(source_manifest_path).is_file():
        raise ValueError("Z1_AUDIT_SOURCE_MANIFEST must identify the verified source.sha256 file")
    current_source_manifest_sha256 = file_sha256(Path(source_manifest_path))

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    replay_paths = [output / f"replay-{index}" for index in range(REPLAY_COUNT)]
    manifests = [
        _run_one_replay(
            replay_index,
            spec,
            tape,
            Path(training_campaign),
            replay_paths[replay_index],
            device=device,
        )
        for replay_index in range(REPLAY_COUNT)
    ]
    pair_summary = _pair_summary(replay_paths[0], replay_paths[1], tape["action_sha256"])
    pair_summary["replay_source_manifest_sha256"] = current_source_manifest_sha256
    pair_summary["action_source_manifest_sha256"] = tape["manifest"]["source_manifest_sha256"]
    pair_summary["replay_code_sha256"] = file_sha256(Path(__file__))
    pair_summary["observer_code_sha256"] = file_sha256(
        Path(__file__).with_name("impact_speed_observer.py")
    )
    pair_summary["runtime_identity_matches"] = (
        manifests[0]["runtime_identity"] == manifests[1]["runtime_identity"]
    )
    pair_summary["reset_hashes_match_each_other"] = all(
        manifest["initial_reset_hashes_match_source"] for manifest in manifests
    )
    (output / "pair-summary.json").write_text(
        json.dumps(pair_summary, indent=2, allow_nan=False) + "\n"
    )
    return pair_summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, required=True, choices=(0, 2, 4))
    parser.add_argument("--training-campaign", type=Path, required=True)
    parser.add_argument("--source-completion", type=Path, required=True)
    parser.add_argument("--source-rollout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    report = run_fixed_action_replay(
        args.index,
        args.training_campaign,
        args.source_completion,
        args.source_rollout,
        args.output,
        device=args.device,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
