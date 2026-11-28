"""Pure evidence, reconstruction, and pairing rules for the frozen CaT rollout audit."""

from __future__ import annotations

import hashlib
import json
import math

import torch


DOSES = (.5, .75)
SEEDS = (10, 11, 12)
RUN_INDICES = (1, 3, 5)
CHECKPOINT_HASHES = (
    "5d106461e602fbbfe5a1ab9c97b4d860298bfb3760ec6384a3fdb1dc3eb43f54",
    "89cd86ca904854a39143a173e0a77217ed5b82710b509b0b90a696dd07dcd689",
    "bdb0bc0a7c4445a29b2b75fb06b654d30c44627a07b8bdfaaef9276d36ac1ead",
)
NUM_STEPS = 24
NUM_WORLDS = 384
EXPECTED_CAPS = [.369, .246, .738, .369, .246, .0164]
EXPECTED_VELOCITY_LIMIT = 3.1415
EXPECTED_GAMMA = .99
EXPECTED_LAMBDA = .95
EXPECTED_NORMALIZE_ADVANTAGE_PER_MINI_BATCH = False
EXPECTED_IMPACT_REWARD_CALLABLE = (
    "src.tasks.hammer.mdp.rewards.FirstStrikeDeliveredRewardTerm"
)
EXPECTED_IMPACT_REWARD_I_REF = 0.2799950838088989
EXPECTED_IMPACT_REWARD_WEIGHT = 4.0
EXPECTED_CONTROL_DT_S = .02


def run_spec(index: int) -> dict:
    """Map array slots to the fixed paired checkpoints and velocity-CaT doses."""
    if isinstance(index, bool) or not isinstance(index, int) or index not in range(6):
        raise ValueError("array index must be 0..5")
    seed_slot, dose_slot = divmod(index, 2)
    return {
        "seed": SEEDS[seed_slot],
        "run_index": RUN_INDICES[seed_slot],
        "max_p": DOSES[dose_slot],
        "dose_label": "baseline_0p5" if dose_slot == 0 else "target_0p75",
        "expected_checkpoint_sha256": CHECKPOINT_HASHES[seed_slot],
    }


def tensor_sha256(*values: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for value in values:
        tensor = value.detach().cpu().contiguous()
        digest.update(str((tuple(tensor.shape), str(tensor.dtype))).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def contract_hash_without_velocity_dose(contract: dict) -> str:
    """Hash the impact contract after neutralizing its sole allowed audit change."""
    normalized = json.loads(json.dumps(contract, sort_keys=True))
    try:
        normalized["safety"]["cat_soft"]["max_p"] = .5
    except (KeyError, TypeError) as exc:
        raise ValueError("impact contract has no velocity CaT max_p field") from exc
    payload = json.dumps(normalized, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def expected_stored_reward(
    rewards: torch.Tensor,
    delta: torch.Tensor,
    r_pos: torch.Tensor,
    values: torch.Tensor,
    timeouts: torch.Tensor,
    *,
    gamma: float,
) -> torch.Tensor:
    """Reconstruct CatPPO's stored reward including its soft timeout bootstrap."""
    if not math.isfinite(gamma) or not 0. <= gamma <= 1.:
        raise ValueError("gamma must be finite and lie in [0, 1]")
    reward = rewards.reshape(-1)
    soft = delta.reshape(-1)
    positive = r_pos.reshape(-1)
    timeout = timeouts.reshape(-1).to(device=reward.device, dtype=reward.dtype)
    value = values.reshape(-1).to(device=reward.device, dtype=reward.dtype)
    if any(item.shape != reward.shape for item in (soft, positive, timeout, value)):
        raise ValueError("reward, CaT, value, and timeout vectors must align by world")
    if not all(bool(torch.isfinite(item).all()) for item in (reward, soft, positive, timeout, value)):
        raise ValueError("CatPPO reward-path inputs must be finite")
    return reward - soft * positive + (1. - soft) * gamma * value * timeout


def reconstruct_cat_returns(
    rewards: torch.Tensor,
    values: torch.Tensor,
    soft_dones: torch.Tensor,
    hard_dones: torch.Tensor,
    final_bootstrap: torch.Tensor,
    *,
    gamma: float,
    lam: float,
    normalize_advantage_per_mini_batch: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independently reconstruct saved dual-mask returns and advantage values."""
    if rewards.ndim != 3 or rewards.shape[-1] != 1:
        raise ValueError("rollout rewards must have shape (steps, worlds, 1)")
    if any(item.shape != rewards.shape for item in (values, soft_dones, hard_dones)):
        raise ValueError("CatPPO reward, value, and done buffers must have identical shapes")
    if final_bootstrap.shape != rewards.shape[1:]:
        raise ValueError("final bootstrap must contain one value per rollout world")
    if not (math.isfinite(gamma) and math.isfinite(lam) and 0. <= gamma <= 1. and 0. <= lam <= 1.):
        raise ValueError("gamma and lambda must be finite and lie in [0, 1]")
    if not all(bool(torch.isfinite(item).all()) for item in
               (rewards, values, soft_dones, hard_dones, final_bootstrap)):
        raise ValueError("CatPPO return reconstruction requires finite inputs")
    returns = torch.empty_like(rewards)
    advantage = torch.zeros_like(final_bootstrap)
    for step in reversed(range(rewards.shape[0])):
        next_value = final_bootstrap if step == rewards.shape[0] - 1 else values[step + 1]
        continuation = (1. - soft_dones[step]) * (1. - hard_dones[step].to(rewards.dtype))
        delta = rewards[step] + continuation * gamma * next_value - values[step]
        advantage = delta + continuation * gamma * lam * advantage
        returns[step] = advantage + values[step]
    advantages = returns - values
    if not normalize_advantage_per_mini_batch:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    return returns, advantages


def validate_episode_reset_alignment(
    episode_index: torch.Tensor,
    native_dones: torch.Tensor,
    timeouts: torch.Tensor | None = None,
) -> dict[str, bool | int]:
    """Prove that rollout episode ids advance exactly after native done flags."""
    if episode_index.ndim != 2:
        raise ValueError("episode_index must have shape (steps, worlds)")
    if native_dones.ndim == 3 and native_dones.shape[-1] == 1:
        native_dones = native_dones[..., 0]
    if native_dones.shape != episode_index.shape or episode_index.shape[0] < 1:
        raise ValueError("episode_index and native dones must align by step and world")
    if torch.is_floating_point(episode_index):
        if not bool(torch.isfinite(episode_index).all()) or not bool(
            (episode_index == episode_index.round()).all()
        ):
            raise ValueError("episode_index must contain finite integer counters")
    if bool((episode_index < 0).any()) or not bool((episode_index[0] == 0).all()):
        raise ValueError("episode_index must start at zero and remain nonnegative")
    if (torch.is_floating_point(native_dones)
            and not bool(torch.isfinite(native_dones).all())) or not bool(
        ((native_dones == 0) | (native_dones == 1)).all()
    ):
        raise ValueError("native dones must contain finite binary flags")
    done_flags = native_dones.bool()
    if timeouts is None:
        timeout_flags = torch.zeros_like(done_flags)
    else:
        if timeouts.ndim == 3 and timeouts.shape[-1] == 1:
            timeouts = timeouts[..., 0]
        if timeouts.shape != episode_index.shape:
            raise ValueError("timeout flags must align with native dones by step and world")
        if (torch.is_floating_point(timeouts)
                and not bool(torch.isfinite(timeouts).all())) or not bool(
            ((timeouts == 0) | (timeouts == 1)).all()
        ):
            raise ValueError("timeouts must contain finite binary flags")
        timeout_flags = timeouts.bool()
        if bool((timeout_flags & ~done_flags).any()):
            raise ValueError("timeout flags must be a subset of native dones")
    if episode_index.shape[0] > 1:
        observed_increments = episode_index[1:] - episode_index[:-1]
        expected_increments = done_flags[:-1].to(dtype=observed_increments.dtype)
        if not torch.equal(observed_increments, expected_increments):
            raise ValueError("episode_index increments must match native dones")
    return {
        "episode_reset_consistency": True,
        "native_done_transition_count": int(done_flags.sum().item()),
        "timeout_transition_count": int(timeout_flags.sum().item()),
    }


def validate_native_done_agreement(
    returned_dones: torch.Tensor,
    stored_dones: torch.Tensor,
) -> bool:
    """Require CatPPO storage to preserve every returned native done, including the last row."""
    if returned_dones.ndim == 3 and returned_dones.shape[-1] == 1:
        returned_dones = returned_dones[..., 0]
    if stored_dones.ndim == 3 and stored_dones.shape[-1] == 1:
        stored_dones = stored_dones[..., 0]
    if (returned_dones.ndim != 2 or stored_dones.ndim != 2
            or returned_dones.shape != stored_dones.shape):
        raise ValueError("returned native dones and CatPPO storage must have matching shapes")
    for dones in (returned_dones, stored_dones):
        if ((torch.is_floating_point(dones) and not bool(torch.isfinite(dones).all()))
                or not bool(((dones == 0) | (dones == 1)).all())):
            raise ValueError("returned and stored native dones must contain finite binary flags")
    if not torch.equal(returned_dones.bool(), stored_dones.bool()):
        raise ValueError("returned native dones differ from CatPPO storage")
    return True


def payout_episode_evidence(
    impact_payout: torch.Tensor,
    episode_index: torch.Tensor,
    contact_started: torch.Tensor,
    route_sign: torch.Tensor,
    cat_delta: torch.Tensor,
) -> list[dict]:
    """Attribute reward payouts only to accepted contact in the same preceding episode."""
    shape = impact_payout.shape
    if impact_payout.ndim != 2 or any(
        item.shape != shape for item in (episode_index, contact_started, route_sign, cat_delta)
    ):
        raise ValueError("payout attribution channels must all have shape (steps, worlds)")
    if not bool(torch.isfinite(impact_payout).all() and torch.isfinite(cat_delta).all()):
        raise ValueError("payout attribution requires finite impact reward and CaT channels")
    events = []
    for world in range(shape[1]):
        episodes = torch.unique(episode_index[:, world], sorted=True)
        for episode in episodes.tolist():
            in_episode = episode_index[:, world] == episode
            paid = in_episode & (impact_payout[:, world] > 0)
            if not bool(paid.any()):
                continue
            payout_steps = torch.nonzero(paid, as_tuple=False).flatten()
            episode_contacts = torch.nonzero(
                in_episode & contact_started[:, world].bool(), as_tuple=False,
            ).flatten()
            contact_before_payout = [
                bool((episode_contacts <= step).any()) for step in payout_steps.tolist()
            ]
            events.append({
                "world": world,
                "episode_index": int(episode),
                "first_attempt": int(episode) == 0,
                "positive_payout_steps": payout_steps.tolist(),
                "positive_payout_dt": impact_payout[payout_steps, world].tolist(),
                "payout_total_dt": float(impact_payout[payout_steps, world].sum()),
                "accepted_contact_seen_same_episode": bool(episode_contacts.numel()),
                "first_contact_step": int(episode_contacts[0]) if episode_contacts.numel() else None,
                "contact_before_or_at_each_payout": contact_before_payout,
                "all_payouts_follow_accepted_contact": all(contact_before_payout),
                "route_sign": int(route_sign[payout_steps[0], world]),
                "cat_delta_at_payout": cat_delta[payout_steps, world].tolist(),
            })
    return events


def validate_rollout_manifest(manifest: dict) -> None:
    """Fail closed unless the artifact proves the complete bounded native audit."""
    if not isinstance(manifest, dict):
        raise ValueError("rollout audit manifest must be a JSON object")
    required = (
        "schema_version", "status", "run_class", "seed", "run_index", "max_p", "worlds",
        "num_steps_per_env", "storage_steps", "transitions_collected", "training_updates",
        "optimizer_update_called", "expected_checkpoint_sha256", "checkpoint_sha256",
        "runner_checkpoint_iteration", "all_joint_limits_unchanged", "imp_max_p",
        "velocity_limit_rad_s", "impulse_caps_nms", "gamma", "lambda",
        "reward_term_names", "reward_term_weights", "impact_reward_term",
        "impact_reward_weight", "stored_reward_matches_reconstruction",
        "cat_channels_match_term_payouts", "returns_reconstruction_matches", "returns_finite",
        "normalize_advantage_per_mini_batch", "native_termination_preserved",
        "actor_critic_parameters_unchanged", "actor_critic_parameter_sha256",
        "normalizer_buffers_before_sha256", "normalizer_buffers_after_sha256",
        "reset_hashes", "reset_hashes_sha256", "initial_route_signs", "initial_rng_sha256",
        "first_action_sha256", "action_rollout_sha256", "baseline_contract_sha256",
        "impact_payout_observed", "impact_payout_contact_linkage_observed",
        "impact_payout_positive_step_count", "impact_payout_linkage_status",
        "impact_payout_events", "impact_reward_runtime", "episode_reset",
        "runtime_identity", "source_manifest_sha256", "rollout_tensors_sha256",
        "contact_trace_tensors_sha256", "native_done_storage_matches", "dose_override",
        "action_type", "speed_mode",
        "speed_bounds_mps", "controller_identity", "action_dim", "action_term_dims",
        "action_terms",
    )
    if any(key not in manifest for key in required):
        raise ValueError("rollout audit manifest is missing required evidence")
    if manifest["schema_version"] != "cat_rollout_audit_v1" or manifest["status"] != "completed":
        raise ValueError("rollout audit schema/status differs or is not completed")
    worlds = manifest["worlds"]
    if isinstance(worlds, bool) or not isinstance(worlds, int) or worlds not in (96, NUM_WORLDS):
        raise ValueError("rollout audit must use a reviewed 96- or 384-world profile")
    spec_index = next((index for index in range(6)
                       if run_spec(index)["seed"] == manifest["seed"]
                       and run_spec(index)["run_index"] == manifest["run_index"]
                       and run_spec(index)["max_p"] == manifest["max_p"]), None)
    if spec_index is None:
        raise ValueError("rollout audit seed, checkpoint, and dose do not match a reviewed slot")
    spec = run_spec(spec_index)
    expected_run_class = "six_slot_diagnostic" if worlds == NUM_WORLDS else "bounded_qualification"
    if manifest["run_class"] != expected_run_class:
        raise ValueError("rollout audit profile does not match its world count")
    if manifest["num_steps_per_env"] != NUM_STEPS or manifest["storage_steps"] != NUM_STEPS:
        raise ValueError("CatPPO audit must fill the complete 24-step rollout buffer")
    if manifest["transitions_collected"] != manifest["worlds"] * NUM_STEPS:
        raise ValueError("rollout transition count disagrees with worlds and horizon")
    if manifest["training_updates"] != 0 or manifest["optimizer_update_called"] is not False:
        raise ValueError("CatPPO path audit must contain zero optimizer updates")
    if manifest["runner_checkpoint_iteration"] != 49:
        raise ValueError("rollout audit must load the reviewed final update-49 checkpoint")
    if manifest["expected_checkpoint_sha256"] != spec["expected_checkpoint_sha256"] or \
            manifest["checkpoint_sha256"] != spec["expected_checkpoint_sha256"]:
        raise ValueError("rollout audit checkpoint identity/hash differs from the reviewed slot")
    if manifest["max_p"] not in DOSES or manifest["imp_max_p"] != .2:
        raise ValueError("CaT dose differs from the reviewed velocity-only change")
    if (manifest["gamma"] != EXPECTED_GAMMA or manifest["lambda"] != EXPECTED_LAMBDA
            or manifest["normalize_advantage_per_mini_batch"]
            is not EXPECTED_NORMALIZE_ADVANTAGE_PER_MINI_BATCH):
        raise ValueError("CatPPO return hyperparameters differ from the reviewed training config")
    names, weights = manifest["reward_term_names"], manifest["reward_term_weights"]
    if (not isinstance(names, list) or not isinstance(weights, list) or not names
            or len(names) != len(weights) or len(set(names)) != len(names)
            or any(not isinstance(name, str) or not name for name in names)
            or any(not isinstance(weight, (int, float)) or isinstance(weight, bool)
                   or not math.isfinite(weight) for weight in weights)):
        raise ValueError("named reward-term payout contract is incomplete or nonfinite")
    if (manifest["impact_reward_term"] != "delivered_impulse"
            or "delivered_impulse" not in names
            or manifest["impact_reward_weight"] != weights[names.index("delivered_impulse")]
            or manifest["impact_reward_weight"] != EXPECTED_IMPACT_REWARD_WEIGHT):
        raise ValueError("audit must retain positive-weight delivered-impulse reward")
    reward_runtime = manifest["impact_reward_runtime"]
    if (not isinstance(reward_runtime, dict)
            or reward_runtime.get("callable") != EXPECTED_IMPACT_REWARD_CALLABLE
            or reward_runtime.get("i_ref") != EXPECTED_IMPACT_REWARD_I_REF
            or reward_runtime.get("saturate") is not False
            or reward_runtime.get("weight") != EXPECTED_IMPACT_REWARD_WEIGHT
            or reward_runtime.get("control_dt_s") != EXPECTED_CONTROL_DT_S
            or reward_runtime.get("weight") != manifest["impact_reward_weight"]):
        raise ValueError("live delivered-impact reward contract differs from the reviewed one-shot reader")
    episode_reset = manifest["episode_reset"]
    if not isinstance(episode_reset, dict):
        raise ValueError("episode-reset evidence must be an object")
    for field in ("native_done_transition_count", "timeout_transition_count",
                  "episode_segments_observed"):
        value = episode_reset.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("episode-reset transition counts must be nonnegative integers")
    if (episode_reset["native_done_transition_count"] > manifest["transitions_collected"]
            or episode_reset["timeout_transition_count"] > episode_reset[
                "native_done_transition_count"]
            or not manifest["worlds"] <= episode_reset["episode_segments_observed"]
            <= manifest["transitions_collected"]
            or episode_reset.get("episode_reset_consistency") is not True):
        raise ValueError("episode-reset counters or alignment are inconsistent")
    for field in ("episode_index_sha256", "native_dones_sha256", "storage_dones_sha256"):
        digest = episode_reset.get(field)
        if (not isinstance(digest, str) or len(digest) != 64
                or any(char not in "0123456789abcdef" for char in digest)):
            raise ValueError("episode-reset tensor hashes must be lowercase SHA-256 values")
    if episode_reset["native_dones_sha256"] != episode_reset["storage_dones_sha256"]:
        raise ValueError("returned and stored native-done hashes disagree")
    runtime_identity = manifest["runtime_identity"]
    runtime_fields = (
        "node", "gpu_uuid", "gpu_name", "cuda_visible_device", "driver_version",
        "torch_version", "cuda_runtime_version", "python_version", "mujoco_version",
        "warp_version", "cuda_device_uuid", "cuda_pci_bus_id", "cuda_device_order",
        "torch_matmul_fp32_precision",
    )
    if (not isinstance(runtime_identity, dict)
            or any(not isinstance(runtime_identity.get(field), str)
                   or not runtime_identity[field] for field in runtime_fields)):
        raise ValueError("runtime identity must include node, physical GPU, and software versions")
    device_index = runtime_identity.get("cuda_device_index")
    if isinstance(device_index, bool) or not isinstance(device_index, int) or device_index < 0:
        raise ValueError("runtime identity must include a nonnegative CUDA device index")
    for field in ("torch_deterministic_algorithms", "torch_cudnn_deterministic",
                  "torch_cudnn_benchmark"):
        if not isinstance(runtime_identity.get(field), bool):
            raise ValueError("runtime identity must record relevant deterministic backend flags")
    source_hash = manifest["source_manifest_sha256"]
    if (not isinstance(source_hash, str) or len(source_hash) != 64
            or any(char not in "0123456789abcdef" for char in source_hash)):
        raise ValueError("source manifest identity must be a lowercase SHA-256 value")
    if manifest["impulse_caps_nms"] != EXPECTED_CAPS or manifest["velocity_limit_rad_s"] != EXPECTED_VELOCITY_LIMIT:
        raise ValueError("rollout audit changed a configured physical joint limit")
    if manifest["all_joint_limits_unchanged"] is not True:
        raise ValueError("rollout audit did not preserve all configured joint limits")
    if (manifest["action_dim"] != 13 or manifest["action_term_dims"] != [6, 6, 1]
            or manifest["action_terms"] != ["joint_position", "joint_stiffness", "strike_speed"]
            or manifest["action_type"] != "joint_position_variable_impedance_sampled_pd"
            or manifest["speed_mode"] != "policy" or manifest["speed_bounds_mps"] != [1.5, 2.2]
            or manifest["controller_identity"] != "sampled_vic500_v1"):
        raise ValueError("rollout audit changed the learned-impedance or autonomous speed action contract")
    for field in ("stored_reward_matches_reconstruction", "cat_channels_match_term_payouts",
                  "returns_reconstruction_matches", "returns_finite", "native_termination_preserved",
                  "actor_critic_parameters_unchanged", "native_done_storage_matches"):
        if manifest[field] is not True:
            raise ValueError(f"rollout audit failed required invariant: {field}")
    if not isinstance(manifest["normalize_advantage_per_mini_batch"], bool):
        raise ValueError("rollout audit must record CatPPO advantage normalization semantics")
    hashes = (
        "expected_checkpoint_sha256", "checkpoint_sha256", "actor_critic_parameter_sha256",
        "normalizer_buffers_before_sha256", "normalizer_buffers_after_sha256",
        "reset_hashes_sha256", "initial_rng_sha256", "first_action_sha256",
        "action_rollout_sha256", "baseline_contract_sha256",
        "rollout_tensors_sha256", "contact_trace_tensors_sha256",
    )
    if any(not isinstance(manifest[field], str) or len(manifest[field]) != 64
           or any(char not in "0123456789abcdef" for char in manifest[field]) for field in hashes):
        raise ValueError("rollout audit pairing hashes must be complete lowercase SHA-256 values")
    if manifest["normalizer_buffers_changed_during_collection"] is not (
        manifest["normalizer_buffers_before_sha256"] != manifest["normalizer_buffers_after_sha256"]
    ):
        raise ValueError("normalizer change flag disagrees with before/after hashes")
    if (not isinstance(manifest["reset_hashes"], list)
            or not isinstance(manifest["initial_route_signs"], list)):
        raise ValueError("initial reset/route evidence must be lists covering every rollout world")
    if (len(manifest["reset_hashes"]) != manifest["worlds"]
            or len(manifest["initial_route_signs"]) != manifest["worlds"]):
        raise ValueError("initial reset/route evidence must contain every rollout world")
    if (not isinstance(manifest["reset_hashes"], list)
            or any(not isinstance(value, str) or len(value) != 64
                   or any(char not in "0123456789abcdef" for char in value)
                   for value in manifest["reset_hashes"])):
        raise ValueError("per-world reset hashes must be complete SHA-256 values")
    if any(sign not in (-1, 0, 1) for sign in manifest["initial_route_signs"]):
        raise ValueError("initial route evidence contains an unknown route")
    if hashlib.sha256("".join(manifest["reset_hashes"]).encode()).hexdigest() != manifest[
        "reset_hashes_sha256"
    ]:
        raise ValueError("aggregate reset hash disagrees with per-world reset evidence")
    expected_route_counts = {
        str(sign): manifest["initial_route_signs"].count(sign) for sign in (-1, 0, 1)
    }
    if manifest.get("initial_route_counts") != expected_route_counts:
        raise ValueError("initial route counts disagree with per-world route evidence")
    positive_step_count = manifest["impact_payout_positive_step_count"]
    if (isinstance(positive_step_count, bool) or not isinstance(positive_step_count, int)
            or positive_step_count < 0):
        raise ValueError("impact-payout positive-step count must be a nonnegative integer")
    if (not isinstance(manifest["impact_payout_observed"], bool)
            or manifest["impact_payout_observed"] != (positive_step_count > 0)):
        raise ValueError("impact-payout presence/count disagree")
    linkage_status = manifest["impact_payout_linkage_status"]
    if linkage_status not in (
        "observed", "inconsistent_positive_payout_without_prior_contact",
        "unresolved_no_positive_payout_in_rollout",
    ):
        raise ValueError("impact-payout contact-linkage status is unknown")
    if (not isinstance(manifest["impact_payout_contact_linkage_observed"], bool)
            or manifest["impact_payout_contact_linkage_observed"] != (linkage_status == "observed")):
        raise ValueError("impact-payout contact-linkage status is inconsistent")
    if (manifest["impact_payout_contact_linkage_observed"] and positive_step_count == 0
            or linkage_status == "unresolved_no_positive_payout_in_rollout" and positive_step_count != 0
            or linkage_status == "inconsistent_positive_payout_without_prior_contact"
            and positive_step_count == 0):
        raise ValueError("impact-payout linkage status disagrees with payout presence")
    events = manifest["impact_payout_events"]
    if not isinstance(events, list):
        raise ValueError("impact-payout event evidence must be a list")
    if sum(len(event.get("positive_payout_steps", [])) for event in events
           if isinstance(event, dict)) != positive_step_count:
        raise ValueError("impact-payout event evidence disagrees with the positive-step count")
    every_event_linked = bool(events)
    seen_events = set()
    for event in events:
        if not isinstance(event, dict):
            raise ValueError("impact-payout event evidence must contain objects")
        payout_steps = event.get("positive_payout_steps")
        contact_flags = event.get("contact_before_or_at_each_payout")
        contact_step = event.get("first_contact_step")
        key = (event.get("world"), event.get("episode_index"))
        world, episode = key
        if key in seen_events:
            raise ValueError("impact-payout events must be unique by world and episode")
        seen_events.add(key)
        if (isinstance(world, bool) or not isinstance(world, int) or not 0 <= world < worlds
                or isinstance(episode, bool) or not isinstance(episode, int) or episode < 0
                or event.get("first_attempt") is not (episode == 0)):
            raise ValueError("impact-payout event has an invalid world/episode identity")
        if (not isinstance(payout_steps, list) or not payout_steps
                or not isinstance(contact_flags, list) or len(payout_steps) != len(contact_flags)
                or any(isinstance(step, bool) or not isinstance(step, int) or step < 0
                       or step >= NUM_STEPS for step in payout_steps)
                or any(not isinstance(flag, bool) for flag in contact_flags)):
            raise ValueError("impact-payout event is missing aligned payout/contact-order evidence")
        if len(payout_steps) != 1:
            raise ValueError(
                "one-shot reward must emit at most one payout per world/episode"
            )
        all_follow = all(contact_flags)
        if event.get("all_payouts_follow_accepted_contact") is not all_follow:
            raise ValueError("impact-payout event summary disagrees with contact-order evidence")
        accepted_contact = event.get("accepted_contact_seen_same_episode")
        if (not isinstance(accepted_contact, bool)
                or accepted_contact != (contact_step is not None)):
            raise ValueError("impact-payout event contact presence disagrees with its contact step")
        if contact_step is not None:
            if (isinstance(contact_step, bool) or not isinstance(contact_step, int)
                    or contact_step < 0 or contact_step >= NUM_STEPS
                    or contact_flags != [contact_step <= step for step in payout_steps]):
                raise ValueError("payout contact-order flags disagree with the first contact step")
        if all_follow:
            if (isinstance(contact_step, bool) or not isinstance(contact_step, int)
                    or any(contact_step > step for step in payout_steps)):
                raise ValueError("linked impact payout must follow accepted same-episode contact")
        elif contact_step is not None and (isinstance(contact_step, bool)
                                           or not isinstance(contact_step, int)
                                           or contact_step < 0 or contact_step >= NUM_STEPS):
            raise ValueError("unlinked impact payout has an invalid accepted-contact step")
        every_event_linked = every_event_linked and all_follow
        payout_values = event.get("positive_payout_dt")
        cat_values = event.get("cat_delta_at_payout")
        payout_total = event.get("payout_total_dt")
        route_sign = event.get("route_sign")
        if (not isinstance(payout_values, list) or not isinstance(cat_values, list)
                or len(payout_values) != len(payout_steps) or len(cat_values) != len(payout_steps)
                or any(not math.isfinite(value) or value <= 0 for value in payout_values)
                or any(not math.isfinite(value) or not 0. <= value <= manifest["max_p"]
                       for value in cat_values)
                or isinstance(route_sign, bool) or route_sign not in (-1, 0, 1)
                or not isinstance(payout_total, (int, float)) or isinstance(payout_total, bool)
                or not math.isfinite(payout_total)
                or not math.isclose(payout_total, sum(payout_values), rel_tol=1e-5, abs_tol=1e-7)):
            raise ValueError("impact-payout event channels do not align by payout step")
    if manifest["impact_payout_contact_linkage_observed"] != every_event_linked:
        raise ValueError("manifest linkage claim does not cover every positive payout event")
    dose_override = manifest["dose_override"]
    if not isinstance(dose_override, dict):
        raise ValueError("runtime dose override evidence must be an object")
    if (dose_override.get("checkpoint_contract_max_p") != .5
            or dose_override.get("runtime_override_max_p") != manifest["max_p"]
            or not isinstance(dose_override.get("override_applied"), bool)
            or dose_override.get("override_applied") is not (manifest["max_p"] != .5)):
        raise ValueError("runtime velocity-dose override does not match its strictly loaded checkpoint")


def validate_baseline_repeatability(first: dict, second: dict) -> dict:
    """Require two independent .5 rollouts to match before a dose effect is examined."""
    validate_rollout_manifest(first)
    validate_rollout_manifest(second)
    if first["max_p"] != .5 or second["max_p"] != .5:
        raise ValueError("baseline A/A repeatability requires two .5-dose rollouts")
    if (first["seed"], first["run_index"]) != (second["seed"], second["run_index"]):
        raise ValueError("baseline A/A repeatability requires the same seed and checkpoint")
    parity_fields = (
        "expected_checkpoint_sha256", "checkpoint_sha256", "runner_checkpoint_iteration",
        "actor_critic_parameter_sha256", "normalizer_buffers_before_sha256",
        "normalizer_buffers_after_sha256", "reset_hashes", "reset_hashes_sha256",
        "initial_route_signs", "initial_rng_sha256", "first_action_sha256",
        "action_rollout_sha256", "rollout_tensors_sha256",
        "contact_trace_tensors_sha256", "baseline_contract_sha256", "impact_reward_runtime",
        "episode_reset", "runtime_identity", "source_manifest_sha256", "worlds",
        "run_class", "imp_max_p", "velocity_limit_rad_s", "impulse_caps_nms",
        "gamma", "lambda", "normalize_advantage_per_mini_batch", "reward_term_names",
        "reward_term_weights", "impact_payout_events", "impact_payout_positive_step_count",
        "impact_payout_linkage_status", "action_type", "speed_mode", "speed_bounds_mps",
        "controller_identity", "action_dim", "action_term_dims", "action_terms",
    )
    for field in parity_fields:
        if first[field] != second[field]:
            raise ValueError(f"baseline A/A mismatch in {field}")
    return {
        "seed": first["seed"],
        "run_index": first["run_index"],
        "baseline_repeatable": True,
        "same_runtime_checkpoint_initialization_and_rollout": True,
        "rollout_tensors_sha256": first["rollout_tensors_sha256"],
        "contact_trace_tensors_sha256": first["contact_trace_tensors_sha256"],
    }


def validate_dose_intervention_compatibility(baseline: dict, target: dict) -> dict:
    """Match pre-intervention conditions while allowing downstream trajectories to respond."""
    validate_rollout_manifest(baseline)
    validate_rollout_manifest(target)
    if baseline["max_p"] != .5 or target["max_p"] != .75:
        raise ValueError("dose intervention requires the reviewed .5 baseline and .75 target")
    if (baseline["seed"], baseline["run_index"]) != (target["seed"], target["run_index"]):
        raise ValueError("dose intervention requires the same seed and frozen checkpoint")
    input_fields = (
        "expected_checkpoint_sha256", "checkpoint_sha256", "runner_checkpoint_iteration",
        "actor_critic_parameter_sha256", "normalizer_buffers_before_sha256",
        "reset_hashes", "reset_hashes_sha256", "initial_route_signs",
        "initial_rng_sha256", "first_action_sha256", "baseline_contract_sha256",
        "worlds", "run_class", "imp_max_p", "velocity_limit_rad_s", "impulse_caps_nms",
        "gamma", "lambda", "normalize_advantage_per_mini_batch", "reward_term_names",
        "reward_term_weights", "impact_reward_runtime", "runtime_identity",
        "source_manifest_sha256", "action_type", "speed_mode", "speed_bounds_mps",
        "controller_identity", "action_dim", "action_term_dims", "action_terms",
    )
    for field in input_fields:
        if baseline[field] != target[field]:
            raise ValueError(f"dose intervention input mismatch in {field}")
    return {
        "seed": baseline["seed"],
        "run_index": baseline["run_index"],
        "dose_pair": [.5, .75],
        "matched_initial_conditions": True,
        "same_checkpoint_runtime_source_rng_and_first_action": True,
        "downstream_trajectory_differences_are_outcomes": True,
    }


def validate_paired_rollout_manifests(manifests: list[dict]) -> list[dict]:
    """Validate every artifact before proving each frozen .5/.75 dose pair."""
    pairs: dict[tuple[int, int], dict[float, dict]] = {}
    for manifest in manifests:
        validate_rollout_manifest(manifest)
        key = (manifest["seed"], manifest["run_index"])
        dose = manifest["max_p"]
        if dose in pairs.setdefault(key, {}):
            raise ValueError("paired rollout manifests must contain one unique .5 and .75 result per seed")
        pairs[key][dose] = manifest
    if not pairs or any(set(arms) != set(DOSES) for arms in pairs.values()):
        raise ValueError("each paired seed requires both .5 and .75 audit results")
    parity_fields = (
        "expected_checkpoint_sha256", "checkpoint_sha256", "runner_checkpoint_iteration",
        "actor_critic_parameter_sha256", "normalizer_buffers_before_sha256",
        "reset_hashes_sha256", "initial_route_signs", "initial_rng_sha256",
        "baseline_contract_sha256", "first_action_sha256", "action_rollout_sha256",
        "worlds", "run_class", "imp_max_p", "velocity_limit_rad_s", "impulse_caps_nms",
        "gamma", "lambda", "normalize_advantage_per_mini_batch",
        "action_type", "speed_mode", "speed_bounds_mps", "controller_identity",
        "impact_reward_runtime", "episode_reset", "runtime_identity",
        "source_manifest_sha256", "rollout_tensors_sha256",
        "contact_trace_tensors_sha256",
    )
    reports = []
    for (seed, run_index), arms in sorted(pairs.items()):
        baseline, target = arms[.5], arms[.75]
        for field in parity_fields:
            if baseline[field] != target[field]:
                raise ValueError(f"paired .5/.75 audit mismatch in {field}")
        if not baseline["impact_payout_contact_linkage_observed"] or not target[
            "impact_payout_contact_linkage_observed"
        ]:
            raise ValueError("paired audit has no positive impact payout linked to prior same-episode contact")
        reports.append({
            "seed": seed,
            "run_index": run_index,
            "paired": True,
            "same_frozen_policy_and_initialization": True,
            "same_reset_routes_rng_and_actions": True,
            "only_velocity_max_p_differs_in_impact_contract": True,
            "baseline_payout_linkage": baseline["impact_payout_linkage_status"],
            "target_payout_linkage": target["impact_payout_linkage_status"],
        })
    return reports
