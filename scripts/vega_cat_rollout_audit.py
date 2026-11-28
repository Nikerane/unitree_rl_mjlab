"""One-rollout, no-optimizer-update audit of velocity CaT credit on the real CatPPO path."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
from pathlib import Path
import re
import subprocess
from functools import partial

import torch

from scripts.cat_rollout_audit_schema import (
    DOSES,
    EXPECTED_GAMMA,
    EXPECTED_CAPS,
    EXPECTED_LAMBDA,
    EXPECTED_NORMALIZE_ADVANTAGE_PER_MINI_BATCH,
    EXPECTED_VELOCITY_LIMIT,
    NUM_STEPS,
    NUM_WORLDS,
    EXPECTED_CONTROL_DT_S,
    EXPECTED_IMPACT_REWARD_CALLABLE,
    EXPECTED_IMPACT_REWARD_I_REF,
    EXPECTED_IMPACT_REWARD_WEIGHT,
    contract_hash_without_velocity_dose,
    expected_stored_reward,
    payout_episode_evidence,
    reconstruct_cat_returns,
    run_spec,
    tensor_sha256,
    validate_episode_reset_alignment,
    validate_native_done_agreement,
    validate_paired_rollout_manifests,
    validate_rollout_manifest,
)


TASK = "Unitree-Z1-Hammer-Quintic-ThreeStarts-ImpactSpeed"
BOUNDS = (1.5, 2.2)
SPEED_COST = .8493676
def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def reward_credit_snapshot(env, cat_r_pos_key: str) -> dict:
    """Return dt-scaled weighted reward-term payouts and the CaT positive sum."""
    manager = env.reward_manager
    names = list(manager.active_terms)
    values = manager._step_reward
    term_cfgs = manager._term_cfgs
    if values.ndim != 2 or values.shape != (env.num_envs, len(names)):
        raise ValueError("reward manager term buffer does not match its worlds and active terms")
    if len(term_cfgs) != len(names):
        raise ValueError("reward manager term configuration does not match its active terms")
    if not getattr(manager, "_scale_by_dt", False):
        raise ValueError("CatPPO reward audit requires dt-scaled reward-manager payouts")
    positive = env.extras.get(cat_r_pos_key)
    if not isinstance(positive, torch.Tensor) or positive.shape != (env.num_envs,):
        raise ValueError("CatSoftHook did not provide one dt-scaled positive reward per world")
    if not isinstance(manager._reward_buf, torch.Tensor) or manager._reward_buf.shape != (env.num_envs,):
        raise ValueError("reward manager did not expose its current per-world reward")
    payouts = values * float(env.step_dt)
    weights = torch.as_tensor(
        [term.weight for term in term_cfgs], device=values.device, dtype=values.dtype,
    )
    expected_positive = payouts[:, weights >= 0].sum(dim=1)
    returned = manager._reward_buf.detach()
    expected_total = payouts.sum(dim=1)
    if not bool(torch.isfinite(payouts).all() and torch.isfinite(positive).all()
                and torch.isfinite(returned).all()):
        raise ValueError("reward-manager or CaT reward channels contain nonfinite values")
    if not torch.allclose(returned, expected_total, rtol=1e-5, atol=1e-6):
        raise ValueError("reward-manager total disagrees with the named reward-term payouts")
    if not torch.allclose(positive, expected_positive, rtol=1e-5, atol=1e-6):
        raise ValueError("cat_r_pos disagrees with positive reward-term payouts")
    return {
        "reward_term_names": names,
        "reward_terms_dt": payouts.detach().clone(),
        "cat_r_pos_dt": positive.detach().clone(),
        "environment_reward": returned.detach().clone(),
    }


def impact_reward_runtime_contract(env, term_index: int) -> dict:
    """Capture the instantiated reward callable and its effective runtime parameters."""
    manager = env.reward_manager
    if not 0 <= term_index < len(manager._term_cfgs):
        raise ValueError("impact reward term index is outside the active reward manager")
    term_cfg = manager._term_cfgs[term_index]
    params = term_cfg.params
    if "i_ref" not in params or "saturate" not in params:
        raise ValueError("delivered-impact reward is missing i_ref or saturate")
    term = term_cfg.func
    term_type = type(term)
    return {
        "callable": f"{term_type.__module__}.{term_type.__qualname__}",
        "i_ref": float(params["i_ref"]),
        "saturate": params["saturate"],
        "weight": float(term_cfg.weight),
        "control_dt_s": float(env.step_dt),
    }


def _nvidia_smi(command: list[str]) -> str:
    result = subprocess.run(
        command, check=True, capture_output=True, text=True, timeout=15,
    )
    return result.stdout


def _canonical_pci_bus_id(value: str) -> str:
    match = re.fullmatch(r"([0-9a-fA-F]+):([0-9a-fA-F]{2}):([0-9a-fA-F]{2})(?:\.([0-7]))?",
                         value.strip())
    if not match:
        raise ValueError(f"CUDA returned an invalid PCI bus ID: {value!r}")
    domain, bus, device, _function = match.groups()
    return f"{int(domain, 16):04x}:{bus.lower()}:{device.lower()}"


def _cuda_pci_bus_id(properties) -> str:
    bus = properties.pci_bus_id
    if isinstance(bus, str) and ":" in bus:
        return _canonical_pci_bus_id(bus)
    return (f"{int(properties.pci_domain_id):04x}:"
            f"{int(bus):02x}:{int(properties.pci_device_id):02x}")


def _physical_gpu_uuid(cuda_device_uuid: str, cuda_pci_bus_id: str) -> tuple[str, str, str]:
    rows = list(csv.reader(_nvidia_smi([
        "nvidia-smi", "--query-gpu=uuid,pci.bus_id,name,driver_version",
        "--format=csv,noheader,nounits",
    ]).splitlines(), skipinitialspace=True))
    devices = [tuple(value.strip() for value in row) for row in rows if len(row) == 4]
    if not devices:
        raise RuntimeError("nvidia-smi did not report an allocated physical GPU")
    matching = [row for row in devices if row[0].lower() == cuda_device_uuid.lower()]
    if not matching:
        wanted_bus_id = _canonical_pci_bus_id(cuda_pci_bus_id)
        matching = [row for row in devices
                    if _canonical_pci_bus_id(row[1]) == wanted_bus_id]
    if not matching:
        raise RuntimeError(
            f"cannot map CUDA UUID {cuda_device_uuid!r} / PCI bus ID "
            f"{cuda_pci_bus_id!r} to an nvidia-smi physical GPU"
        )
    uuid, _, name, driver = matching[0]
    return uuid, name, driver


def runtime_identity(device="cuda:0") -> dict:
    """Record the assigned physical GPU and software/runtime identity for pairing."""
    torch.cuda.set_device(device)
    cuda_device_index = int(torch.cuda.current_device())
    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    visible_tokens = [token.strip() for token in visible_devices.split(",") if token.strip()]
    visible_token = (visible_tokens[cuda_device_index] if visible_tokens
                     and cuda_device_index < len(visible_tokens) else "")
    properties = torch.cuda.get_device_properties(cuda_device_index)
    cuda_pci_bus_id = _cuda_pci_bus_id(properties)
    cuda_device_uuid = str(properties.uuid)
    gpu_uuid, gpu_name, driver_version = _physical_gpu_uuid(
        cuda_device_uuid, cuda_pci_bus_id,
    )
    return {
        "node": platform.node(),
        "gpu_uuid": gpu_uuid,
        "gpu_name": gpu_name,
        "cuda_device_index": cuda_device_index,
        "cuda_visible_device": visible_token or "unset",
        "cuda_device_uuid": cuda_device_uuid,
        "cuda_pci_bus_id": cuda_pci_bus_id,
        "cuda_device_order": os.environ.get("CUDA_DEVICE_ORDER", "unset"),
        "driver_version": driver_version,
        "torch_version": str(torch.__version__),
        "cuda_runtime_version": str(torch.version.cuda or "unavailable"),
        "python_version": platform.python_version(),
        "mujoco_version": importlib.metadata.version("mujoco"),
        "warp_version": importlib.metadata.version("warp-lang"),
        "torch_deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "torch_cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "torch_cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "torch_matmul_fp32_precision": str(torch.backends.cuda.matmul.fp32_precision),
    }


def apply_velocity_dose_override(env, target_max_p: float, *, checkpoint_max_p: float = .5) -> dict:
    """Apply the audit-only velocity dose after the original checkpoint was strictly loaded."""
    if target_max_p not in DOSES or checkpoint_max_p != .5:
        raise ValueError("audit dose override must target .5/.75 from the reviewed .5 checkpoint")
    cfg = env.cfg.metrics["cat_soft"]
    hook = next(term.func for name, term in zip(
        env.metrics_manager.active_terms, env.metrics_manager._term_cfgs,
    ) if name == "cat_soft")
    if hook._max_p != checkpoint_max_p or cfg.params["max_p"] != checkpoint_max_p:
        raise ValueError("strictly loaded checkpoint must retain its original .5 velocity dose")
    if target_max_p != checkpoint_max_p:
        hook._max_p = target_max_p
        cfg.params["max_p"] = target_max_p
    if hook._max_p != target_max_p or cfg.params["max_p"] != target_max_p:
        raise RuntimeError("audit-only velocity dose override did not reach both runtime and config")
    return {
        "checkpoint_contract_max_p": checkpoint_max_p,
        "runtime_override_max_p": target_max_p,
        "override_applied": target_max_p != checkpoint_max_p,
    }


def _reset_hashes(env, obs) -> list[str]:
    from scripts.evaluate_impact_speed import _digest

    robot = env.scene["robot"].data
    nail = env.scene["nail_block"].data
    return [
        _digest(robot.joint_pos[i], robot.joint_vel[i], nail.joint_pos[i],
                nail.joint_vel[i], obs["actor"][i], obs["critic"][i])
        for i in range(env.num_envs)
    ]


def _parameter_hash(algorithm) -> str:
    parameters = [
        value for _, value in sorted(algorithm.actor.named_parameters())
    ] + [value for _, value in sorted(algorithm.critic.named_parameters())]
    return tensor_sha256(*parameters)


def _buffer_hash(algorithm) -> str:
    buffers = [value for module in (algorithm.actor, algorithm.critic)
               for _, value in sorted(module.named_buffers())]
    return tensor_sha256(*buffers)


def _audit_reader(env, cat_r_pos_key: str):
    from scripts.impact_speed_observer import physical_snapshot

    snapshot = physical_snapshot(env, include_cat_dose_audit=True)
    credit = reward_credit_snapshot(env, cat_r_pos_key)
    snapshot["reward_terms_dt"] = credit["reward_terms_dt"]
    snapshot["cat_r_pos_dt"] = credit["cat_r_pos_dt"]
    snapshot["environment_reward"] = credit["environment_reward"]
    return snapshot


def run_audit(
    index: int,
    training_campaign: Path,
    output: Path,
    *,
    device="cuda:0",
    num_worlds: int = NUM_WORLDS,
) -> dict:
    """Collect and store one real CatPPO rollout without invoking optimizer.update()."""
    if isinstance(num_worlds, bool) or not isinstance(num_worlds, int) or num_worlds not in (96, NUM_WORLDS):
        raise ValueError("num_worlds must select the reviewed 96- or 384-world profile")
    spec = run_spec(index)
    training_campaign, output = Path(training_campaign), Path(output)
    checkpoint = (training_campaign / "runs" / f"run-{spec['run_index']}"
                  / "train" / "model_49.pt")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"frozen policy checkpoint is missing: {checkpoint}")
    checkpoint_hash = file_sha256(checkpoint)
    if checkpoint_hash != spec["expected_checkpoint_sha256"]:
        raise ValueError("frozen policy checkpoint SHA-256 differs from the reviewed three-route run")
    output.mkdir(parents=True, exist_ok=False)

    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
    from mjlab.utils.torch import configure_torch_backends
    import src.tasks  # noqa: F401
    from scripts.contact_trace import ContactTrace
    from scripts.impact_speed_observer import PreResetSnapshot
    from src.tasks.hammer.mdp.strike_evaluation import (
        MeasurementProtocol, configure_strike_evaluation,
    )
    from src.tasks.hammer.rl.impact_speed_contract import build_impact_speed_metadata
    from src.tasks.hammer.rl.impact_speed_wrapper import (
        configure_impact_speed_controller, configure_impact_speed_experiment,
        install_impact_speed_controller, wrap_impact_speed_env,
    )
    from src.tasks.hammer.cat.keys import CAT_DELTA_KEY, CAT_R_POS_KEY

    configure_torch_backends()
    torch.manual_seed(spec["seed"])
    torch.cuda.manual_seed_all(spec["seed"])
    env_cfg = load_env_cfg(TASK, play=False)
    agent_cfg = load_rl_cfg(TASK)
    configure_impact_speed_experiment(
        env_cfg, bounds=BOUNDS, cost=SPEED_COST, mode="policy",
    )
    configure_impact_speed_controller(env_cfg, sampled_pd500=True, gain_mode="variable")
    configure_strike_evaluation(env_cfg)
    env_cfg.scene.num_envs = num_worlds
    env_cfg.seed = spec["seed"]
    if (agent_cfg.algorithm.gamma != EXPECTED_GAMMA
            or agent_cfg.algorithm.lam != EXPECTED_LAMBDA
            or getattr(agent_cfg.algorithm, "normalize_advantage_per_mini_batch", False)
            is not EXPECTED_NORMALIZE_ADVANTAGE_PER_MINI_BATCH):
        raise ValueError("reviewed CatPPO return hyperparameters changed")
    # The checkpoint contract is still the trained .5 dose at strict-load time.
    env_cfg.metrics["cat_soft"].params["max_p"] = .5
    agent_cfg.seed = spec["seed"]
    if agent_cfg.num_steps_per_env != NUM_STEPS:
        raise ValueError("reviewed training rollout length changed from 24 steps per environment")
    if agent_cfg.algorithm.class_name != "src.tasks.hammer.rl.cat_ppo:CatPPO":
        raise ValueError("three-route policy no longer selects CatPPO")

    env = ManagerBasedRlEnv(env_cfg, device=device)
    wrapped = None
    try:
        install_impact_speed_controller(env, sampled_pd500=True, gain_mode="variable")
        wrapped = wrap_impact_speed_env(env, clip_actions=agent_cfg.clip_actions)
        runner_cls = load_runner_cls(TASK)
        if runner_cls is None:
            raise ValueError("three-route impact-speed task has no registered runner")
        runner = runner_cls(wrapped, asdict(agent_cfg), device=device)
        runner.load(str(checkpoint), strict=True, map_location=device)
        algorithm = runner.alg
        if algorithm.__class__.__name__ != "CatPPO":
            raise ValueError("loaded runner algorithm is not CatPPO")
        dose_override = apply_velocity_dose_override(
            env, spec["max_p"], checkpoint_max_p=.5,
        )
        storage = algorithm.storage
        if storage.step != 0 or storage.num_transitions_per_env != NUM_STEPS:
            raise ValueError("CatPPO storage does not begin as an empty 24-step rollout")

        contract = build_impact_speed_metadata(env, wrapped.clip_actions)
        cat = contract["safety"]["cat_soft"]
        if (cat["imp_limit"] != EXPECTED_CAPS or cat["limit"] != EXPECTED_VELOCITY_LIMIT
                or cat["imp_max_p"] != .2 or cat["max_p"] != spec["max_p"]
                or cat["use_vel"] is not True or cat["use_impulse"] is not True):
            raise ValueError("live CaT/physical limit contract differs from the proposed single-dose change")
        if contract["action_type"] != "joint_position_variable_impedance_sampled_pd":
            raise ValueError("learned joint-impedance action contract changed")
        if contract["speed_mode"] != "policy" or contract["speed_bounds_mps"] != list(BOUNDS):
            raise ValueError("autonomous terminal-speed selection contract changed")

        reward_term_names = list(env.reward_manager.active_terms)
        if "delivered_impulse" not in reward_term_names:
            raise ValueError("task has no designated delivered_impulse reward term")
        impact_reward_index = reward_term_names.index("delivered_impulse")
        if env.reward_manager._term_cfgs[impact_reward_index].weight <= 0:
            raise ValueError("delivered_impulse must remain a positive-weight impact reward")
        impact_reward_runtime = impact_reward_runtime_contract(env, impact_reward_index)
        if impact_reward_runtime != {
            "callable": EXPECTED_IMPACT_REWARD_CALLABLE,
            "i_ref": EXPECTED_IMPACT_REWARD_I_REF,
            "saturate": False,
            "weight": EXPECTED_IMPACT_REWARD_WEIGHT,
            "control_dt_s": EXPECTED_CONTROL_DT_S,
        }:
            raise ValueError("live delivered-impact reward contract differs from the reviewed one-shot reward")

        source_manifest = os.environ.get("Z1_AUDIT_SOURCE_MANIFEST")
        if not source_manifest or not Path(source_manifest).is_file():
            raise ValueError("Z1_AUDIT_SOURCE_MANIFEST must identify the verified source.sha256 file")
        source_manifest_sha256 = file_sha256(Path(source_manifest))
        runtime = runtime_identity(device)

        obs, _ = wrapped.reset()
        obs = obs.to(device)
        reset_hashes = _reset_hashes(env, obs)
        route_signs = env._strike_reference.route_signs().detach().cpu().tolist()
        parameter_hash_before = _parameter_hash(algorithm)
        buffer_hash_before = _buffer_hash(algorithm)
        # Identical seed-controlled action draws are attempted in both dose arms. Environment
        # reset hashes and the captured actions provide evidence; do not assume later pairing.
        torch.manual_seed(10_000 + spec["seed"])
        torch.cuda.manual_seed_all(10_000 + spec["seed"])
        rng_state = [torch.get_rng_state()]
        if torch.cuda.is_available():
            rng_state.extend(torch.cuda.get_rng_state_all())
        initial_rng_sha256 = tensor_sha256(*rng_state)
        algorithm.train_mode()

        step_evidence = []
        current_episode = torch.zeros(num_worlds, dtype=torch.long, device=device)
        current_episode_step = torch.zeros_like(current_episode)
        scaling_matches = True
        trace = ContactTrace(env)
        audit_reader = partial(_audit_reader, cat_r_pos_key=CAT_R_POS_KEY)
        with (torch.inference_mode(), trace, PreResetSnapshot(env, reader=audit_reader) as capture,
              MeasurementProtocol(env, "native")):
            for step in range(NUM_STEPS):
                action = algorithm.act(obs)
                value = algorithm.transition.values.detach().clone()
                next_obs, reward, done, extras = wrapped.step(action.to(env.device))
                next_obs, reward, done = next_obs.to(device), reward.to(device), done.to(device)
                done_vector = done.reshape(-1).bool()
                trace.finish_step(done_vector, capture.latest_evaluation)
                delta = extras.get(CAT_DELTA_KEY)
                r_pos = extras.get(CAT_R_POS_KEY)
                physical = capture.latest
                if (delta is None or r_pos is None or physical is None
                        or "reward_terms_dt" not in physical):
                    raise ValueError("CatPPO audit missed a transition reward/constraint snapshot")
                delta = delta.detach().clone()
                r_pos = r_pos.detach().clone()
                if not torch.allclose(delta, physical["cat_delta"], rtol=0., atol=1e-7):
                    raise ValueError("the CatPPO extras discount differs from the evaluator snapshot")
                if not torch.allclose(r_pos, physical["cat_r_pos_dt"], rtol=0., atol=1e-7):
                    raise ValueError("the CatPPO extras positive reward differs from the measured payout")
                if not torch.allclose(reward.reshape(-1), physical["environment_reward"].reshape(-1),
                                      rtol=1e-5, atol=1e-6):
                    raise ValueError("returned environment reward differs from pre-reset reward channels")
                timeout = extras.get("time_outs", torch.zeros_like(done)).to(device).clone()
                expected = expected_stored_reward(
                    reward, delta, r_pos, value, timeout, gamma=algorithm.gamma,
                )
                step_evidence.append({
                    "environment_rewards": reward.detach().cpu().reshape(num_worlds).clone(),
                    "cat_delta": delta.detach().cpu().reshape(num_worlds).clone(),
                    "cat_r_pos_dt": r_pos.detach().cpu().reshape(num_worlds).clone(),
                    "timeouts": timeout.detach().cpu().reshape(num_worlds).clone(),
                    "reward_terms_dt": physical["reward_terms_dt"].detach().cpu().clone(),
                    "path_error_m": physical["path_error_m"].detach().cpu().clone(),
                    "geometric_path_error_m": physical["geometric_path_error_m"].detach().cpu().clone(),
                    "joint_target_error_rad": physical["joint_target_error_rad"].detach().cpu().clone(),
                    "route_sign": physical["route_sign"].detach().cpu().clone(),
                    "contact_started": physical["started"].detach().cpu().clone(),
                    "selected_terminal_speed_mps": physical["desired_speed_mps"].detach().cpu().clone(),
                    "episode_index": current_episode.detach().cpu().clone(),
                    "episode_control_step": current_episode_step.detach().cpu().clone(),
                    "native_dones": done_vector.detach().cpu().clone(),
                    "first_episode_mask": (current_episode == 0).detach().cpu().clone(),
                    "cat_velocity_margin_per_joint": physical[
                        "cat_velocity_margin_per_joint"
                    ].detach().cpu().clone(),
                    "cat_velocity_normalizer_per_joint": physical[
                        "cat_velocity_normalizer_per_joint"
                    ].detach().cpu().clone(),
                    "delta_velocity_per_joint": physical["delta_velocity_per_joint"].detach().cpu().clone(),
                    "delta_impulse_per_joint": physical["delta_impulse_per_joint"].detach().cpu().clone(),
                    "cat_winner_constraint": physical["cat_winner_constraint"].detach().cpu().clone(),
                    "cat_winner_joint": physical["cat_winner_joint"].detach().cpu().clone(),
                })
                algorithm.process_env_step(next_obs, reward, done, extras)
                stored = storage.rewards[step].detach().clone()
                soft = storage.soft_dones[step].detach().clone()
                if (not torch.allclose(stored.reshape(-1), expected, rtol=1e-5, atol=1e-6)
                        or not torch.allclose(soft.reshape(-1), delta.reshape(-1), rtol=0., atol=1e-7)):
                    scaling_matches = False
                obs = next_obs
                current_episode_step += 1
                current_episode += done_vector.long()
                current_episode_step = torch.where(done_vector, 0, current_episode_step)

            if storage.step != NUM_STEPS:
                raise ValueError("CatPPO failed to collect the complete rollout")
            final_bootstrap = []
            capture_bootstrap = algorithm.critic.register_forward_hook(
                lambda _module, _inputs, output: final_bootstrap.append(output.detach().clone())
            )
            try:
                algorithm.compute_returns(obs)
            finally:
                capture_bootstrap.remove()
            if len(final_bootstrap) != 1:
                raise ValueError("CatPPO return computation did not expose exactly one final bootstrap")
            final_bootstrap = final_bootstrap[0]

        parameter_hash_after = _parameter_hash(algorithm)
        buffer_hash_after = _buffer_hash(algorithm)
        returns = storage.returns[:NUM_STEPS].detach().cpu().clone()
        advantages = storage.advantages[:NUM_STEPS].detach().cpu().clone()
        reconstructed_returns, reconstructed_advantages = reconstruct_cat_returns(
            storage.rewards[:NUM_STEPS].detach().cpu().clone(),
            storage.values[:NUM_STEPS].detach().cpu().clone(),
            storage.soft_dones[:NUM_STEPS].detach().cpu().clone(),
            storage.dones[:NUM_STEPS].detach().cpu().clone(),
            final_bootstrap.detach().cpu().clone(),
            gamma=algorithm.gamma,
            lam=algorithm.lam,
            normalize_advantage_per_mini_batch=algorithm.normalize_advantage_per_mini_batch,
        )
        returns_reconstruction_matches = (
            torch.allclose(returns, reconstructed_returns, rtol=1e-5, atol=1e-6)
            and torch.allclose(advantages, reconstructed_advantages, rtol=1e-5, atol=1e-6)
        )
        if parameter_hash_before != parameter_hash_after:
            raise ValueError("neural actor/critic parameters changed during the no-update audit")
        if not scaling_matches:
            raise ValueError("CatPPO's actual rollout storage disagrees with the reward audit equation")
        def stack_evidence(name):
            return torch.stack([row[name] for row in step_evidence])

        rollout_tensors = {
            "actions": storage.actions[:NUM_STEPS].detach().cpu().clone(),
            "environment_rewards": stack_evidence("environment_rewards"),
            "cat_delta": stack_evidence("cat_delta"),
            "cat_r_pos_dt": stack_evidence("cat_r_pos_dt"),
            "values": storage.values[:NUM_STEPS].detach().cpu().clone(),
            "timeouts": stack_evidence("timeouts"),
            "native_dones": stack_evidence("native_dones"),
            "hard_dones": storage.dones[:NUM_STEPS].detach().cpu().clone(),
            "stored_rewards": storage.rewards[:NUM_STEPS].detach().cpu().clone(),
            "soft_dones": storage.soft_dones[:NUM_STEPS].detach().cpu().clone(),
            "reward_terms_dt": stack_evidence("reward_terms_dt"),
            "path_error_m": stack_evidence("path_error_m"),
            "policy_reference_error_m": stack_evidence("path_error_m"),
            "geometric_path_error_m": stack_evidence("geometric_path_error_m"),
            "joint_target_error_rad": stack_evidence("joint_target_error_rad"),
            "route_sign": stack_evidence("route_sign"),
            "contact_started": stack_evidence("contact_started"),
            "selected_terminal_speed_mps": stack_evidence("selected_terminal_speed_mps"),
            "episode_index": stack_evidence("episode_index"),
            "episode_control_step": stack_evidence("episode_control_step"),
            "first_episode_mask": stack_evidence("first_episode_mask"),
            "cat_velocity_margin_per_joint": stack_evidence("cat_velocity_margin_per_joint"),
            "cat_velocity_normalizer_per_joint": stack_evidence("cat_velocity_normalizer_per_joint"),
            "delta_velocity_per_joint": stack_evidence("delta_velocity_per_joint"),
            "delta_impulse_per_joint": stack_evidence("delta_impulse_per_joint"),
            "cat_winner_constraint": stack_evidence("cat_winner_constraint"),
            "cat_winner_joint": stack_evidence("cat_winner_joint"),
            "impact_payout_dt": stack_evidence("reward_terms_dt")[:, :, impact_reward_index],
            "final_bootstrap_values": final_bootstrap.detach().cpu().clone(),
            "returns": returns,
            "advantages": advantages,
        }
        if not all(bool(torch.isfinite(value).all()) for value in rollout_tensors.values()
                   if torch.is_floating_point(value)):
            raise ValueError("no-update CatPPO rollout contains nonfinite data")
        native_done_storage_matches = validate_native_done_agreement(
            rollout_tensors["native_dones"], rollout_tensors["hard_dones"],
        )
        native_dones_canonical = rollout_tensors["native_dones"].reshape(
            NUM_STEPS, num_worlds,
        ).bool()
        storage_dones_canonical = rollout_tensors["hard_dones"].reshape(
            NUM_STEPS, num_worlds,
        ).bool()
        episode_reset_alignment = validate_episode_reset_alignment(
            rollout_tensors["episode_index"], rollout_tensors["native_dones"],
            rollout_tensors["timeouts"],
        )
        episode_reset = {
            **episode_reset_alignment,
            "episode_segments_observed": sum(
                int(torch.unique(rollout_tensors["episode_index"][:, world]).numel())
                for world in range(num_worlds)
            ),
            "episode_index_sha256": tensor_sha256(rollout_tensors["episode_index"]),
            "native_dones_sha256": tensor_sha256(native_dones_canonical),
            "storage_dones_sha256": tensor_sha256(storage_dones_canonical),
        }
        rollout_tensors_sha256 = tensor_sha256(*(
            rollout_tensors[key] for key in sorted(rollout_tensors)
        ))
        contact_trace_tensors = trace.tensors()
        contact_trace_tensors_sha256 = tensor_sha256(*(
            contact_trace_tensors[key] for key in sorted(contact_trace_tensors)
        ))
        torch.save(rollout_tensors, output / "rollout.pt")
        trace.save(output / "contact-trace")
        payout_events = payout_episode_evidence(
            rollout_tensors["impact_payout_dt"],
            rollout_tensors["episode_index"],
            rollout_tensors["contact_started"],
            rollout_tensors["route_sign"],
            rollout_tensors["cat_delta"],
        )
        impact_payout_observed = bool((rollout_tensors["impact_payout_dt"] > 0).any())
        impact_payout_count = int((rollout_tensors["impact_payout_dt"] > 0).sum())
        impact_payout_contact_linkage_observed = bool(
            payout_events and all(event["all_payouts_follow_accepted_contact"] for event in payout_events)
        )
        if impact_payout_contact_linkage_observed:
            impact_payout_linkage_status = "observed"
        elif impact_payout_observed:
            impact_payout_linkage_status = "inconsistent_positive_payout_without_prior_contact"
        else:
            impact_payout_linkage_status = "unresolved_no_positive_payout_in_rollout"
        manifest = {
            "schema_version": "cat_rollout_audit_v1",
            **spec,
            "status": "completed",
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": checkpoint_hash,
            "task": TASK,
            "worlds": num_worlds,
            "num_steps_per_env": NUM_STEPS,
            "storage_steps": int(storage.step),
            "transitions_collected": num_worlds * NUM_STEPS,
            "run_class": "six_slot_diagnostic" if num_worlds == NUM_WORLDS else "bounded_qualification",
            "training_updates": 0,
            "optimizer_update_called": False,
            "runner_checkpoint_iteration": runner.current_learning_iteration,
            "algorithm": "CatPPO.process_env_step + CatPPO.compute_returns; update() not called",
            "termination_protocol": "native; success, timeout, reward, and reset semantics unchanged",
            "native_termination_preserved": True,
            "measurement_semantics": "credit rollout only; common-window safety comes from a separate frozen-policy evaluation",
            "gamma": float(algorithm.gamma),
            "lambda": float(algorithm.lam),
            "normalize_advantage_per_mini_batch": bool(algorithm.normalize_advantage_per_mini_batch),
            "reward_term_names": reward_term_names,
            "reward_term_weights": [float(term.weight) for term in env.reward_manager._term_cfgs],
            "cat_positive_reward_semantics": "dt-scaled sum of reward terms with nonnegative configured weights; checked against named manager payouts",
            "impact_reward_term": "delivered_impulse",
            "impact_reward_weight": float(env.reward_manager._term_cfgs[impact_reward_index].weight),
            "impact_payout_observed": impact_payout_observed,
            "impact_payout_positive_step_count": impact_payout_count,
            "impact_payout_contact_linkage_observed": impact_payout_contact_linkage_observed,
            "impact_payout_linkage_status": impact_payout_linkage_status,
            "impact_payout_events": payout_events,
            "impact_reward_runtime": impact_reward_runtime,
            "episode_reset": episode_reset,
            "runtime_identity": runtime,
            "source_manifest_sha256": source_manifest_sha256,
            "rollout_tensors_sha256": rollout_tensors_sha256,
            "contact_trace_tensors_sha256": contact_trace_tensors_sha256,
            "native_done_storage_matches": native_done_storage_matches,
            "impact_reward_terms_observed": [
                name for name in reward_term_names
                if "impulse" in name.lower() or "impact" in name.lower()
            ],
            "stored_reward_matches_reconstruction": scaling_matches,
            "cat_channels_match_term_payouts": True,
            "returns_reconstruction_matches": bool(returns_reconstruction_matches),
            "returns_finite": bool(torch.isfinite(returns).all() and torch.isfinite(advantages).all()),
            "actor_critic_parameters_unchanged": parameter_hash_before == parameter_hash_after,
            "actor_critic_parameter_sha256": parameter_hash_before,
            "initial_rng_sha256": initial_rng_sha256,
            "normalizer_buffers_before_sha256": buffer_hash_before,
            "normalizer_buffers_after_sha256": buffer_hash_after,
            "normalizer_buffers_changed_during_collection": buffer_hash_before != buffer_hash_after,
            "frozen_state_semantics": "actor/critic parameters unchanged; training-mode observation-normalization buffers may update and are hashed before/after",
            "reset_hashes": reset_hashes,
            "reset_hashes_sha256": hashlib.sha256("".join(reset_hashes).encode()).hexdigest(),
            "initial_route_counts": {str(sign): route_signs.count(sign) for sign in (-1, 0, 1)},
            "initial_route_signs": route_signs,
            "first_action_sha256": tensor_sha256(rollout_tensors["actions"][0]),
            "action_rollout_sha256": tensor_sha256(rollout_tensors["actions"]),
            "contact_trace": "contact-trace/contact-trace.pt",
            "measurement_horizon": "one 24-step (0.48 s) PPO rollout; not a full-episode safety evaluation",
            "all_joint_limits_unchanged": (
                cat["imp_limit"] == EXPECTED_CAPS and cat["limit"] == EXPECTED_VELOCITY_LIMIT
            ),
            "imp_max_p": cat["imp_max_p"],
            "velocity_limit_rad_s": cat["limit"],
            "impulse_caps_nms": cat["imp_limit"],
            "action_type": contract["action_type"],
            "action_dim": contract["action_dim"],
            "action_term_dims": contract["action_term_dims"],
            "action_terms": contract["action_terms"],
            "speed_mode": contract["speed_mode"],
            "speed_bounds_mps": contract["speed_bounds_mps"],
            "controller_identity": contract["controller_identity"],
            "baseline_contract_sha256": contract_hash_without_velocity_dose(contract),
            "dose_override": dose_override,
            "path_error_semantics": "path_error_m/policy_reference_error_m use latched reference preview; geometric_path_error_m uses independent current-height geometry",
            "episode_attribution_semantics": "reward, CaT, and payout rows have episode_index and episode_control_step; contact-trace pairing must be restricted to first_episode_mask",
        }
        validate_rollout_manifest(manifest)
        (output / "completion.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n",
        )
        print("CAT_ROLLOUT_AUDIT_COMPLETED", json.dumps({
            key: manifest[key] for key in (
                "seed", "max_p", "transitions_collected", "training_updates",
                "stored_reward_matches_reconstruction", "returns_reconstruction_matches",
                "impact_payout_observed", "all_joint_limits_unchanged",
            )
        }), flush=True)
        return manifest
    finally:
        env.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True, type=int)
    parser.add_argument("--training-campaign", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-worlds", type=int, default=NUM_WORLDS)
    args = parser.parse_args(argv)
    manifest = run_audit(
        args.index, args.training_campaign, args.output,
        device=args.device, num_worlds=args.num_worlds,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
