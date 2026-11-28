"""Single-recording hammer-head position tracking with optional actor/critic preview."""

import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import random

import numpy as np
import torch

SOURCE_DT = 0.01
PREVIEW_S = (0.02, 0.04, 0.08, 0.16)
TRACKING_HORIZON = "through_inclusive_reference_step_regardless_of_contact"
LEGACY_IMPULSE_REFERENCE_NS = .1370849907398224
TIMED_METHODS = ("ppo", "n-p3o")


def configure_tracking_controller(cfg, *, gain_mode):
    """Use 2ms physics with the existing 500Hz PD and 50Hz policy."""
    from src.tasks.hammer.rl.impact_speed_wrapper import configure_impact_speed_controller

    configure_impact_speed_controller(
        cfg, sampled_pd500=True, gain_mode=gain_mode, physics_dt_s=.002)


def critic_payment_inputs(observation, *, enabled):
    """Four payment-context columns are excluded from the new critic input.

    Retain the native legacy recipe internally for its unchanged validation;
    historical checkpoints still receive all47 columns, new networks only43.
    """
    return observation if enabled else observation[:, :43]


def select_timed_method(requested, checkpoint=None):
    """New runs select a learner explicitly; evaluation honors saved identity."""
    if requested is not None and requested not in TIMED_METHODS:
        raise ValueError("Unknown timed policy method")
    if checkpoint is None:
        return requested or "ppo"
    objective = (checkpoint.get("infos") or {}).get("optimized_objective")
    if not isinstance(objective, dict):
        raise ValueError("Checkpoint lacks its timed tracking objective")
    saved = objective.get("constraint_method", "ppo")
    if (saved not in TIMED_METHODS or
            (saved == "n-p3o") != ("hammer_cmdp" in checkpoint)):
        raise ValueError("Timed checkpoint constraint method and learner state differ")
    if requested is not None and saved != requested:
        raise ValueError("The timed policy method must match the evaluated checkpoint")
    return saved


def reference_errors(points, frame, nail, head):
    """Read a batch of fractional source frames in the registered world frame."""
    frame = frame.clamp(0, len(points) - 1)
    lower = frame.long()
    upper = (lower + 1).clamp_max(len(points) - 1)
    target = torch.lerp(points[lower], points[upper], (frame - lower).unsqueeze(-1))
    return nail.unsqueeze(1) + target - head.unsqueeze(1)


def reference_exhausted(env, clip_steps):
    return env.episode_length_buf >= clip_steps


def configure_termination(cfg, clip_steps, mode):
    """Keep B's native contact+200ms/5s limits, or add the legacy clip cutoff."""
    from mjlab.managers.termination_manager import TerminationTermCfg
    from src.tasks.hammer.mdp.spline_horizon import horizon_window_complete

    if mode not in ("reference", "contact"):
        raise ValueError("Unknown termination mode")
    native = cfg.terminations["nail_driven"]
    assert native.func is horizon_window_complete and native.params == {"window_s": .2}
    assert native.time_out is False and cfg.episode_length_s == 5.
    cfg.terminations.pop("reference_exhausted", None)
    if mode == "reference":
        cfg.terminations["reference_exhausted"] = TerminationTermCfg(
            func=reference_exhausted, params={"clip_steps": clip_steps}, time_out=True)
        return clip_steps
    return math.ceil(cfg.episode_length_s / (cfg.decimation * cfg.sim.mujoco.timestep))


def recorded_time_phase(step, step_dt, duration, *, wrap=False):
    """Hold phase at clip completion; wrapping is for historical checkpoints."""
    if duration <= 0:
        raise ValueError("Recorded-time phase requires a positive duration")
    phase = step * step_dt / duration
    return torch.remainder(phase, 1.) if wrap else phase.clamp(0., 1.)


def reference_reward_cutoff(clip_steps, saved_objective):
    """New training uses the cutoff; checkpoint evaluation follows saved metadata."""
    if saved_objective is None or saved_objective.get("tracking_horizon") == TRACKING_HORIZON:
        return clip_steps
    return None


def tracking_reward(error, step_dt, coefficient, *, step, clip_steps):
    reward = 0.5 * step_dt * torch.exp(-coefficient * error.square().sum(-1))
    return reward if clip_steps is None else reward * (step <= clip_steps)


def resolve_impulse_config(
    *, shape=None, delay_ms=None, weight=None, beta=None, k=None, reference_ns=None,
    saved_objective=None,
):
    """Resolve the impulse recipe and preserve its representation on checkpoint replay."""
    if beta is not None:
        if not math.isfinite(beta) or beta <= 0:
            raise ValueError("Impulse beta must be finite and positive")
        if k is not None or reference_ns is not None:
            raise ValueError("Use --impulse-beta by itself in place of --impulse-k and --impulse-reference-ns")
        if shape == "none":
            raise ValueError("--impulse-beta requires an impulse reward")

    if saved_objective is not None:
        saved = saved_objective.get("impulse_reward")
        if saved is None:
            if shape not in (None, "none") or beta is not None:
                raise ValueError("Impulse objective must match the evaluated checkpoint")
            return None
        overrides = dict(shape=shape, delay_ms=delay_ms, weight=weight, k=k, reference_ns=reference_ns)
        if any(value is not None and value != saved.get(name) for name, value in overrides.items()):
            raise ValueError("Impulse objective must match the evaluated checkpoint")
        if beta is not None:
            saved_beta = saved["beta"] if "beta" in saved else saved["k"] / saved["reference_ns"]
            if not math.isclose(beta, saved_beta, rel_tol=1e-12):
                raise ValueError("Impulse beta must match the evaluated checkpoint")
        return dict(saved)

    if shape == "none":
        return None
    config = dict(shape=shape or "exponential",
                  delay_ms=50 if delay_ms is None else delay_ms,
                  weight=.5 if weight is None else weight)
    if beta is not None:
        return dict(config, beta=beta)
    return dict(config, k=1. if k is None else k,
                reference_ns=LEGACY_IMPULSE_REFERENCE_NS if reference_ns is None else reference_ns)


class TimedImpulseReward:
    """One measured J50 payment, with tracking through the inclusive clip endpoint."""

    def __init__(self, num_envs, device, *, shape, delay_ms, weight, beta=None, reference_ns=None, k=None):
        if shape not in ("exponential", "tanh") or delay_ms not in (50, 200):
            raise ValueError("Impulse requires exponential/tanh and 50/200ms payment")
        if beta is not None and (k is not None or reference_ns is not None):
            raise ValueError("Impulse beta and the legacy scale cannot be combined")
        scale_values = (beta,) if beta is not None else (reference_ns, k)
        if not all(x is not None and math.isfinite(x) and x > 0 for x in (*scale_values, weight)):
            raise ValueError("Impulse scale and weight must be finite and positive")
        self.shape, self.delay_ms = shape, delay_ms
        self.beta, self.reference_ns, self.k, self.weight = beta, reference_ns, k, weight
        self.paid = torch.zeros(num_envs, dtype=torch.bool, device=device)

    def reset(self, env_ids):
        self.paid[slice(None) if env_ids is None else env_ids] = False

    def __call__(self, env, error, *, clip_steps, coefficient):
        from src.tasks.hammer.mdp.spline_credit_deadline import elapsed_contact_ticks
        tracker = env._hammer_first_strike
        tracking = tracking_reward(error, env.step_dt, coefficient,
                                   step=env.episode_length_buf, clip_steps=clip_steps)
        due = (tracker.started & tracker.finalized & ~self.paid
               & (elapsed_contact_ticks(env) >= round(self.delay_ms / 1000 / env.physics_dt)))
        if self.beta is None:
            x = self.k * tracker.delivered / self.reference_ns
        else:
            x = self.beta * tracker.delivered
        shaped = -torch.expm1(-x) if self.shape == "exponential" else torch.tanh(x)
        impulse = torch.where(due, self.weight * shaped, torch.zeros_like(tracking))
        self.paid |= due
        return dict(reward=tracking + impulse, tracking_reward=tracking,
                    impulse_reward=impulse, impulse_due=due)


def main():
    import warp
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl.runner import MjlabOnPolicyRunner
    from rsl_rl.modules import EmpiricalNormalization
    from scripts.z1_safety_factorial import build_config
    from src.tasks.hammer.config.z1.position_action_mapping import (
        MAPPING_VERSIONS, MECHANICAL, METADATA_KEY, configure_position_action_mapping,
        live_position_action_mapping, select_position_action_mapping,
    )
    from src.tasks.hammer.mdp.human_reference import reference_spec
    from src.tasks.hammer.rl.impact_speed_wrapper import (
        configure_impact_speed_experiment,
        install_impact_speed_controller, wrap_impact_speed_env,
    )
    from tensordict import TensorDict
    from src.tasks.hammer.rl.impact_speed_policy import ImpactSpeedAgeModel
    from src.tasks.hammer.rl.reward_exploration038 import ExplorationActor038
    from src.tasks.hammer.rl.reward_exploration032 import RewardExplorationPPO
    from src.tasks.hammer.rl.spline_credit_critic import CreditEventCritic
    from src.tasks.hammer.rl.spline_exploration_pilot import PilotBaselineActor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", choices=("U20", "U22"), default=None)
    parser.add_argument("--study", choices=("pilot", "main"))
    parser.add_argument("--evaluation-role", choices=("test", "train-fit"))
    parser.add_argument("--arm", required=True, choices=("control", "preview"))
    parser.add_argument("--seed-index", required=True, type=int, choices=range(3))
    parser.add_argument("--coefficient", type=float, choices=(5., 10., 100., 200.), default=None)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--worlds", type=int, default=1024)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--evaluate", type=Path)
    parser.add_argument("--method", choices=TIMED_METHODS,
                        help="New training defaults to PPO; evaluation follows checkpoint metadata")
    parser.add_argument("--position-action-mapping", choices=MAPPING_VERSIONS,
                        help="New training defaults to the mechanical map; evaluation follows checkpoint metadata")
    parser.add_argument("--termination", choices=("contact", "reference"), default=None,
                        help="Training defaults to contact+200ms with a 5s cap; evaluation follows the checkpoint unless overridden")
    parser.add_argument("--recorded-phase", action=argparse.BooleanOptionalAction, default=None,
                        help="Enabled by default for training; evaluation follows checkpoint metadata")
    parser.add_argument("--impulse-shape", choices=("none", "exponential", "tanh"), default=None,
                        help="Use none for the tracking-only control; training defaults to exponential/50ms")
    parser.add_argument("--impulse-delay-ms", type=int, choices=(50, 200), default=None)
    parser.add_argument("--impulse-weight", type=float, default=None)
    parser.add_argument("--impulse-beta", type=float, default=None,
                        help="Direct impulse exponent coefficient in inverse newton-seconds")
    parser.add_argument("--impulse-k", type=float, default=None, help="Legacy dimensionless impulse coefficient")
    parser.add_argument("--impulse-reference-ns", type=float, default=None,
                        help="Legacy impulse reference in newton-seconds")
    args = parser.parse_args()
    study = args.study
    if study:
        from src.tasks.hammer.mdp.timed_reference_runtime import (
            MANIFEST_SHA256, ResetPreviews, bind_study_reference, load_study_bank, study_budget, validate_final_checkpoint,
        )
        budget = study_budget(study)
        if (args.reference or args.arm != "preview" or args.coefficient not in (None, 100.) or
                args.termination not in (None, "contact") or args.recorded_phase is False or
                args.impulse_shape not in (None, "none") or any(value is not None for value in (
                    args.impulse_delay_ms, args.impulse_weight, args.impulse_beta,
                    args.impulse_k, args.impulse_reference_ns)) or
                args.position_action_mapping not in (None, "z1_mechanical_midpoint_v1")):
            parser.error("study requires preview, bank-only references, mechanical mapping, phase, contact and tracking-only k=100")
        if bool(args.evaluate) != bool(args.evaluation_role):
            parser.error("study checkpoint evaluation requires an explicit --evaluation-role")
        if not args.evaluate and not args.smoke and args.worlds != 1024:
            parser.error("production study requires 1024 worlds")
        args.impulse_shape = "none"
    elif args.evaluation_role:
        parser.error("--evaluation-role requires --study")
    args.reference = args.reference or "U22"
    saved_objective = None
    preview = args.arm == "preview"
    credit_context = False  # Four critic-only payment inputs disabled for new training.
    phase_enabled = args.recorded_phase is not False
    phase_wrapped = False
    training_termination = args.termination or "contact"
    normalization = dict(method="empirical", eps=1e-2, scope="all_coordinates",
                         separate_actor_critic=True, update_timing="per_environment_step")
    # Historical evaluations retain their original observation preprocessing.
    saved = torch.load(args.evaluate, map_location="cpu", weights_only=False) if args.evaluate else None
    try:
        method = select_timed_method(args.method, saved)
    except ValueError as error:
        parser.error(str(error))
    if args.evaluate:
        saved_objective = saved["infos"]["optimized_objective"]
        if saved_objective.get("study") != study:
            parser.error("checkpoint study cohort does not match the selected CLI study")
        if study:
            training_run = saved["infos"]["training_run"]
            try:
                validate_final_checkpoint(study, training_run, saved["iter"], args.evaluation_role)
            except ValueError as error:
                parser.error(str(error))
            saved_timing = saved["infos"]["execution_timing"]
        if args.coefficient is None:
            args.coefficient = saved_objective["coefficient_per_m2"]
        credit_context = saved_objective.get("critic_payment_context", True)
        training_termination = saved_objective.get("termination", {}).get("mode", "reference")
        phase_enabled = "recorded_time_phase" in saved_objective
        phase_wrapped = saved_objective.get("recorded_time_phase", {}).get("encoding") == "deepmimic_wrapped_scalar"
        if args.recorded_phase is not None and args.recorded_phase != phase_enabled:
            parser.error("The recorded-phase option must match the evaluated checkpoint")
        normalization = saved_objective.get("observation_normalization")
        if normalization is not None:
            scope = "all_except_recorded_phase" if phase_enabled else "all_coordinates"
            expected = dict(method="empirical", eps=1e-2, scope=scope,
                            separate_actor_critic=True)
            assert normalization == expected or normalization == {
                **expected, "update_timing": "per_environment_step",
            }
        del saved
    try:
        mapping_version = select_position_action_mapping(saved_objective, args.position_action_mapping)
    except ValueError as error:
        parser.error(str(error))
    if args.coefficient is None:
        args.coefficient = 100.
    try:
        impulse_config = resolve_impulse_config(
            shape=args.impulse_shape, delay_ms=args.impulse_delay_ms, weight=args.impulse_weight,
            beta=args.impulse_beta, k=args.impulse_k, reference_ns=args.impulse_reference_ns,
            saved_objective=saved_objective)
    except ValueError as error:
        parser.error(str(error))
    termination = args.termination or training_termination
    if method == "n-p3o" and (
            args.reference != "U22" or termination != "contact" or mapping_version != MECHANICAL):
        parser.error("Timed N-P3O requires the U22 contact horizon and mechanical position actions")
    if impulse_config is not None and termination != "contact":
        parser.error("Impulse experiment requires contact+200ms termination")
    if phase_enabled:
        normalization["scope"] = "all_except_recorded_phase"
    updates = 1 if args.smoke else (budget["ppo_updates"] if study else 200)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    warp.config.use_precompiled_headers = False
    if os.environ.get("Z1_STUDY_CACHE"):
        warp.config.kernel_cache_dir = os.environ["Z1_STUDY_CACHE"]
    _, cfg = build_config("B", args.seed_index)
    critic_base_width = 47 if credit_context else 43
    if study:
        from src.tasks.hammer.mdp.timed_reference_metrics import TrainingTelemetry, cpu_snapshot, summarize_study
        train_bank = load_study_bank(study, "train")
        bank = load_study_bank(study, "test") if args.evaluation_role == "test" else train_bank
        if args.evaluate and args.worlds < len(bank.ids):
            parser.error("evaluation requires at least one world per selected clip")
        if saved_objective is not None and (args.coefficient != 100. or credit_context or not phase_enabled
                or phase_wrapped or training_termination != "contact" or mapping_version != "z1_mechanical_midpoint_v1"
                or normalization != dict(method="empirical", eps=1e-2, scope="all_except_recorded_phase",
                                         separate_actor_critic=True, update_timing="per_environment_step")):
            parser.error("study checkpoint observation, mapping or objective does not match the approved recipe")
        if not args.evaluate:
            training_run = dict(updates=updates, worlds=args.worlds, smoke=args.smoke)
        duration = None
    else:
        path = reference_spec(args.reference)
        frames = path["source_frames"]
        assert frames == list(range(frames[0], frames[-1] + 1))
        duration = (len(frames) - 1) * SOURCE_DT
    configure_tracking_controller(cfg.env, gain_mode=cfg.sampled_pd500_gain_mode)
    step_dt = cfg.env.decimation * cfg.env.sim.mujoco.timestep
    clip_steps = None if study else math.ceil(duration / step_dt)
    tracking_cutoff = reference_reward_cutoff(clip_steps, saved_objective)
    phase_indices = {"actor": 54 if preview else 42, "critic": critic_base_width + (12 if preview else 0)}
    max_steps = configure_termination(cfg.env, clip_steps, termination)
    cfg.env.is_finite_horizon = True
    cfg.env.scene.num_envs = args.worlds
    cfg.agent.save_interval = 100
    cfg.agent.max_iterations = updates
    configure_impact_speed_experiment(cfg.env, bounds=cfg.speed_bounds, cost=cfg.speed_cost, mode=cfg.speed_mode)
    if cfg.agent.clip_actions != 1.:
        raise ValueError("timed position action metadata requires the existing [-1, 1] policy action clip")
    configure_position_action_mapping(cfg.env, mapping_version)
    env = ManagerBasedRlEnv(cfg.env, device=device)
    position_mapping = live_position_action_mapping(env, mapping_version, saved=saved_objective)
    install_impact_speed_controller(env, sampled_pd500=True, gain_mode=cfg.sampled_pd500_gain_mode)
    execution_timing = dict(physics_dt_s=env.physics_dt, policy_dt_s=env.step_dt,
                            decimation=env.cfg.decimation,
                            controller=env._sampled_pd500.metadata())
    # The inherited B recipe validates its U22 defaults during construction.
    # Bind this tracking study's clip before the wrapper performs its first reset.
    if study:
        assignment = [i % len(bank.ids) for i in range(args.worlds)] if args.evaluate else None
        geometry = bind_study_reference(env, bank, seed=cfg.agent.seed, assignment=assignment, training=not args.evaluate)
        batch = geometry.batch
    else:
        for name in ("sample_strike_route_signs", "reset_strike_route_joints"):
            env.event_manager.get_term_cfg(name).params["reference_id"] = args.reference
        for group in ("actor", "critic"):
            for name in ("strike_phase", "strike_ref_error"):
                env.observation_manager.get_term_cfg(group, name).params["reference_id"] = args.reference
        if env._strike_reference.reference_id != args.reference:
            env._strike_reference = None
    wrapped = wrap_impact_speed_env(env, clip_actions=cfg.agent.clip_actions)
    offsets_s = torch.tensor((0., *PREVIEW_S) if preview else (0.,), dtype=torch.float32, device=device)
    if study:
        reset_previews = ResetPreviews(bank, offsets_s, device)
    else:
        points = torch.tensor(path["points_m"], dtype=torch.float32, device=device)
        points = points - points[-1]
    frame_offsets = offsets_s if study else offsets_s / SOURCE_DT
    robot_cfg = env.reward_manager.get_term_cfg("spline_progress").params["robot_cfg"]
    robot = env.scene[robot_cfg.name]
    assert env.step_dt == .02 and len(robot_cfg.site_ids) == 1

    def errors(step, offsets):
        ref = env._strike_reference
        head = robot.data.site_pos_w[:, robot_cfg.site_ids].squeeze(1)
        if study:
            return batch.targets(step, ref._nail, offsets) - head[:, None]
        assert ref.reference_id == args.reference
        return reference_errors(points, step[:, None] * (env.step_dt / SOURCE_DT) + offsets,
                                ref._nail, head)

    def unit_phase(step):
        return batch.unit_phase(step) if study else recorded_time_phase(step, env.step_dt, duration, wrap=phase_wrapped)

    def observe(obs, vectors=None, phase=None):
        obs["critic"] = critic_payment_inputs(obs["critic"], enabled=credit_context)
        if vectors is None:
            vectors = errors(env.episode_length_buf, frame_offsets)
        if phase_enabled and phase is None:
            phase = unit_phase(env.episode_length_buf)
        for group in ("actor", "critic"):
            obs[group][:, 31:34] = vectors[:, 0]
            if preview:
                features = vectors[:, 1:].flatten(1)
                raw = obs[group]
                # The actor reads its binary pending flag from the final column.
                obs[group] = (torch.cat((raw[:, :-1], features, raw[:, -1:]), dim=-1)
                              if group == "actor" else torch.cat((raw, features), dim=-1))
            if phase_enabled:
                index = phase_indices[group]
                obs[group] = torch.cat((obs[group][:, :index], phase.unsqueeze(-1), obs[group][:, index:]), dim=-1)
        return obs

    get_obs, step = wrapped.get_observations, wrapped.step
    wrapped.get_observations = lambda: observe(get_obs())

    class TrackingNormalization(EmpiricalNormalization):
        def __init__(self, width, *, phase_index=None):
            self.phase_index = phase_index
            super().__init__(width - int(phase_index is not None), eps=1e-2)

        def forward(self, x):
            if self.phase_index is None:
                return super().forward(x)
            index = self.phase_index
            physical = torch.cat((x[..., :index], x[..., index + 1:]), dim=-1)
            normalized = super().forward(physical)
            phase = 2. * x[..., index:index + 1] - 1.
            return torch.cat((normalized[..., :index], phase, normalized[..., index:]), dim=-1)

        def update(self, x):
            # Keep buffers writable for checkpoint reloads even when stock PPO
            # updates statistics inside its inference-mode collection loop.
            with torch.inference_mode(False), torch.no_grad():
                if self.phase_index is not None:
                    index = self.phase_index
                    x = torch.cat((x[..., :index], x[..., index + 1:]), dim=-1)
                super().update(x.detach().clone())

    class TrackingActor(ExplorationActor038):
        observation_width = (55 if preview else 43) + int(phase_enabled)

        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            if normalization is not None:
                self.obs_normalizer = TrackingNormalization(
                    self.obs_dim, phase_index=phase_indices["actor"] if phase_enabled else None)

    class TrackingCritic(CreditEventCritic):
        observation_width = critic_base_width + 12 * int(preview) + int(phase_enabled)

        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            if normalization is not None:
                self.obs_normalizer = TrackingNormalization(
                    self.obs_dim, phase_index=phase_indices["critic"] if phase_enabled else None)

    agent = asdict(cfg.agent)
    agent["actor"]["class_name"] = TrackingActor
    agent["critic"]["class_name"] = TrackingCritic
    # Retain exploration/CaT bookkeeping, without the 038 normalization freeze,
    # startup priming or deferred updates. Stock PPO updates after every step.
    agent["algorithm"]["class_name"] = RewardExplorationPPO
    runner_type = MjlabOnPolicyRunner
    if method == "n-p3o":
        from scripts.z1_u22_np3o_runner import TimedNP3O, TimedNP3ORunner
        from src.tasks.hammer.rl.cmdp import COST_KEY, SEVERITY_KEY

        agent["algorithm"].update(class_name=TimedNP3O, cmdp_method=method)
        runner_type = TimedNP3ORunner
    # Networks, optimizer and storage all see the complete observations at birth.
    runner = runner_type(wrapped, agent, str(args.output), device)
    # Canonical networks are initialization templates only. Copy into the final
    # layers, leaving all preview and extra critic-context columns at zero.
    seed = cfg.agent.seed
    with torch.random.fork_rng(devices=[0] if device.startswith("cuda") else []):
        torch.manual_seed(seed)
        x = torch.zeros(1, 43, device=device)
        reference_obs = TensorDict({"actor": x, "critic": x.clone()}, [1])
        groups = {"actor": ["actor"], "critic": ["critic"]}
        common = ("hidden_dims", "activation", "obs_normalization")
        reference_actor = PilotBaselineActor(
            reference_obs, groups, "actor", 13,
            **{key: agent["actor"][key] for key in common},
            distribution_cfg={"class_name": "src.tasks.hammer.rl.spline_exploration_pilot:PilotGaussian"},
        ).to(device)
        reference_critic = ImpactSpeedAgeModel(
            reference_obs, groups, "critic", 1,
            **{key: agent["critic"][key] for key in common}, distribution_cfg=None,
        ).to(device)
    for name, reference in (("actor", reference_actor), ("critic", reference_critic)):
        model = getattr(runner.alg, name)
        state = reference.mlp.state_dict()
        first = torch.zeros_like(model.mlp[0].weight)
        if name == "actor" and (preview or phase_enabled):
            first[:, :42] = state["0.weight"][:, :42]
            first[:, -1] = state["0.weight"][:, -1]
        else:
            first[:, :43] = state["0.weight"]
        state["0.weight"] = first
        model.mlp.load_state_dict(state, strict=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)

    shared_weights = {}
    for name in ("actor", "critic"):
        model = getattr(runner.alg, name)
        digest = hashlib.sha256()
        for key, value in sorted(model.state_dict().items()):
            if phase_enabled and key == "mlp.0.weight":
                index = phase_indices[name]
                if torch.count_nonzero(value[:, index]):
                    raise ValueError("phase weights must start at zero")
                value = torch.cat((value[:, :index], value[:, index + 1:]), dim=1)
            if preview and key == "mlp.0.weight":
                columns = value[:, 42:-1] if name == "actor" else value[:, critic_base_width:]
                if torch.count_nonzero(columns):
                    raise ValueError("preview weights must start at zero")
                value = (torch.cat((value[:, :42], value[:, -1:]), dim=1)
                         if name == "actor" else value[:, :critic_base_width])
            elif preview and normalization is not None and key.startswith("obs_normalizer.") and value.ndim == 2:
                value = (torch.cat((value[:, :42], value[:, -1:]), dim=1)
                         if name == "actor" else value[:, :critic_base_width])
            digest.update(key.encode())
            digest.update(str(tuple(value.shape)).encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        shared_weights[name] = digest.hexdigest()

    if study:
        if (cfg.agent.num_steps_per_env != 24 or TrackingActor.observation_width != 56
                or TrackingCritic.observation_width != 56 or env.step_dt != .02):
            raise ValueError("recorded study rollout or observation dimensions differ")
        objective = dict(schema="z1_recorded_tracking_objective_v1", study=study,
            training_reference=dict(role="train", ids=list(train_bank.ids), sha256=train_bank.digest),
            manifest_sha256=MANIFEST_SHA256, production_updates=budget["ppo_updates"],
            final_checkpoint=budget["final_checkpoint"], production_worlds=1024, rollout_controls=24, seed=seed,
            sampler=dict(mode="uniform_per_world_reset", generator="dedicated_cpu", seed=seed),
            arm="preview", preview_s=list(PREVIEW_S), source_dt_s=SOURCE_DT, policy_dt_s=env.step_dt,
            observation_corruption={group: env.cfg.observations[group].enable_corruption for group in ("actor", "critic")},
            action_clip=cfg.agent.clip_actions, action_order=list(env.action_manager.active_terms),
            physics_dt_s=env.physics_dt, gain_mode=cfg.sampled_pd500_gain_mode, actions=13,
            actor_width=56, critic_width=56, actor_hidden=list(agent["actor"]["hidden_dims"]),
            critic_hidden=list(agent["critic"]["hidden_dims"]), critic_payment_context=False,
            observation_normalization=normalization,
            recorded_time_phase=dict(encoding="clamped_scalar", period="selected_record_duration",
                                     actor_index=54, critic_index=55, normalizer_transform="2*phase-1"),
            tracking_horizon=TRACKING_HORIZON, cutoff_rule="inclusive_ceil_duration_over_policy_dt",
            reward_weights={"timed_head_position": .5}, coefficient_per_m2=100., effective_cat_delta=0.,
            finite_horizon=True, termination=dict(mode="contact", window_s=.2, timeout_s=5., reward_after_reference="zero"),
            position_action_mapping=position_mapping.metadata())
    else:
        objective = dict(reference=args.reference, reference_sha256=path["data_sha256"], source_frames=frames,
                         source_dt_s=SOURCE_DT, timing="fixed", arm=args.arm, seed=cfg.agent.seed,
                         preview_s=list(PREVIEW_S) if preview else [],
                         reward_weights={"timed_head_position": .5}, coefficient_per_m2=args.coefficient,
                         effective_cat_delta=0., reference_duration_s=duration,
                         episode_steps=clip_steps, finite_horizon=True)
        if saved_objective is None or METADATA_KEY in saved_objective:
            objective[METADATA_KEY] = position_mapping.metadata()
        if not credit_context:
            objective["critic_payment_context"] = False
        if tracking_cutoff is not None:
            objective["tracking_horizon"] = TRACKING_HORIZON
        if training_termination == "contact":
            after_reference = "clamped_endpoint_tracking" if tracking_cutoff is None else "zero"
            if impulse_config is not None:
                after_reference = "tracking_zero_impulse_only"
            objective.update(episode_steps=math.ceil(cfg.env.episode_length_s / env.step_dt),
                             reference_steps=clip_steps,
                             termination=dict(mode="contact", window_s=.2, timeout_s=5.,
                                              reward_after_reference=after_reference))
        if normalization is not None:
            objective["observation_normalization"] = normalization
        if phase_enabled:
            objective["recorded_time_phase"] = dict(
                encoding="deepmimic_wrapped_scalar" if phase_wrapped else "clamped_scalar",
                period_s=duration, phase_offset=0.,
                normalization_offset=-.5, normalization_scale=2., empirical_normalization=False,
                clock="episode_steps_times_policy_dt", reset_phase=0.,
                source_commit="1f915c52fcd4b95b5f5f15b759ae91bd81e9a801")
    impulse_owner = (TimedImpulseReward(args.worlds, device, **impulse_config)
                     if impulse_config is not None else None)
    if impulse_config is not None:
        tracker = env._hammer_first_strike
        if tracker._finalize_on_depth or tracker._window != round(.05 / env.physics_dt):
            raise ValueError("Impulse objective requires an unshortened first50ms window")
        objective["impulse_reward"] = impulse_config
        if "beta" in impulse_config:
            objective["impulse_reference_provenance"] = "explicit_beta"
        else:
            objective["impulse_reference_provenance"] = (
                "u22_apex_local_cpu_2ms_candidate_not_gpu_qualified"
                if impulse_config["reference_ns"] == LEGACY_IMPULSE_REFERENCE_NS else "explicit_reference")
        objective["reward_weights"]["first_J50"] = impulse_config["weight"]
        objective["impulse_measurement"] = "first_50ms_onset_inclusive_physics_rate_no_depth_cutoff"
        objective["impulse_payment"] = "once_at_first_control_boundary_at_or_after_deadline_no_extra_dt"
    if method == "n-p3o":
        objective.update(
            constraint_method=method,
            actor_width=TrackingActor.observation_width,
            critic_width=TrackingCritic.observation_width,
            actor_hidden=list(agent["actor"]["hidden_dims"]),
            critic_hidden=list(agent["critic"]["hidden_dims"]),
            observation_corruption={
                group: env.cfg.observations[group].enable_corruption for group in ("actor", "critic")
            },
            rollout_controls=cfg.agent.num_steps_per_env,
            action_clip=cfg.agent.clip_actions,
            action_order=list(env.action_manager.active_terms),
            actions=wrapped.num_actions,
            hammer_cmdp=runner.alg.contract(),
        )
        runner.bind_checkpoint_metadata(objective, execution_timing, training_run if study else None)
    if study and saved_objective is not None and (
            saved_objective != objective or saved_timing != execution_timing):
        raise ValueError("Checkpoint training objective differs from the approved study")
    captured = {}
    terminal_counts = {"contact": 0, "reference_exhausted": 0, "time_out": 0}
    reset_idx = env._reset_idx
    metrics = env.metrics_manager.compute
    hook = env.metrics_manager.cfg["cat_soft"].func

    if study:
        exposure = torch.zeros(3, len(bank.ids), dtype=torch.long, device=device)
        setup_draws = geometry.setup_draws + geometry.reset_draws
        controller = env._sampled_pd500
        if args.evaluate:
            joint_shape = (args.worlds, 6)
            saturation = torch.zeros(joint_shape, dtype=torch.long, device=device)
            torque_peak = torch.zeros(joint_shape, device=device)
        else:
            training_telemetry = TrainingTelemetry(bank.ids, args.worlds, device, cfg.agent.clip_actions)
        compute_substep = env.metrics_manager.compute_substep

        def measure_effort():
            result = compute_substep()
            applied = controller.torque[:, controller.ids]
            saturated = controller.saturated[:, controller.ids]
            if args.evaluate:
                saturation.add_(saturated)
                torch.maximum(torque_peak, applied.abs(), out=torque_peak)
            else:
                training_telemetry.sample_effort(controller.requested_torque[:, controller.ids], applied, saturated)
            return result
        env.metrics_manager.compute_substep = measure_effort

    def collect(*a, **kw):
        result = metrics(*a, **kw)
        # Refresh derived positions before reading the terminal state.
        env.sim.forward()
        captured["vectors"] = errors(env.episode_length_buf, frame_offsets)
        error = captured["vectors"][:, 0]
        cutoff = batch.cutoffs() if study else tracking_cutoff
        captured["step"] = env.episode_length_buf.clone()
        captured["reference_endpoint"] = captured["step"] == (cutoff if study else clip_steps)
        if study:
            captured.update(clip_index=batch.clip_index, cutoff=cutoff, terminated=env.reset_terminated.clone(),
                            truncated=env.reset_time_outs.clone(),
                            head_m=robot.data.site_pos_w[:, robot_cfg.site_ids].squeeze(1).clone(),
                            target_m=batch.targets(captured["step"], geometry._nail, [0.])[:, 0],
                            q_rad=env.sim.data.qpos[:, controller.qids[controller.ids]].clone(),
                            qvel_rad_s=env.sim.data.qvel[:, controller.vids[controller.ids]].clone())
            if not args.evaluate:
                training_telemetry.finish_control(captured["clip_index"])
            ones = torch.ones_like(cutoff)
            exposure.scatter_add_(1, captured["clip_index"].expand(3, -1),
                                  torch.stack(((captured["step"] == 1).long(), ones, (captured["step"] <= cutoff).long())))
        captured["reference_exhausted"] = (
            env.termination_manager.get_term("reference_exhausted").clone()
            if termination == "reference" else torch.zeros_like(env.reset_time_outs))
        captured["contact_termination"] = env.termination_manager.get_term("nail_driven").clone()
        captured["time_out"] = env.termination_manager.get_term("time_out").clone()
        captured["error_m"] = error.norm(dim=-1)
        if impulse_owner is None:
            captured["reward"] = tracking_reward(error, env.step_dt, args.coefficient,
                                                 step=captured["step"], clip_steps=cutoff)
        else:
            captured.update(impulse_owner(env, error, clip_steps=tracking_cutoff, coefficient=args.coefficient))
            captured["impulse_paid"] = impulse_owner.paid.clone()
            captured["impulse_censored"] = (env.reset_time_outs & env._hammer_first_strike.started
                                             & ~impulse_owner.paid).clone()
        if phase_enabled:
            captured["recorded_time_phase"] = unit_phase(captured["step"])
        if args.evaluate:
            strike = env._hammer_first_strike
            telemetry = hook.constraint_telemetry()
            head = captured["head_m"] if study else robot.data.site_pos_w[:, robot_cfg.site_ids].squeeze(1).clone()
            captured.update(
                time_s=env.episode_length_buf * env.step_dt,
                head_m=head,
                target_m=captured["target_m"] if study else head + error,
                contact=strike.started.clone(),
                contact_time_s=strike.first_contact_time_s.clone(),
                axial_speed_m_s=strike.v_precontact.clone(),
                delivered_impulse_ns=strike.delivered.clone(),
                impulse_window_complete=strike.finalized.clone(),
                depth_at_contact_m=strike.depth_at_contact.clone(),
                peak_depth_m=strike.peak_depth.clone(),
                productive=strike.productive.clone(),
                joint_load_nms=telemetry["lambda_per_joint"].clone(),
                joint_speed_peak_rad_s=hook._substep_tracker(env).peak_qv_joint.clone(),
                constraint_excess={
                    key: hook._cat.raw_constraints[key].clone()
                    for key in ("joint_impulse_excess", "joint_velocity_excess")
                },
            )
            if study:
                captured.update(effort_saturation_count=saturation.clone(), torque_peak_nm=torque_peak.clone())
            if method == "n-p3o":
                captured[COST_KEY] = env.extras[COST_KEY].clone()
                captured[SEVERITY_KEY] = env.extras[SEVERITY_KEY].clone()
        return result

    def verify_pre_reset(ids):
        checked_ids = ids[env.episode_length_buf[ids] > 0]
        if "step" in captured and len(checked_ids):
            torch.testing.assert_close(env.episode_length_buf[checked_ids], captured["step"][checked_ids])
            live_error = errors(env.episode_length_buf, frame_offsets)[checked_ids, 0]
            tracking = tracking_reward(live_error, env.step_dt, args.coefficient,
                                       step=env.episode_length_buf[checked_ids],
                                       clip_steps=captured["cutoff"][checked_ids] if study else tracking_cutoff)
            if impulse_owner is None:
                torch.testing.assert_close(captured["reward"][checked_ids], tracking)
            else:
                torch.testing.assert_close(captured["tracking_reward"][checked_ids], tracking)
                torch.testing.assert_close(captured["reward"][checked_ids], tracking + captured["impulse_reward"][checked_ids])
        result = reset_idx(ids)
        if impulse_owner is not None:
            impulse_owner.reset(ids)
        return result

    def timed_step(actions):
        if study and args.evaluate:
            saturation.zero_()
            torque_peak.zero_()
            captured["action_clip_count"] = (actions.abs() > cfg.agent.clip_actions).long()
        elif study:
            training_telemetry.begin_control(actions)
        obs, raw, dones, extras = step(actions)
        reward = captured["reward"].reshape_as(raw)
        extras = dict(extras)
        extras[runner.alg.DELTA_KEY] = torch.zeros_like(extras[runner.alg.DELTA_KEY])
        extras[runner.alg.R_POS_KEY] = reward
        if impulse_owner is not None:
            extras["log"] = dict(extras.get("log", {}))
            for name in ("tracking_reward", "impulse_reward", "reward"):
                extras["log"]["Task/" + name] = captured[name].mean()
            terminal_counts["censored_impulse_payments"] = terminal_counts.get("censored_impulse_payments", 0) + int(captured["impulse_censored"].sum())
        if impulse_owner is not None:
            terminal_counts["impulse_payouts"] = terminal_counts.get("impulse_payouts", 0) + int(captured["impulse_due"].sum())
            terminal_counts["terminal_impulse_payouts"] = terminal_counts.get("terminal_impulse_payouts", 0) + int((captured["impulse_due"] & dones.reshape(-1).bool()).sum())
        ended = dones.reshape(-1).bool()
        if ended.any():
            torch.testing.assert_close(env.episode_length_buf[ended], torch.zeros_like(captured["step"][ended]))
            terminal_counts["reference_exhausted"] += int(captured["reference_exhausted"].sum())
            terminal_counts["contact"] += int(captured["contact_termination"].sum())
            terminal_counts["time_out"] += int(captured["time_out"].sum())
        expected = captured["vectors"].clone()
        if study:
            phase = captured["recorded_time_phase"].clone()
            if ended.any():
                head = robot.data.site_pos_w[:, robot_cfg.site_ids].squeeze(1)[ended]
                expected[ended] = reset_previews(batch.clip_index[ended], geometry._nail[ended]) - head[:, None]
                phase[ended] = 0.
            next_obs = observe(obs, expected, phase)
        else:
            next_obs = observe(obs)
            if ended.any():
                expected[ended] = errors(env.episode_length_buf, frame_offsets)[ended]
        for group in ("actor", "critic"):
            torch.testing.assert_close(next_obs[group][:, 31:34], expected[:, 0], atol=1e-5, rtol=1e-5)
            if preview:
                start = 42 if group == "actor" else critic_base_width
                values = next_obs[group][:, start:start + 12]
                torch.testing.assert_close(values, expected[:, 1:].flatten(1), atol=1e-5, rtol=1e-5)
            if phase_enabled:
                phase = unit_phase(env.episode_length_buf)
                torch.testing.assert_close(next_obs[group][:, phase_indices[group]], phase)
        return next_obs, reward, dones, extras

    env._reset_idx = verify_pre_reset
    env.metrics_manager.compute = collect
    wrapped.step = timed_step
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "objective.json").write_text(json.dumps(objective, indent=2))
    (args.output / "execution-timing.json").write_text(json.dumps(execution_timing, indent=2))
    (args.output / "shared-initial-weights.json").write_text(json.dumps(shared_weights))
    if args.evaluate:
        info = runner.load(
            str(args.evaluate), load_cfg={"actor": True, "critic": True},
            strict=True, map_location=device,
        )
        assert info["optimized_objective"] == objective
        protocol = dict(
            **execution_timing,
            training_termination=training_termination, termination=termination,
            max_episode_steps=max_steps, reference_steps=clip_steps,
            contact_window_s=.2, timeout_s=cfg.env.episode_length_s,
            joint_load_caps_nms=list(env.metrics_manager.cfg["cat_soft"].params["imp_limit"]),
            joint_speed_limit_rad_s=env.metrics_manager.cfg["cat_soft"].params["limit"],
            joint_load_window_s=env.metrics_manager.cfg["substep_impulse"].params["event_window_substeps"] * env.physics_dt,
            joint_load_subtract_baseline=env.metrics_manager.cfg["substep_impulse"].params.get("subtract_baseline", False),
            checkpoint_objective_preserved=True,
            position_action_mapping=position_mapping.metadata())
        if study:
            protocol.update(training_reference=objective["training_reference"],
                            evaluation_reference=dict(cohort=study, role=bank.role, purpose=args.evaluation_role,
                                                      ids=list(bank.ids), sha256=bank.digest),
                            training_run=training_run, evaluation_seed=seed,
                            assignment=[bank.ids[i] for i in assignment],
                            checkpoint_sha256=hashlib.sha256(args.evaluate.read_bytes()).hexdigest(),
                            policy_actions="mean", actor_observation_corruption=env.cfg.observations["actor"].enable_corruption,
                            critic_observation_corruption=env.cfg.observations["critic"].enable_corruption,
                            observation_replication="matched simulator worlds within one policy seed",
                            per_world_cutoffs=batch.cutoffs().tolist())
        (args.output / "evaluation-protocol.json").write_text(json.dumps(protocol, indent=2))
        policy = runner.get_inference_policy(device=device)
        obs = observe(wrapped.reset()[0])
        if study:
            def normalizers():
                return {name: cpu_snapshot(getattr(runner.alg, name).obs_normalizer.state_dict())
                        for name in ("actor", "critic")}
            before_normalizers = normalizers()
            for state in before_normalizers.values():
                if int(state["count"]) != training_run["updates"] * training_run["worlds"] * 24:
                    raise ValueError("Loaded normalizer count differs from declared training exposure")
            initial_error = errors(env.episode_length_buf, frame_offsets)[:, 0].norm(dim=-1).cpu()
        finished = torch.zeros(args.worlds, dtype=torch.bool, device=device)
        trace = []
        with torch.inference_mode():
            for _ in range(max_steps):
                obs, _, done, _ = wrapped.step(policy(obs))
                if study:
                    trace.append(cpu_snapshot({"active": ~finished, **{k: v for k, v in captured.items() if k != "vectors"}}))
                else:
                    trace.append({"active": (~finished).cpu(), **{
                        key: value.cpu() for key, value in captured.items() if isinstance(value, torch.Tensor) and key not in ("vectors", "step")
                    }, "constraint_excess": {key: value.cpu() for key, value in captured["constraint_excess"].items()}})
                finished |= done.reshape(-1).bool()
                if finished.all():
                    break
        assert finished.all()
        torch.save(trace, args.output / "tracking.pt")
        if study:
            after_normalizers = normalizers()
            for name, state in before_normalizers.items():
                for key, value in state.items():
                    if not torch.equal(value.reshape(-1).view(torch.uint8),
                                       after_normalizers[name][key].reshape(-1).view(torch.uint8)):
                        raise ValueError(f"Evaluation changed {name} normalizer buffer {key}")
            summary = summarize_study(trace, bank, initial_error, seed=seed)
            summary["frozen_actor_critic_normalizers"] = True
            (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
            env.close()
            return
        active = torch.stack([row["active"] for row in trace])
        time = torch.stack([row["time_s"] for row in trace])
        errors_m = torch.stack([row["error_m"] for row in trace])
        apex = path["apex_index"] * SOURCE_DT

        def rmse(mask):
            return float(1000 * errors_m[mask].square().mean().sqrt()) if mask.any() else None

        contact = torch.stack([row["contact"] for row in trace]) & active
        final_step = active.long().sum(0) - 1
        worlds = torch.arange(args.worlds)
        complete = torch.stack([row["impulse_window_complete"] for row in trace])[final_step, worlds]
        impulse = torch.stack([row["delivered_impulse_ns"] for row in trace])[final_step, worlds]
        complete_impulse = impulse[complete]
        reference_prefix = torch.arange(len(trace))[:, None] < clip_steps
        summary = {
            "attempts": args.worlds,
            "checked_terminal_transitions": {
                "reference_exhausted": int((active & torch.stack([row["reference_exhausted"] for row in trace])).sum()),
                "contact": int((active & torch.stack([row["contact_termination"] for row in trace])).sum()),
                "time_out": int((active & torch.stack([row["time_out"] for row in trace])).sum()),
            },
            "contacts": int(contact.any(dim=0).sum()),
            "productive": int((torch.stack([row["productive"] for row in trace]) & active).any(dim=0).sum()),
            "full_clip_rmse_mm": rmse(active & reference_prefix),
            "full_episode_rmse_mm": rmse(active),
            "post_reference_rmse_mm": rmse(active & ~reference_prefix),
            "moving_rmse_mm": rmse(active & (time <= duration)),
            "descent_rmse_mm": rmse(active & (apex <= time) & (time <= duration)),
            "endpoint_rmse_mm": rmse(active & torch.stack([row["reference_endpoint"] for row in trace])),
            "completed_impulse_windows": int(complete.sum()),
            "censored_contacts": int((contact.any(0) & ~complete).sum()),
            "complete_window_impulse_ns": dict(
                count=len(complete_impulse),
                mean=float(complete_impulse.mean()) if len(complete_impulse) else None,
                median=float(complete_impulse.quantile(.5)) if len(complete_impulse) else None),
        }
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
        return

    if method == "ppo":
        save = runner.save
        runner.save = lambda filename, infos=None: save(filename, {
            **(infos or {}), "optimized_objective": objective, "execution_timing": execution_timing,
            **({"training_run": training_run} if study else {})})
    process = runner.alg.process_env_step
    counts_by_channel = torch.zeros(2, dtype=torch.long, device=device) if method == "n-p3o" else None

    def check_reward(obs, reward, dones, extras):
        index = runner.alg.storage.step
        expected = captured["reward"].clone()
        counts = [model.obs_normalizer.count.clone() for model in (runner.alg.actor, runner.alg.critic)]
        assert "time_outs" not in extras, "Finite-horizon episodes must not bootstrap PPO returns"
        process(obs, reward, dones, extras)
        for model, count in zip((runner.alg.actor, runner.alg.critic), counts):
            torch.testing.assert_close(model.obs_normalizer.count, count + args.worlds)
        assert not runner.alg.storage.soft_dones[index].any()
        torch.testing.assert_close(runner.alg.storage.rewards[index].reshape(-1), expected)
        torch.testing.assert_close(runner.alg.storage.dones[index].reshape(-1).bool(), dones.reshape(-1).bool())
        if counts_by_channel is not None:
            torch.testing.assert_close(runner.alg.costs[index], extras[COST_KEY])
            torch.testing.assert_close(runner.alg.severities[index], extras[SEVERITY_KEY])
            counts_by_channel.add_(runner.alg.costs[index].sum(0).long())

    runner.alg.process_env_step = check_reward
    runner.learn(updates)
    final = args.output / f"model_{updates - 1}.pt"
    info = runner.load(str(final), load_cfg={"actor": True, "critic": True}, strict=True)
    assert info["optimized_objective"] == objective
    if counts_by_channel is not None:
        (args.output / "timed-np3o-integration.json").write_text(json.dumps(dict(
            completed_updates=updates, simulated_transitions=env.common_step_counter * args.worlds,
            velocity_positive=int(counts_by_channel[0]), impulse_positive=int(counts_by_channel[1]),
            reset_bank_sha256=runner.alg.np3o_reset_bank["sha256"],
            reset_bank_count=runner.alg.np3o_reset_bank["count"],
            checkpoint_inference_reload=True,
        ), indent=2))
    if study:
        # Restore the native hook after the final storage check, so controller metadata
        # can verify the executable reset path and physical arrays a second time.
        if env._reset_idx is not verify_pre_reset:
            raise RuntimeError("Study pre-reset verifier changed during collection")
        env._reset_idx = reset_idx
        final_timing = dict(physics_dt_s=env.physics_dt, policy_dt_s=env.step_dt,
                            decimation=env.cfg.decimation, controller=controller.metadata())
        if final_timing != execution_timing:
            raise RuntimeError("Live final controller timing differs from its saved training recipe")
        (args.output / "final-execution-timing.json").write_text(json.dumps(final_timing, indent=2))
        counts = dict(zip(("collected_episode_starts", "transitions", "scored_controls"), exposure.tolist()))
        receipt = dict(cohort=study, bank_ids=list(bank.ids), sampler_seed=seed,
                       setup_draws=setup_draws, draws_after_setup=geometry.setup_draws+geometry.reset_draws-setup_draws,
                       training_run=training_run, **counts)
        if sum(counts["transitions"]) != args.worlds * 24 * updates:
            raise RuntimeError("Per-clip transition exposure differs from PPO storage")
        (args.output / "exposure.json").write_text(json.dumps(receipt, indent=2))
        telemetry = training_telemetry.receipt(counts["transitions"], round(env.step_dt / final_timing["controller"]["pd_dt_s"]))
        joints = list(controller.gains.cfg.joint_names)
        telemetry.update(schema="z1_stochastic_training_telemetry_v1", study=study, seed=seed,
                         training_run=training_run, reference_sha256=bank.digest,
                         policy_dt_s=env.step_dt, pd_dt_s=final_timing["controller"]["pd_dt_s"],
                         action_clip_abs_gt=cfg.agent.clip_actions, pd_joint_names=joints,
                         pd_actuator_ids=controller.ids.tolist(), pd_effort_limits_nm=final_timing["controller"]["effort_limits_nm"],
                         raw_action_coordinates=[f"position_{j}" for j in joints] +
                                                [f"stiffness_{j}" for j in joints] + ["strike_speed"],
                         raw_action_source="sampled PPO action before wrapper clamp",
                         saturation_source="controller.requested_torque != controller.torque at every 2ms PD update",
                         effort_nonfinite_rule="requested or applied arm effort nonfinite at the PD sample")
        (args.output / "training-telemetry.json").write_text(json.dumps(telemetry, indent=2, allow_nan=False))
        env.close()
    (args.output / "qualified.json").write_text(json.dumps({"updates": updates, "objective": objective, "checked_terminal_transitions": terminal_counts,
        **({"training_telemetry": "training-telemetry.json"} if study else {})}))


if __name__ == "__main__":
    main()
