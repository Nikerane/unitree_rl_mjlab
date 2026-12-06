"""Single-recording hammer-head position tracking with optional actor/critic preview."""

import argparse
from dataclasses import asdict, replace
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


def select_pilot_cat_delta(constraint, joint_probabilities):
    key = {"impulse": "joint_impulse_excess", "velocity": "joint_velocity_excess"}[constraint]
    return joint_probabilities[key].amax(dim=1)


def resolve_tracking_budget(requested, saved_objective):
    budget = requested
    if saved_objective is not None:
        normalization = saved_objective.get("tracking_normalization")
        if normalization is not None and normalization.get("mode") != "planned_scored_controls":
            raise ValueError("Unsupported checkpoint tracking normalization")
        budget = normalization["budget"] if normalization is not None else None
        if requested is not None and requested != budget:
            raise ValueError("Tracking budget must match the evaluated checkpoint")
    if budget is not None and (not math.isfinite(budget) or budget <= 0):
        raise ValueError("Tracking budget must be finite and strictly positive")
    return budget


def pilot_reward_budget(tracking_budget, impulse_cap, *, u20_screen=False):
    if u20_screen:
        if tracking_budget is None or not 0 < impulse_cap < 1 or not math.isclose(
                tracking_budget + impulse_cap, 1., rel_tol=0., abs_tol=1e-12):
            raise ValueError("The U20 screen requires a combined reward ceiling of one")
        return 1.
    if not math.isfinite(impulse_cap) or impulse_cap <= 0:
        raise ValueError("Impulse cap must be finite and positive")
    if impulse_cap <= .05:
        return None
    if (tracking_budget, impulse_cap) not in ((.8,.2), (.7,.3), (.6,.4), (.5,.5), (.4,.6)):
        raise ValueError("Pilot caps above 0.05 require one of the declared unit-budget sweep pairs")
    return 1.


def tracking_reward(error, step_dt, coefficient, *, step, clip_steps, tracking_weight=.5,
                    tracking_budget=None):
    if tracking_budget is not None and clip_steps is None:
        raise ValueError("A tracking budget requires a planned scored-control count")
    scale = tracking_weight * step_dt if tracking_budget is None else tracking_budget / clip_steps
    reward = scale * torch.exp(-coefficient * error.square().sum(-1))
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

    def __init__(self, num_envs, device, *, shape, delay_ms, weight, beta=None, reference_ns=None, k=None, tracking_weight=.5, tracking_budget=None):
        if shape not in ("exponential", "tanh") or delay_ms not in (50, 200):
            raise ValueError("Impulse requires exponential/tanh and 50/200ms payment")
        if beta is not None and (k is not None or reference_ns is not None):
            raise ValueError("Impulse beta and the legacy scale cannot be combined")
        scale_values = (beta,) if beta is not None else (reference_ns, k)
        if not all(x is not None and math.isfinite(x) and x > 0 for x in (*scale_values, weight)):
            raise ValueError("Impulse scale and weight must be finite and positive")
        self.shape, self.delay_ms = shape, delay_ms
        self.beta, self.reference_ns, self.k, self.weight = beta, reference_ns, k, weight
        self.tracking_weight = tracking_weight
        self.tracking_budget = tracking_budget
        self.paid = torch.zeros(num_envs, dtype=torch.bool, device=device)

    def reset(self, env_ids):
        self.paid[slice(None) if env_ids is None else env_ids] = False

    def __call__(self, env, error, *, clip_steps, coefficient):
        from src.tasks.hammer.mdp.spline_credit_deadline import elapsed_contact_ticks
        tracker = env._hammer_first_strike
        tracking = tracking_reward(error, env.step_dt, coefficient,
                                   step=env.episode_length_buf, clip_steps=clip_steps,
                                   tracking_weight=self.tracking_weight, tracking_budget=self.tracking_budget)
        due = (tracker.started & tracker.finalized & ~self.paid
               & (elapsed_contact_ticks(env) >= round(self.delay_ms / 1000 / env.physics_dt)))
        if hasattr(tracker, "impulse_top_contact"):
            due = due & tracker.impulse_top_contact.valid
        if self.beta is None:
            x = self.k * tracker.delivered / self.reference_ns
        else:
            x = self.beta * tracker.delivered
        shaped = -torch.expm1(-x) if self.shape == "exponential" else torch.tanh(x)
        impulse = torch.where(due, self.weight * shaped, torch.zeros_like(tracking))
        self.paid |= due
        result = dict(reward=tracking + impulse, tracking_reward=tracking,
                      impulse_reward=impulse, impulse_due=due)
        if os.environ.get("Z1_STRIKE_ACCURACY") == "1":
            base = result["reward"]
            ws = float(os.environ["Z1_ACCURACY_WEIGHT"])
            result.update(tracker._accuracy.payment(ws))
            result["base_reward"] = base.clone()
            result["reward"] = base if ws == 0 else base + result["accuracy_reward"]
            if ws == 0 and not torch.equal(result["reward"], base):
                raise AssertionError("Zero-weight accuracy altered base reward")
        return result


def main():
    import warp
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl.runner import MjlabOnPolicyRunner
    from rsl_rl.modules import EmpiricalNormalization
    from scripts.z1_safety_factorial import build_config
    from src.tasks.hammer.config.z1.position_action_mapping import (
        MAPPING_VERSIONS, METADATA_KEY, configure_position_action_mapping,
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
    parser.add_argument("--pilot-two-term", action="store_true",
                        help="Use an explicitly pinned 1750/2000/2500, wx=0.8 recorded-pilot objective with an optional tanh impulse bonus")
    parser.add_argument("--evaluation-role", choices=("test", "train-fit"))
    parser.add_argument("--arm", required=True, choices=("control", "preview"))
    parser.add_argument("--seed-index", required=True, type=int, choices=range(3))
    parser.add_argument("--coefficient", type=float, choices=(5., 10., 100., 200., 1750., 2000., 2500.), default=None)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--worlds", type=int, default=1024)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--evaluate", type=Path)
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
    parser.add_argument("--training-trajectory", help="Restrict pilot training to one approved training-bank path")
    parser.add_argument("--cat-p-max", type=float, help="Common soft-CaT probability ceiling")
    parser.add_argument("--peak-torque-caps-nm", type=float, nargs=6,
                        metavar=("J1", "J2", "J3", "J4", "J5", "J6"),
                        help="Optional six transmitted hinge-torque caps for combined CaT")
    parser.add_argument("--tracking-budget", type=float,
                        help="Total undiscounted tracking reward at perfect coverage of a pilot reference")
    parser.add_argument("--impulse-beta", type=float, default=None)
    parser.add_argument("--impulse-k", type=float, default=None)
    parser.add_argument("--impulse-reference-ns", type=float, default=None)
    parser.add_argument("--relative-joint-radius-deg", type=float, choices=(3.6,7.2),
                        help="Measure q at each control start and add at most this many degrees before joint limits")
    parser.add_argument("--clock-mode", required=True, choices=("fixed1","half","mixed","learned"))
    parser.add_argument("--u20-screen", action="store_true", help="200-update U20 unit-budget comparison")
    from scripts.u20_constraint_screen import LIMITS, apply_constraint, ceiling
    parser.add_argument("--constraint-arm", required=True, choices=tuple(LIMITS))
    args = parser.parse_args()
    if not args.u20_screen or args.cat_p_max is not None:
        parser.error("Use --u20-screen and select the CaT schedule via --constraint-arm")
    if args.u20_screen and (args.training_trajectory != "U20" or args.study != "pilot"
                            or not args.pilot_two_term):
        parser.error("--u20-screen requires the two-term U20 pilot")
    study = args.study
    if args.pilot_two_term and study != "pilot":
        parser.error("--pilot-two-term requires --study pilot")
    tracking_weight = .8 if args.pilot_two_term else .5
    study_coefficient = (args.coefficient if args.coefficient in (1750., 2000., 2500.) else 1750.) if args.pilot_two_term else 100.
    if study:
        from src.tasks.hammer.mdp.timed_reference_runtime import (
            MANIFEST_SHA256, ResetPreviews, bind_study_reference, load_study_bank, study_budget, validate_final_checkpoint,
        )
        budget = study_budget(study)
        if args.u20_screen:
            budget = dict(budget, ppo_updates=200, final_checkpoint=199)
        if (args.reference or args.arm != "preview" or args.coefficient not in (None, study_coefficient) or
                args.termination not in (None, "contact") or args.recorded_phase is False or
                args.position_action_mapping not in (None, "z1_mechanical_midpoint_v1")):
            parser.error("study requires preview, bank-only references, mechanical mapping, phase, contact and its pinned coefficient")
        if not args.pilot_two_term and (args.impulse_shape not in (None, "none") or any(value is not None for value in (
                    args.impulse_delay_ms, args.impulse_weight, args.impulse_beta,
                    args.impulse_k, args.impulse_reference_ns))):
            parser.error("study uses the tracking-only objective unless the two-term pilot is selected")
        if bool(args.evaluate) != bool(args.evaluation_role):
            parser.error("study checkpoint evaluation requires an explicit --evaluation-role")
        if not args.evaluate and not args.smoke and args.worlds != 1024:
            parser.error("production study requires 1024 worlds")
        if not args.pilot_two_term or (not args.evaluate and args.impulse_shape is None):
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
    if args.evaluate:
        saved = torch.load(args.evaluate, map_location="cpu", weights_only=False)
        saved_objective = saved["infos"]["optimized_objective"]
        if saved_objective.get("study") != study:
            parser.error("checkpoint study cohort does not match the selected CLI study")
        if study:
            training_run = saved["infos"]["training_run"]
            try:
                if args.u20_screen and not training_run["smoke"]:
                    if (training_run != {"updates": 200, "smoke": False, "worlds": 1024}
                            or saved["iter"] != 199 or saved_objective.get("production_updates") != 200
                            or saved["infos"]["snapshot_evidence"]["normalizer_count"] != 200 * 1024 * 24):
                        raise ValueError("U20 screen evaluation requires a complete 200-update checkpoint")
                else:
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
        args.coefficient = study_coefficient if study else 100.
    try:
        impulse_config = resolve_impulse_config(
            shape=args.impulse_shape, delay_ms=args.impulse_delay_ms, weight=args.impulse_weight,
            beta=args.impulse_beta, k=args.impulse_k, reference_ns=args.impulse_reference_ns,
            saved_objective=saved_objective)
    except ValueError as error:
        parser.error(str(error))
    episode_reward_cap = None
    try:
        tracking_budget = resolve_tracking_budget(args.tracking_budget, saved_objective)
        if args.pilot_two_term and impulse_config is not None:
            if (impulse_config["shape"] != "tanh" or impulse_config["delay_ms"] != 200 or
                    "beta" not in impulse_config):
                raise ValueError("Pilot impulse requires direct-beta tanh and contact+200ms payment")
            episode_reward_cap = pilot_reward_budget(tracking_budget, impulse_config["weight"], u20_screen=args.u20_screen)
            if episode_reward_cap is not None and not args.u20_screen and impulse_config["beta"] != .4:
                raise ValueError("The unit-budget sweep requires impulse beta 0.4")
    except ValueError as error:
        parser.error(str(error))
    if tracking_budget is not None and not (study == "pilot" and args.pilot_two_term and impulse_config is not None):
        parser.error("Tracking budget requires the two-term pilot with an impulse reward")
    termination = args.termination or training_termination
    if impulse_config is not None and termination != "contact":
        parser.error("Impulse experiment requires contact+200ms termination")
    if phase_enabled:
        normalization["scope"] = "all_except_recorded_phase"
    updates = 1 if args.smoke else (budget["ppo_updates"] if study else 200)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    warp.config.use_precompiled_headers = False
    if os.environ.get("Z1_STUDY_CACHE"):
        warp.config.kernel_cache_dir = os.environ["Z1_STUDY_CACHE"]
    _, cfg = build_config("E", args.seed_index)
    if study == "pilot":
        # This frozen confirmation uses three new matched seeds, scoped to pilot.
        confirmation_seeds = (2026110202, 2026110203, 2026110204)
        if args.seed_index != 1:
            raise ValueError("The fresh paired stage uses only its registered slot")
        cfg.agent.seed = int(os.environ["U20_TRAINING_SEED"])
        cfg.env.seed = confirmation_seeds[1] if args.evaluate else cfg.agent.seed
        from src.tasks.hammer.mdp.timed_reference_runtime import _manifest
        if list(confirmation_seeds) != _manifest()["approved_protocol"]["seeds"]:
            raise ValueError("Confirmation seed admission differs from pinned manifest")
    critic_base_width = 47 if credit_context else 43
    if study:
        from src.tasks.hammer.mdp.timed_reference_metrics import TrainingTelemetry, cpu_snapshot, summarize_study
        train_bank = load_study_bank(study, "train")
        training_trajectory = args.training_trajectory
        if saved_objective is not None:
            saved_trajectory = saved_objective.get("single_training_trajectory")
            if training_trajectory is not None and training_trajectory != saved_trajectory:
                parser.error("Training trajectory must match the checkpoint")
            training_trajectory = saved_trajectory
        full_train_bank_digest = train_bank.digest
        if training_trajectory is not None:
            if study != "pilot" or training_trajectory not in train_bank.ids:
                parser.error("Single-trajectory training requires a path in the approved pilot training bank")
            record = train_bank.records[train_bank.ids.index(training_trajectory)]
            subset_digest = hashlib.sha256(f"{train_bank.digest}:{training_trajectory}".encode()).hexdigest()
            train_bank = replace(train_bank, records=(record,), digest=subset_digest)
        bank = load_study_bank(study, "test") if args.evaluation_role == "test" else train_bank
        if args.evaluate and args.worlds < len(bank.ids):
            parser.error("evaluation requires at least one world per selected clip")
        if saved_objective is not None and (args.coefficient != study_coefficient or credit_context or not phase_enabled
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
    from scripts import u20_overspeed
    stop_mode = os.environ["U20_OVERSPEED_MODE"]
    assert stop_mode == "soft"
    use_speed_stop = stop_mode == "terminate" and not args.evaluate
    strict_stop_smoke = args.smoke and os.environ.get("U20_OVERSPEED_SCHEDULED_SMOKE") != "1"
    if use_speed_stop:
        from mjlab.managers.termination_manager import TerminationTermCfg
        cfg.env.terminations["u20_overspeed"] = TerminationTermCfg(
            func=u20_overspeed.terminated, time_out=False)
    cfg.env.is_finite_horizon = True
    cfg.env.scene.num_envs = args.worlds
    cfg.agent.save_interval = 1  # wrapper retains only approved exact-update snapshots
    cfg.agent.max_iterations = updates
    configure_impact_speed_experiment(cfg.env, bounds=cfg.speed_bounds, cost=cfg.speed_cost, mode=cfg.speed_mode)
    if cfg.agent.clip_actions != 1.:
        raise ValueError("timed position action metadata requires the existing [-1, 1] policy action clip")
    cat_constraint = (
        saved_objective.get("cat_constraint", "off")
        if saved_objective is not None
        else os.environ.get("Z1_PILOT_CAT_CONSTRAINT", "off")
    )
    if cat_constraint != "combined":
        parser.error("The overnight comparison requires all three physical constraint readers")
    cat_params = cfg.env.metrics["cat_soft"].params
    if not (cat_params["use_impulse"] and cat_params["use_vel"] and cat_params["vel_detection"] == "substep"
            and cat_params["imp_max_p"] == cat_params["max_p"] == .5 and cat_params["min_p"] == 0):
        raise ValueError("Graded mapping requires native zero-floor channels with a 0.5 ceiling")
    arm = args.constraint_arm
    start_cap, cat_cap = LIMITS[arm]
    if saved_objective is not None and saved_objective["constraint_arm"] != arm:
        parser.error("Constraint arm differs from the evaluated checkpoint")
    torque_caps = args.peak_torque_caps_nm
    if saved_objective is not None:
        saved_caps = saved_objective.get("cat_peak_torque_limits_nm")
        if torque_caps is not None and torque_caps != saved_caps:
            parser.error("Peak torque caps must match the evaluated checkpoint")
        torque_caps = saved_caps
    if torque_caps is not None:
        if cat_constraint != "combined" or len(torque_caps) != 6 or any(
            not math.isfinite(cap) or cap <= 0 for cap in torque_caps
        ):
            parser.error("Peak torque CaT requires combined mode and six finite positive J1–J6 caps")

    if torque_caps is None:
        parser.error("The overnight comparison requires six transmitted hinge torque limits")
    configure_position_action_mapping(cfg.env, mapping_version)
    if torque_caps is not None:
        from src.tasks.hammer.mdp.joint_interface_moment import HingeMomentReader, add_hinge_moment_sensors

        torque_joints = tuple(f"joint{i}" for i in range(1, 7))
        robot_asset = cfg.env.scene.entities["robot"]
        original_spec_fn = robot_asset.spec_fn

        def spec_with_hinge_sensors():
            spec = original_spec_fn()
            add_hinge_moment_sensors(spec, torque_joints)
            return spec

        robot_asset.spec_fn = spec_with_hinge_sensors

    rtt_gain = float(os.environ["U20_RTT_GAIN"])
    if rtt_gain != 0.05:
        raise ValueError("Unrecognized U20 command-tracking gain")
    from src.tasks.hammer.mdp.trackability import joint_trackability_cost, joint_target_squared_error
    def disabled_command_tracking(env, robot_cfg, k_tt):
        assert k_tt == 0.
        return torch.zeros_like(joint_target_squared_error(env, robot_cfg))
    command_cost = joint_trackability_cost if rtt_gain else disabled_command_tracking
    cfg.env.rewards["r_tt"].func = command_cost
    cfg.env.rewards["r_tt"].params = dict(cfg.env.rewards["r_tt"].params, k_tt=rtt_gain)
    from scripts import encoder
    from scripts.ladder import FACTORS
    from scripts.u20_pose_dr import configure_pose_dr, PoseDraws
    from scripts.u20_physics_dr import configure_physics_dr, physics_receipt
    training_dr = not args.evaluate
    dr_seed = cfg.env.seed
    enabled = set(FACTORS["all5"])
    if training_dr:
        configure_pose_dr(cfg.env, "all5", dr_seed)
        configure_physics_dr(cfg.env, enabled.intersection(("mass", "friction", "offsets")), seed=dr_seed)
    env = ManagerBasedRlEnv(cfg.env, device=device)
    if torque_caps is not None:
        torque_reader = HingeMomentReader(env.sim.mj_model, torque_joints, device=device, prefix="robot/")
        if not env.sim.wp_model.sensor_rne_postconstraint:
            raise RuntimeError("The simulator has not enabled the hinge-torque sensors")
        torque_limits = torch.tensor(torque_caps, dtype=torch.float32, device=device)
        peak_hinge_torque = torch.zeros((args.worlds, 6), dtype=torch.float32, device=device)
    position_mapping = live_position_action_mapping(env, mapping_version, saved=saved_objective)
    install_impact_speed_controller(env, sampled_pd500=True, gain_mode=cfg.sampled_pd500_gain_mode)
    if training_dr:
        encoder.bind(env._sampled_pd500, env)
    execution_timing = dict(physics_dt_s=env.physics_dt, policy_dt_s=env.step_dt,
                            decimation=env.cfg.decimation,
                            controller=env._sampled_pd500.metadata())
    # The inherited B recipe validates its U22 defaults during construction.
    # Bind this tracking study's clip before the wrapper performs its first reset.
    if study:
        assignment = [i % len(bank.ids) for i in range(args.worlds)] if args.evaluate else None
        geometry = bind_study_reference(env, bank, seed=cfg.env.seed, assignment=assignment, training=not args.evaluate)
        batch = geometry.batch
    else:
        for name in ("sample_strike_route_signs", "reset_strike_route_joints"):
            env.event_manager.get_term_cfg(name).params["reference_id"] = args.reference
        for group in ("actor", "critic"):
            for name in ("strike_phase", "strike_ref_error"):
                env.observation_manager.get_term_cfg(group, name).params["reference_id"] = args.reference
        if env._strike_reference.reference_id != args.reference:
            env._strike_reference = None
    from scripts.u20_reference_clock import ReferenceClock, expand_fixture
    from scripts.u20_relative_actions import RelativeTargets
    rate_weight = float(os.environ["U20_ABSOLUTE_RATE_WEIGHT"])
    if (rtt_gain, rate_weight) != (0.05, 0.002) or args.relative_joint_radius_deg is not None:
        raise ValueError("This comparison uses absolute position commands and the declared rate weights")
    target_scale = torch.as_tensor(position_mapping.scale_rad, device=device, dtype=torch.float32)
    target_offset = torch.as_tensor(position_mapping.offset_rad, device=device, dtype=torch.float32)
    speed_weight = float(os.environ["U20_SPEED_WEIGHT"])
    if speed_weight not in (0., .03):
        raise ValueError("Invalid speed-excess weight")
    speed_total = torch.zeros((), dtype=torch.float64, device=device)
    rate_total = torch.zeros((), dtype=torch.float64, device=device)
    radius = args.relative_joint_radius_deg
    if saved_objective is not None:
        saved_radius = saved_objective.get("relative_joint_targets", {}).get("radius_deg")
        if radius is not None and radius != saved_radius:
            raise ValueError("Relative target radius must match the evaluated checkpoint")
        radius = saved_radius
    relative = None if radius is None else RelativeTargets(position_mapping, radius, device)
    relative_trace = {}
    if not args.u20_screen or tuple(bank.ids) != ("U20",) or args.training_trajectory != "U20":
        raise ValueError("Reference timing experiment requires a U20-only screen")
    record = bank.records[0]
    intervals = (len(record.points_m) - 1) / 2
    if intervals != 19:
        raise ValueError("Expected the pinned 19-interval U20 trajectory")
    apex = float(np.argmax(np.array(record.points_m)[:, 2])) / 2
    clock = ReferenceClock(args.clock_mode, args.worlds, device, intervals, apex)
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

    if training_dr:
        nominal_anchor = torch.load(os.environ["U20_IK_BANK"], map_location="cpu", weights_only=True)["reader_nail"][0]
        pose = PoseDraws(env, env._sampled_pd500, geometry, "all5", dr_seed, nominal_anchor)
    reset_proof = {}

    def errors(step, offsets):
        ref = env._strike_reference
        head = robot.data.site_pos_w[:, robot_cfg.site_ids].squeeze(1)
        if study:
            return batch.targets(clock.step, ref._nail, offsets) - head[:, None]
        assert ref.reference_id == args.reference
        return reference_errors(points, step[:, None] * (env.step_dt / SOURCE_DT) + offsets,
                                ref._nail, head)

    def unit_phase(step):
        return clock.step / intervals if study else recorded_time_phase(step, env.step_dt, duration, wrap=phase_wrapped)

    def observe(obs, vectors=None, phase=None):
        if training_dr:
            obs = obs.clone()
            pose.hide_height(obs)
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
            # Keep the actor pending bit last for the native speed action mask.
            rate_index = 55 if group == "actor" else 56
            obs[group] = torch.cat((obs[group][:, :rate_index], (clock.rate-1.)[:, None], obs[group][:, rate_index:]), dim=-1)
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
        observation_width = (55 if preview else 43) + int(phase_enabled) + 1

        def get_latent(self, obs, masks=None, hidden_state=None):
            latent = super().get_latent(obs, masks, hidden_state)
            self.distribution.activity_mask[..., 6] = float(args.clock_mode == "learned")
            return latent

        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            if normalization is not None:
                self.obs_normalizer = TrackingNormalization(
                    self.obs_dim, phase_index=phase_indices["actor"] if phase_enabled else None)

    class TrackingCritic(CreditEventCritic):
        observation_width = critic_base_width + 12 * int(preview) + int(phase_enabled) + 1

        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            if normalization is not None:
                self.obs_normalizer = TrackingNormalization(
                    self.obs_dim, phase_index=phase_indices["critic"] if phase_enabled else None)

    agent = asdict(cfg.agent)
    initial_lr = float(os.environ["U20_FRESH_INITIAL_LR"])
    assert initial_lr == 1e-5 and agent["algorithm"]["schedule"] == "adaptive"
    agent["algorithm"]["learning_rate"] = initial_lr
    agent["actor"]["class_name"] = TrackingActor
    agent["critic"]["class_name"] = TrackingCritic
    # Retain exploration/CaT bookkeeping, without the 038 normalization freeze,
    # startup priming or deferred updates. Stock PPO updates after every step.
    agent["algorithm"]["class_name"] = RewardExplorationPPO
    if args.constraint_arm == "lag":
        from src.tasks.hammer.rl.u20_lagrangian import configure_lag, lag_costs
        configure_lag(agent)
    # Networks, optimizer and storage all see the complete observations at birth.
    runner = MjlabOnPolicyRunner(wrapped, agent, str(args.output), device)
    # Canonical networks are initialization templates only. Copy into the final
    # layers, leaving all preview and extra critic-context columns at zero.
    seed = cfg.agent.seed
    if study == "pilot":
        if cfg.env.seed != (confirmation_seeds[1] if args.evaluate else seed) or seed not in (2026110206, 2026110207):
            raise ValueError("Actual environment/agent seed mismatch")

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
    rollout_seed = cfg.env.seed
    random.seed(rollout_seed)
    np.random.seed(rollout_seed)
    torch.manual_seed(rollout_seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(rollout_seed)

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
        if (cfg.agent.num_steps_per_env != 24 or TrackingActor.observation_width != 57
                or TrackingCritic.observation_width != 57 or env.step_dt != .02):
            raise ValueError("recorded study rollout or observation dimensions differ")
        objective = dict(schema=("z1_recorded_two_term_pilot_v1" if args.pilot_two_term
                                 else "z1_recorded_tracking_objective_v1"), study=study,
            training_reference=dict(role="train", ids=list(train_bank.ids), sha256=train_bank.digest),
            manifest_sha256=MANIFEST_SHA256, production_updates=budget["ppo_updates"],
            final_checkpoint=budget["final_checkpoint"], production_worlds=1024, rollout_controls=24, seed=seed,
            sampler=dict(mode="uniform_per_world_reset", generator="dedicated_cpu", seed=seed),
            arm="preview", preview_s=list(PREVIEW_S), source_dt_s=SOURCE_DT, policy_dt_s=env.step_dt,
            observation_corruption={group: env.cfg.observations[group].enable_corruption for group in ("actor", "critic")},
            action_clip=cfg.agent.clip_actions, action_order=list(env.action_manager.active_terms),
            physics_dt_s=env.physics_dt, gain_mode=cfg.sampled_pd500_gain_mode, actions=13,
            actor_width=57, critic_width=57, actor_hidden=list(agent["actor"]["hidden_dims"]),
            critic_hidden=list(agent["critic"]["hidden_dims"]), critic_payment_context=False,
            observation_normalization=normalization,
            recorded_time_phase=dict(encoding="clamped_scalar", period="selected_record_duration",
                                     actor_index=54, critic_index=55, normalizer_transform="2*phase-1"),
            tracking_horizon=TRACKING_HORIZON, cutoff_rule="inclusive_ceil_duration_over_policy_dt",
            reward_weights={"timed_head_position": tracking_weight}, coefficient_per_m2=args.coefficient, effective_cat_delta=0.,
            finite_horizon=True, termination=dict(mode="contact", window_s=.2, timeout_s=5., reward_after_reference="zero"),
            position_action_mapping=position_mapping.metadata())
        if training_trajectory is not None:
            objective.update(single_training_trajectory=training_trajectory,
                             full_training_bank_sha256=full_train_bank_digest)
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
    if relative is not None:
        objective["relative_joint_targets"] = relative.metadata()
    objective["reference_clock"] = dict(version="kyber_substep_v2", mode=args.clock_mode,
        rate_bounds=([.5, 2.] if args.clock_mode=="learned" else [1.,1.] if args.clock_mode=="fixed1" else [.5,.5] if args.clock_mode=="half" else [.5,1.]), action_index=6,
        learned_rate_mapping="2**clamp(raw_action,-1,1)", slew_per_s=5., physics_substeps_per_control=10,
        observation_rate_minus_one={"actor":55,"critic":56}, slew_per_control=.1, first_rate_immediate=True,
        tracking_measure="actual_normalized_phase_increment", preview_offsets="reference_seconds",
        mixed_switch_at_reference_control=apex, physical_timing="unchanged")
    if tracking_budget is not None:
        objective["reward_weights"]["timed_head_position"] = tracking_budget
        objective["tracking_normalization"] = dict(mode="planned_scored_controls", budget=tracking_budget)
    if episode_reward_cap is not None:
        objective["undiscounted_episode_reward_cap"] = episode_reward_cap
    objective.update(constraint_arm=arm, cat_start_p=start_cap, cat_schedule_updates=200,
                     cat_schedule_clock="PPO rollout index 0 through 199", cat_family_ceiling_start=[start_cap,.5,.5],
                     cat_family_ceiling_final=[cat_cap,.5,.5], cat_family_order=["velocity","impulse","peak_torque"],
                     cat_first_final_ceiling_rollout=159 if arm.startswith("speedramp") else 0,
                     cat_speed_schedule="linear_0_to_159_then_hold" if arm.startswith("speedramp") else "constant", binary_return_cutoff=arm == "hard")
    objective["overspeed_continuation"] = u20_overspeed.protocol(stop_mode)
    objective["fresh_initial_learning_rate"] = initial_lr
    if torque_caps is not None:
        objective.pop("effective_cat_delta")
        objective.update(
            cat_constraint=cat_constraint,
            cat_p_max=cat_cap,
            cat_impulse_limits_nms=list(cat_params["imp_limit"]),
            cat_velocity_limit_rad_s=cat_params["limit"],
            cat_velocity_detection=cat_params["vel_detection"],
            cat_discount=(
                "max_over_velocity_and_impulse_joints" if cat_constraint == "combined"
                else "selected_constraint_max_over_joints"
            ),
        )
    if torque_caps is not None:
        objective.update(
            cat_peak_torque_limits_nm=torque_caps,
            cat_peak_torque_signal="max_absolute_transmitted_hinge_moment_per_control",
            cat_discount="physical_max_with_local_command_startup_aggregation",
        )
    impulse_owner = (TimedImpulseReward(args.worlds, device, tracking_weight=tracking_weight,
                                        tracking_budget=tracking_budget, **impulse_config)
                     if impulse_config is not None else None)
    if impulse_config is not None:
        tracker = env._hammer_first_strike
        if tracker._finalize_on_depth or tracker._window != round(.05 / env.physics_dt):
            raise ValueError("Impulse objective requires an unshortened first50ms window")
        top_gate = (
            saved_objective.get("impulse_contact_gate") == "first_physical_nail_top"
            if saved_objective is not None
            else os.environ.get("Z1_IMPULSE_TOP_CONTACT", "1") == "1"
        )
        if episode_reward_cap is not None and not top_gate:
            raise ValueError("The unit-budget sweep requires the nail-top payout gate")
        if top_gate:
            from src.tasks.hammer.mdp.impulse_top_contact import ImpulseTopContact
            tracker.impulse_top_contact = ImpulseTopContact(env)
            objective["impulse_contact_gate"] = "first_physical_nail_top"
        elif args.evaluate:
            from src.tasks.hammer.mdp.impulse_top_contact import ImpulseTopContact
            tracker.impulse_top_observer = ImpulseTopContact(env)

        objective["impulse_reward"] = impulse_config
        if "beta" in impulse_config:
            objective["impulse_reference_provenance"] = "explicit_beta"
        else:
            objective["impulse_reference_provenance"] = (
                "u22_apex_local_cpu_2ms_candidate_not_gpu_qualified"
                if impulse_config["reference_ns"] == LEGACY_IMPULSE_REFERENCE_NS else "explicit_reference")
        if study:
            objective["termination"]["reward_after_reference"] = "tracking_zero_impulse_only"
        objective["reward_weights"]["first_J50"] = impulse_config["weight"]
        objective["impulse_measurement"] = "first_50ms_onset_inclusive_physics_rate_no_depth_cutoff"
        objective["impulse_payment"] = "once_at_first_control_boundary_at_or_after_deadline_no_extra_dt"
    if os.environ.get("Z1_STRIKE_ACCURACY") == "1":
        accuracy_spec = dict(weight=float(os.environ["Z1_ACCURACY_WEIGHT"]), half_credit_m=.006,
            k_strike_m_minus2=math.log(2)/.006**2, formulation="location_only",
            face="compiled_hull_all_active_facets_axial_gt_2_transverse", witness_tolerance_m=1e-5,
            latch="first_actual_hammer_nail_including_ineligible", payment="first_contact_control_step_once_including_terminal_no_dt")
        if not args.evaluate or "strike_accuracy" in (saved_objective or {}):
            objective["strike_accuracy"] = accuracy_spec
            objective["reward_weights"]["strike_accuracy"] = accuracy_spec["weight"]
    if args.constraint_arm == "lag":
        objective["ppo_lagrangian"] = runner.alg.contract()
    from src.tasks.hammer.mdp.trackability import joint_trackability_cost
    rtt = env.reward_manager.get_term_cfg("r_tt")
    assert rtt.func is command_cost and rtt.weight == -1. and rtt.params["k_tt"] == rtt_gain
    assert env.step_dt == .02
    rtt_total = torch.zeros((), dtype=torch.float64, device=device)
    objective["command_tracking"] = dict(term="r_tt", k_tt=rtt.params["k_tt"], weight=rtt.weight,
        effective_cost_coefficient=-rtt.weight * rtt.params["k_tt"] * env.step_dt,
        units="rad^2", reduction="sum_over_joint1_to_joint6", period_s=env.step_dt,
        samples="applied_PD_target_and_post_step_position_before_reset",
        cat="negative_reward_retained_in_full")
    objective["action_rate_penalty"] = dict(weight=rate_weight, reduction="sum_over_6_joints",
        coordinates="executed_PD_target_radians_divided_by_each_joint_half_range",
        prior="previous_executed_target_or_reset_hold_pose", period_s=.02, extra_dt=False,
        cat="negative_reward_retained_in_full")
    from scripts import soft_command_rate
    command_final = float(os.environ["U20_COMMAND_RATE_PMAX"])
    assert command_final == .25
    startup_mode = os.environ["U20_STARTUP_AGGREGATION"]
    assert startup_mode in ("max", "survival")
    objective["command_rate_cat"] = dict(
        threshold_rad_s=soft_command_rate.LIMIT_RAD_S, period_s=.020, start_pmax=command_final,
        final_pmax=command_final, first_final_rollout=0, applied_to="per-joint executed target change",
        prior="previous executed target or restored RSI/reset hold", hard_target_clamp=False,
        normalization="independent per-joint batch-max EMA; fresh EMA during evaluation",
        combine="maximum after the startup window; physical terms always use maximum",
        startup=dict(controls=soft_command_rate.STARTUP_CONTROLS, start_pmax=.25, final_pmax=.50,
                     first_final_rollout=159, combine=startup_mode))
    if rate_weight:
        objective["action_rate_penalty"].update(nominal_magnitude=.0043,
            coefficient_source="U20 0.9 / 19 / 11 rounded", coefficient_multiplier=1.)
    if rate_weight == .002:
        objective["action_rate_penalty"].update(nominal_magnitude=.1, coefficient_source="DynaRetarget Table IV",
            coefficient_multiplier=env.step_dt)
    from scripts.speed_families import fixed_velocity
    startup_scale = float(os.environ["U20_STARTUP_SCALE"])
    assert startup_scale in (0., .95)
    objective["velocity_cat_normalization"] = dict(
        mode="fixed_excess_scale", excess_scale_rad_s=1.,
        startup=dict(controls=soft_command_rate.STARTUP_CONTROLS,
                     rational_scale_rad_s=startup_scale or None, ceiling=1. if startup_scale else .90),
        applied_to="positive per-joint 2ms peak excess above the speed limit")
    speed_limit = objective["cat_velocity_limit_rad_s"]
    if speed_weight:
        objective["speed_excess_penalty"] = dict(weight=speed_weight, limit_rad_s=speed_limit,
            input="per_joint_max_abs_actual_velocity_over_physics_substeps", reduction="sum_over_6_joints",
            formula="weight * sum(relu(peak_speed / limit - 1)^2)", extra_dt=False,
            timing="every_control_before_reset", cat="negative_reward_retained_in_full")
    from scripts.phase_sampler import UniformFrames, HalfZeroFrames
    zero_share = float(os.environ["U20_EXACT_ZERO_SHARE"])
    if zero_share not in (0., .5):
        raise ValueError("Unexpected frame-zero branch probability")
    from scripts.reset_runtime import ReferenceStarts
    bank_path = Path(os.environ["U20_IK_BANK"])
    if hashlib.sha256(bank_path.read_bytes()).hexdigest() != "d959610f473a8ff4f3879d020fa414f7860374e430ac2e2044f012b456716fe7":
        raise RuntimeError("U20 reference state bank drift")
    objective["reference_state_initialization"] = dict(
        training="uniform_precontact_IK", evaluation="frame_zero",
        frames=[0,170], physics_dt_s=.002, probability_per_frame=1/171,
        sampler_seed=seed, state_bank_sha256="d959610f473a8ff4f3879d020fa414f7860374e430ac2e2044f012b456716fe7")
    if zero_share:
        metadata = objective["reference_state_initialization"]
        del metadata["probability_per_frame"]
        metadata.update(training="half_zero_half_uniform_precontact_IK", zero_branch_probability=.5,
                        uniform_branch_frames=[0,170], frame_zero_probability=.5+.5/171)
    objective["domain_randomization"] = dict(
        training_factor="all5", active_factors=list(FACTORS["all5"]), training_draw_seed=seed,
        nail_preview="translated_xy_hidden_height", nail_contact="physical_top")
    objective["shared_encoder"] = encoder.METADATA
    starts = None
    if not args.evaluate:
        sampler = (HalfZeroFrames if zero_share else UniformFrames)(171, seed, device)
        starts = ReferenceStarts(bank_path, env, clock, env._sampled_pd500, geometry, sampler)
        start_counts = torch.zeros(171, device=device, dtype=torch.long)
    if study and saved_objective is not None and (saved_objective != objective or saved_timing != execution_timing):
        raise ValueError("Checkpoint training objective differs from the approved study")
    captured = {}
    from scripts.curriculum import PHASES, add_phase_counts
    from scripts.speed_families import NAMES, COLUMNS, FamilyLedger, select_delta
    family_ledger = FamilyLedger(device)
    command_credit = soft_command_rate.Credit(device)
    command_caps = []
    family_caps_history = []
    phase_history = []
    phase_counts = torch.zeros((len(PHASES), 3), dtype=torch.float64, device=device)
    control_index = 0
    cap_history = []
    applied_history = []
    applied = torch.zeros(2, dtype=torch.float64, device=device)
    survival = torch.ones(args.worlds, dtype=torch.float64, device=device)
    credit_history = []
    window_counts = torch.zeros(7, dtype=torch.float64, device=device)
    terminal_counts = {"contact": 0, "reference_exhausted": 0, "time_out": 0}
    stop_ledger = u20_overspeed.Ledger(device)
    reset_idx = env._reset_idx
    metrics = env.metrics_manager.compute
    hook = env.metrics_manager.cfg["cat_soft"].func
    from src.tasks.hammer.cat.constraint_manager import CaT
    command_normalizer = CaT(tau=hook._cat.tau, min_p=0., device=device)
    combined_channels = ("velocity", "impulse")
    if torque_caps is not None:
        combined_channels += ("peak_torque",)

    if study:
        phase_equivalents = torch.zeros((), device=device, dtype=torch.float64)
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
            if torque_caps is not None:
                moment = torque_reader.vector(env.sim.data.sensordata)
                torque = torque_reader.axial(moment).abs()
                torch.maximum(peak_hinge_torque, torque, out=peak_hinge_torque)
            if args.smoke:
                if controller.gain_mode != "fixed" or not torch.equal(controller.applied_kp, controller.arm_kp.expand_as(controller.applied_kp)) or not torch.equal(controller.applied_kd, controller.arm_kd.expand_as(controller.applied_kd)):
                    raise ValueError("Fixed gains changed during runtime preflight")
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
        if torque_caps is not None:
            margin = peak_hinge_torque - torque_limits
            hook._cat.add("joint_peak_torque_excess", margin, max_p=.5)
        result = metrics(*a, **kw)
        # Refresh derived positions before reading the terminal state.
        env.sim.forward()
        if relative is not None and relative_trace:
            requested = controller.requested_joint_position
            torch.testing.assert_close(requested, relative_trace["relative_target"], atol=8e-7, rtol=0)
            torch.testing.assert_close(controller.applied_joint_position, requested, atol=0, rtol=0)
            captured.update(relative_trace)
            captured["relative_applied_joint_target"] = controller.applied_joint_position.clone()
        captured["vectors"] = errors(env.episode_length_buf, frame_offsets)
        error = captured["vectors"][:, 0]
        cutoff = batch.cutoffs() if study else tracking_cutoff
        captured["step"] = env.episode_length_buf.clone()
        captured.update(clock_phase=(clock.step / intervals).clone(), clock_progress=clock.progress.clone(),
                        clock_rate=clock.rate.clone(), clock_desired_rate=clock.desired.clone(),
                        clock_mean_rate=clock.mean_rate.clone(), clock_action=clock.action.clone())
        captured["reference_endpoint"] = (clock.step >= intervals) & (clock.progress > 0)
        if study:
            captured.update(clip_index=batch.clip_index, cutoff=cutoff, terminated=env.reset_terminated.clone(),
                            truncated=env.reset_time_outs.clone(),
                            head_m=robot.data.site_pos_w[:, robot_cfg.site_ids].squeeze(1).clone(),
                            target_m=batch.targets(clock.step, geometry._nail, [0.])[:, 0],
                            clock_original_target_m=batch.targets(captured["step"], geometry._nail, [0.])[:, 0],
                            q_rad=env.sim.data.qpos[:, controller.qids[controller.ids]].clone(),
                            qvel_rad_s=env.sim.data.qvel[:, controller.vids[controller.ids]].clone())
            if not args.evaluate:
                training_telemetry.finish_control(captured["clip_index"])
            phase_equivalents.add_(clock.progress.sum(dtype=torch.float64))
            ones = torch.ones_like(cutoff)
            exposure.scatter_add_(1, captured["clip_index"].expand(3, -1),
                                  torch.stack(((captured["step"] == 1).long(), ones, (clock.progress > 0).long())))
        captured["reference_exhausted"] = (
            env.termination_manager.get_term("reference_exhausted").clone()
            if termination == "reference" else torch.zeros_like(env.reset_time_outs))
        captured["contact_termination"] = env.termination_manager.get_term("nail_driven").clone()
        captured["time_out"] = env.termination_manager.get_term("time_out").clone()
        captured["overspeed_peak"] = hook._substep_tracker(env).peak_qv.clone()
        if use_speed_stop:
            captured["overspeed_stop"] = env.termination_manager.get_term("u20_overspeed").clone()
        captured["error_m"] = error.norm(dim=-1)
        if impulse_owner is None:
            captured["reward"] = tracking_reward(error, env.step_dt, args.coefficient,
                                                 step=captured["step"], clip_steps=cutoff,
                                                 tracking_weight=tracking_weight, tracking_budget=tracking_budget)
            if args.pilot_two_term:
                captured.update(tracking_reward=captured["reward"], impulse_reward=torch.zeros_like(captured["reward"]),
                                impulse_due=torch.zeros_like(captured["step"], dtype=torch.bool))
        else:
            captured.update(impulse_owner(env, error, clip_steps=cutoff, coefficient=args.coefficient))
            tracked = tracking_budget * clock.progress * torch.exp(-args.coefficient * error.square().sum(-1))
            captured["tracking_reward"] = tracked
            current_target = controller.applied_joint_position
            if args.smoke or args.evaluate:
                torch.testing.assert_close(current_target, captured["rate_expected_target_rad"], atol=8e-7, rtol=0.)
                captured["rate_target_rad"] = current_target.clone()
            squared_rate = ((current_target - captured["rate_prior_target_rad"]) / target_scale).square().sum(-1)
            captured["rate_cost"] = rate_weight * squared_rate
            rate_total.add_(captured["rate_cost"].sum(dtype=torch.float64))
            captured["rtt_cost"] = -rtt.weight * env.step_dt * rtt.func(env, **rtt.params)
            if args.smoke or args.evaluate:
                physical_error = current_target - captured["q_rad"]
                torch.testing.assert_close(captured["rtt_cost"], (.02 * rtt_gain) * physical_error.square().sum(-1))
            peak_speed = hook._substep_tracker(env).peak_qv_joint
            captured["speed_cost"] = speed_weight * (peak_speed.abs() / speed_limit - 1.).clamp_min(0.).square().sum(-1)
            speed_total.add_(captured["speed_cost"].sum(dtype=torch.float64))
            rtt_total.add_(captured["rtt_cost"].sum(dtype=torch.float64))
            captured["reward"] = tracked + captured["impulse_reward"] - (captured["rtt_cost"] + captured["rate_cost"] + captured["speed_cost"])
            captured["impulse_paid"] = impulse_owner.paid.clone()
            captured["impulse_censored"] = (env.reset_time_outs & env._hammer_first_strike.started
                                             & ~impulse_owner.paid).clone()
        if phase_enabled:
            captured["recorded_time_phase"] = unit_phase(captured["step"])
        if args.evaluate:
            index = 199  # Evaluate every checkpoint at the full graded ceiling.
            schedule_updates = 200
        else:
            index = control_index // 24
            schedule_updates = updates if args.smoke else 200
        cap = ceiling(arm, index, schedule_updates)
        captured["active_ceiling"] = torch.tensor(cap, device=device)
        captured["strike_seen_before_reset"] = env._hammer_first_strike.started.clone()
        margins = hook._cat.raw_constraints
        captured["constraint_excess"] = {f"joint_{name}_excess": margins[f"joint_{name}_excess"].clone()
                                         for name in combined_channels}
        candidates = apply_constraint(arm, hook._cat.probs, captured["constraint_excess"], cap)
        captured["native_velocity_candidate"] = candidates["velocity"]
        fixed_velocity(candidates, margins["joint_velocity_excess"], cap)
        velocity = candidates["velocity"]
        effective_velocity_cap = torch.full_like(velocity, cap)
        if startup_scale:
            excess = margins["joint_velocity_excess"].clamp_min(0.).amax(-1)
            early = captured["step"] <= soft_command_rate.STARTUP_CONTROLS
            candidates["velocity"] = torch.where(early, excess / (startup_scale + excess), velocity)
            effective_velocity_cap.masked_fill_(early, 1.)
            candidates["combined"] = torch.stack([candidates[name] for name in combined_channels]).amax(0)
        captured["effective_velocity_ceiling"] = effective_velocity_cap
        captured["cat_delta_candidates"] = candidates
        startup_cap = soft_command_rate.startup_ceiling(index, schedule_updates)
        startup = captured["step"] <= soft_command_rate.STARTUP_CONTROLS
        command_cap = torch.where(startup, current_target.new_tensor(startup_cap),
                                  current_target.new_tensor(command_final))
        rate, command = soft_command_rate.candidate(command_normalizer, current_target,
                                                    captured["rate_prior_target_rad"], env.step_dt, command_cap)
        captured.update(command_rate_rad_s=rate, command_rate_pmax=command_cap, command_is_startup=startup,
                        command_delta_candidate=command, cat_delta_without_command=candidates["combined"],
                        command_rate_normalizer_rad_s=command_normalizer.running_maxes[soft_command_rate.COMMAND_KEY].clone())
        if not args.evaluate and control_index % 24 == 0:
            command_caps.append(startup_cap)
        if args.smoke:
            for name in combined_channels:
                violation = (margins[f"joint_{name}_excess"] > 0).any(dim=1)
                torch.testing.assert_close(candidates[name] > 0, violation if cap else torch.zeros_like(violation))
        if args.evaluate:
            captured["joint_peak_transmitted_torque_nm"] = peak_hinge_torque.clone()
        elif control_index % 24 == 0:
            velocity_upper_bound = 1. if startup_scale else cap
            cap_history.append(soft_command_rate.combined_ceiling(max(velocity_upper_bound, .50), startup_cap, startup_mode))
            family_caps_history.append([velocity_upper_bound, .50, .50])
        if args.evaluate:
            strike = env._hammer_first_strike
            geometry_gate = getattr(strike, "impulse_top_contact", None)
            if geometry_gate is None:
                geometry_gate = getattr(strike, "impulse_top_observer", None)
            if geometry_gate is not None:
                captured["top_contact_seen"] = geometry_gate.seen.clone()
                captured["top_contact_valid"] = geometry_gate.valid.clone()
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
                    for key in tuple(f"joint_{name}_excess" for name in combined_channels)
                },
            )
            if study:
                captured.update(effort_saturation_count=saturation.clone(), torque_peak_nm=torque_peak.clone())
        return result

    def verify_pre_reset(ids):
        checked_ids = ids[env.episode_length_buf[ids] > 0]
        if "step" in captured and len(checked_ids):
            torch.testing.assert_close(env.episode_length_buf[checked_ids], captured["step"][checked_ids])
            live_error = errors(env.episode_length_buf, frame_offsets)[checked_ids, 0]
            tracking = tracking_reward(live_error, env.step_dt, args.coefficient,
                                       step=env.episode_length_buf[checked_ids],
                                       clip_steps=captured["cutoff"][checked_ids] if study else tracking_cutoff,
                                       tracking_weight=tracking_weight, tracking_budget=tracking_budget)
            tracking = tracking_budget * clock.progress[checked_ids] * torch.exp(-args.coefficient * live_error.square().sum(-1))
            if impulse_owner is None:
                torch.testing.assert_close(captured["reward"][checked_ids], tracking)
            else:
                torch.testing.assert_close(captured["tracking_reward"][checked_ids], tracking)
                torch.testing.assert_close(captured["reward"][checked_ids], tracking + captured["impulse_reward"][checked_ids] - (captured["rtt_cost"][checked_ids] + captured["rate_cost"][checked_ids] + captured["speed_cost"][checked_ids]) + captured.get("accuracy_reward", torch.zeros_like(captured["reward"]))[checked_ids])
        clock.reset(ids)
        result = reset_idx(ids)
        if starts is not None and len(ids):
            frames = sampler.sample(len(ids))
            starts.restore(ids, frames)
            start_counts.add_(torch.bincount(frames, minlength=171))
            if args.smoke:
                torch.testing.assert_close(env.sim.data.qvel[ids], starts.bank["qvel"][frames])
                torch.testing.assert_close(controller.applied_joint_position[ids], starts.bank["previous_target"][frames])
                assert not env._hammer_first_strike.started[ids].any() and not env.episode_length_buf[ids].any()
        if training_dr and len(ids):
            pose.restore(ids, frames)
            frames_reset = frames
            if args.smoke and not args.evaluate and len(reset_proof)<2:
                for kind,mask in (("frame_zero",frames_reset==0),("moving",frames_reset>0)):
                    relevant=ids[mask]
                    if kind not in reset_proof and len(relevant):
                        ix=relevant[:min(8,len(relevant))]
                        env.sim.forward()
                        physical=env.sim.data.site_xpos[ix,pose.nail_site]
                        expected=nominal_anchor.to(device) + (env._u20_nail_draw[ix] if "nail" in enabled else 0)
                        torch.testing.assert_close(physical,expected.expand_as(physical),atol=2e-6,rtol=0.)
                        torch.testing.assert_close(pose.actual_q[ix]-pose.base_q[ix],pose.draw_q[ix],atol=2e-7,rtol=0.)
                        if "initial_q" in enabled: assert pose.draw_q[ix].abs().max()>.001
                        anchor=geometry._nail[ix]
                        torch.testing.assert_close(anchor,expected.expand_as(physical) - (env._u20_nail_draw[ix]*physical.new_tensor([0,0,1]) if "nail" in enabled else 0),atol=2e-6,rtol=0.)
                        reset_proof[kind]=dict(world=ix.tolist(),frame=pose.frames[ix].tolist(),q_delta=pose.draw_q[ix].tolist(),
                            physical_site_m=physical.tolist(), visible_target_anchor_m=anchor.tolist(),physics=physics_receipt(env,ix))
        if impulse_owner is not None:
            impulse_owner.reset(ids)
        return result

    probe_fields = ("controls", "speed_crossings", "command_crossings", "command_masked_by_max",
                    "product_delta_increase_sum")
    startup_probe = torch.zeros((soft_command_rate.STARTUP_CONTROLS, 2, len(probe_fields)),
                                dtype=torch.float64, device=device) if args.smoke else None

    def timed_step(actions):
        nonlocal control_index
        if study and args.evaluate:
            saturation.zero_()
            torque_peak.zero_()
            captured["action_clip_count"] = (actions.abs() > cfg.agent.clip_actions).long()
        elif study:
            training_telemetry.begin_control(actions)
        if torque_caps is not None:
            peak_hinge_torque.zero_()
        previous_target = controller.applied_joint_position.clone()
        captured["rate_prior_target_rad"] = previous_target
        delivered_actions = actions.clone()
        if args.smoke or args.evaluate:
            captured["rate_expected_target_rad"] = target_offset + target_scale * delivered_actions[:, :6].clamp(-1., 1.)
            captured["rate_start_q_rad"] = env.sim.data.qpos[:, controller.qids[controller.ids]].clone()
        first = (env.episode_length_buf == 0)
        frame_zero = (clock.step == 0)
        if startup_probe is not None:
            initial_frame_zero = (pose.frames == 0).clone()
        seen_before = env._hammer_first_strike.started.clone()
        clock.advance(actions[:, 6])
        physical_actions = delivered_actions
        physical_actions[:, 6] = 0.  # Fixed impedance ignores this gain channel.
        if relative is not None:
            current = env.sim.data.qpos[:, controller.qids[controller.ids]]
            motor_command, target, ideal = relative.convert(current, actions[:, :6])
            physical_actions[:, :6] = motor_command
            if args.evaluate or args.smoke:
                relative_trace.update(relative_start_q=current.clone(), relative_raw_action=actions[:, :6].clone(),
                                      relative_target=target, relative_prelimit_target=ideal)
        limit = u20_overspeed.threshold(control_index // 24, strict_stop_smoke)
        if use_speed_stop:
            env._u20_overspeed_limit = limit
        obs, raw, dones, extras = step(physical_actions)
        reward = captured["reward"].reshape_as(raw)
        extras = dict(extras)
        delta = select_delta(extras, runner.alg.DELTA_KEY, captured["cat_delta_candidates"],
                             captured["active_ceiling"], captured["native_velocity_candidate"])
        delta = soft_command_rate.combine(delta, captured["command_delta_candidate"],
                                          captured["command_is_startup"], startup_mode)
        extras[runner.alg.DELTA_KEY] = delta
        captured["cat_delta_applied"] = delta.clone()
        if startup_probe is not None:
            physical = captured["cat_delta_without_command"]
            command = captured["command_delta_candidate"]
            startup_age = captured["step"]
            product_increase = torch.minimum(command, physical) * (1. - torch.maximum(command, physical))
            probes = torch.stack((torch.ones_like(first), captured["overspeed_peak"] > speed_limit,
                                  (captured["command_rate_rad_s"] > soft_command_rate.LIMIT_RAD_S).any(-1),
                                  (command > 0) & (command <= physical), product_increase), dim=1)
            for age_index in range(soft_command_rate.STARTUP_CONTROLS):
                age = startup_age == age_index + 1
                for branch, mask in enumerate((initial_frame_zero, ~initial_frame_zero)):
                    startup_probe[age_index, branch] += (probes * (age & mask)[:, None]).sum(0, dtype=torch.float64)
        if torque_caps is not None:
            terminal_counts["cat_nonzero_steps"] = terminal_counts.get("cat_nonzero_steps", 0) + int((delta > 0).sum())
            terminal_counts["cat_max_delta"] = max(terminal_counts.get("cat_max_delta", 0.), float(delta.max()))
            terminal_counts["cat_delta_sum"] = terminal_counts.get("cat_delta_sum", 0.) + float(delta.sum())
            terminal_counts["cat_world_steps"] = terminal_counts.get("cat_world_steps", 0) + delta.numel()
            if cat_constraint == "combined":
                candidates = captured["cat_delta_candidates"]
                is_max = torch.stack([candidates[name] == delta for name in combined_channels])
                unique = is_max.sum(dim=0) == 1
                for index, name in enumerate(combined_channels):
                    key = f"cat_{name}_dominant_steps"
                    terminal_counts[key] = terminal_counts.get(key, 0) + int((is_max[index] & unique).sum())
            elif args.smoke:
                other = "velocity" if cat_constraint == "impulse" else "impulse"
                unselected = captured["cat_delta_candidates"][other]
                terminal_counts["cat_unselected_only_steps"] = (
                    terminal_counts.get("cat_unselected_only_steps", 0)
                    + int(((unselected > 0) & (delta == 0)).sum())
                )
            extras["log"] = {**extras.get("log", {}), "CaT/AppliedDeltaMean": delta.mean()}

        if not args.evaluate:
            peak = captured["overspeed_peak"]
            actual_stop = captured["overspeed_stop"] if use_speed_stop else torch.zeros_like(first)
            expected_stop = peak > limit if use_speed_stop else torch.zeros_like(first)
            torch.testing.assert_close(actual_stop, expected_stop)
            assert not (actual_stop & ~(dones.reshape(-1).bool() & captured["terminated"])).any()
            if args.smoke:
                assert not (actual_stop & captured["time_out"]).any()
            stop_ledger.add(peak, first, frame_zero, actual_stop, limit)
            family_ledger.add(captured["cat_delta_candidates"], captured["effective_velocity_ceiling"])
            command_credit.add(first, frame_zero, captured["command_rate_rad_s"], captured["command_delta_candidate"],
                               captured["cat_delta_without_command"], delta)
            add_phase_counts(phase_counts, delta, first, frame_zero, seen_before, captured['strike_seen_before_reset'])
            # Survival from the physical reset through the payout control, including its delta.
            survival.mul_(1. - delta.to(torch.float64))
            due = captured["impulse_due"]
            positive = captured["impulse_reward"] > 0
            window_counts[0] += due.sum()
            window_counts[1] += positive.sum()
            window_counts[2] += (survival * captured["impulse_reward"]).sum()
            window_counts[3] += captured["impulse_reward"].sum()
            window_counts[4] += (dones.reshape(-1).bool() & captured["contact_termination"]).sum()
            window_counts[5] += (delta == 1).sum()
            window_counts[6] += delta.sum()
            applied[0] = torch.maximum(applied[0], delta.max())
            applied[1] += ((delta > 0) & (delta < cap_history[-1] - 1e-7)).sum()
            survival[dones.reshape(-1).bool()] = 1.
            control_index += 1
            if control_index % 24 == 0:
                stop_ledger.finish_rollout()
                family_ledger.finish_rollout()
                command_credit.finish_rollout()
                phase_history.append(phase_counts.tolist())
                phase_counts.zero_()
                applied_history.append(applied.tolist())
                applied.zero_()
                credit_history.append(window_counts.tolist())
                window_counts.zero_()
        if args.constraint_arm == "lag":
            extras.update(lag_costs(captured["constraint_excess"]))
        extras[runner.alg.R_POS_KEY] = (captured["tracking_reward"] + captured["impulse_reward"]).reshape_as(raw)
        if impulse_owner is not None:
            extras["log"] = dict(extras.get("log", {}))
            for name in ("tracking_reward", "impulse_reward", "rtt_cost", "rate_cost", "speed_cost", "reward"):
                extras["log"]["Task/" + name] = captured[name].mean()
            terminal_counts["censored_impulse_payments"] = terminal_counts.get("censored_impulse_payments", 0) + int(captured["impulse_censored"].sum())
        if impulse_owner is not None:
            terminal_counts["impulse_payouts"] = terminal_counts.get("impulse_payouts", 0) + int(captured["impulse_due"].sum())
            if args.smoke and episode_reward_cap is not None:
                terminal_counts["positive_impulse_steps"] = terminal_counts.get("positive_impulse_steps", 0) + int((captured["impulse_reward"] > 0).sum())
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
                if starts is None:
                    expected[ended] = reset_previews(batch.clip_index[ended], geometry._nail[ended]) - head[:, None]
                    phase[ended] = 0.
                else:
                    expected[ended] = batch.targets(clock.step, geometry._nail, frame_offsets)[ended] - head[:, None]
                    phase[ended] = clock.step[ended] / intervals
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
    if os.environ.get("Z1_STRIKE_ACCURACY") == "1":
        (args.output / "strike-accuracy.json").write_text(json.dumps(accuracy_spec, indent=2))
    (args.output / "configured-seeds.json").write_text(json.dumps(dict(index=args.seed_index, agent=seed, environment=cfg.env.seed)))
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
                            training_run=training_run, evaluation_seed=rollout_seed,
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
            context = dict(assignment=[bank.ids[i] for i in assignment],
                           observations={k: obs[k].detach().cpu().tolist() for k in ("actor", "critic")},
                           nail=geometry._nail.detach().cpu().tolist())
            (args.output / "initial-context.json").write_text(json.dumps(context, sort_keys=True))
        if study:
            def normalizers():
                return {name: cpu_snapshot(getattr(runner.alg, name).obs_normalizer.state_dict())
                        for name in ("actor", "critic")}
            before_normalizers = normalizers()
            for state in before_normalizers.values():
                if int(state["count"]) != u20_overspeed.PARENT_SAMPLES + training_run["updates"] * training_run["worlds"] * 24:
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
            summary = summarize_study(trace, bank, initial_error, seed=rollout_seed,
                                      tracking_weight=tracking_weight, tracking_budget=tracking_budget)
            summary["native_tracking_metrics_scope"] = "legacy physical-time prefix; use progress-aware clock analysis"
            summary["frozen_actor_critic_normalizers"] = True
            if "accuracy_reward" in trace[0]:
                for ep in summary["episodes"]:
                    w = ep["world"]
                    samples = [t for t in trace if bool(t["active"][w])]
                    last = samples[-1]
                    radial = float(last["accuracy_radial_m"][w])
                    valid = bool(last["accuracy_valid"][w])
                    ep.update(accuracy_event_present=bool(last["accuracy_seen"][w]),
                        accuracy_verified_contact=valid,
                        accuracy_radial_mm=radial*1000 if math.isfinite(radial) else None,
                        accuracy_centered=math.isfinite(radial) and radial <= .006,
                        accuracy_reward=sum(float(t["accuracy_reward"][w]) for t in samples),
                        accuracy_nail_witness_m=last["accuracy_nail_witness"][w].tolist() if math.isfinite(radial) else None,
                        accuracy_hammer_witness_m=last["accuracy_hammer_witness"][w].tolist() if math.isfinite(radial) else None)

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

    save = runner.save
    def save_milestone(filename, infos=None):
        if not study:
            return save(filename, infos)
        counts = [int(model.obs_normalizer.count) for model in (runner.alg.actor, runner.alg.critic)]
        denominator = args.worlds * 24
        if counts[0] != counts[1]:
            raise ValueError("Snapshot normalizer exposure is not complete PPO updates")
        samples = counts[0] - u20_overspeed.PARENT_SAMPLES
        assert samples >= 0 and samples % denominator == 0
        completed = samples // denominator
        milestones = (1, 200) if args.u20_screen else (1, 500, 1000, 1500)
        if completed not in milestones:
            return
        if completed == 1 and not args.smoke:
            return
        if Path(filename).name != f"model_{completed - 1}.pt":
            raise ValueError("Checkpoint filename and completed-update exposure disagree")
        actual_run = dict(training_run, updates=completed)
        save(filename, {**(infos or {}), "optimized_objective": objective,
                        "execution_timing": execution_timing, "training_run": actual_run,
                        "planned_training_run": training_run,
                        "snapshot_evidence": dict(completed_updates=completed,
                            normalizer_count=counts[0], rollout_controls=24,
                            expected_iteration=completed-1)})
    runner.save = save_milestone
    process = runner.alg.process_env_step

    def check_reward(obs, reward, dones, extras):
        index = runner.alg.storage.step
        expected = captured["reward"].clone()
        delta = extras[runner.alg.DELTA_KEY].reshape(-1)
        positive = captured["tracking_reward"] + captured["impulse_reward"]
        torch.testing.assert_close(extras[runner.alg.R_POS_KEY].reshape(-1), positive)
        expected = (1. - delta) * positive - (captured["rtt_cost"] + captured["rate_cost"] + captured["speed_cost"])
        if torque_caps is not None:
            assert torch.isfinite(delta).all() and (delta >= 0).all() and (delta <= cap_history[-1] + 1e-7).all()
            physical = captured["cat_delta_candidates"][cat_constraint]
            command = captured["command_delta_candidate"]
            expected_delta = torch.maximum(physical, command)
            if startup_mode == "survival":
                product = 1. - (1. - physical) * (1. - command)
                expected_delta = torch.where(captured["command_is_startup"], product, expected_delta)
            torch.testing.assert_close(delta, expected_delta)
        counts = [model.obs_normalizer.count.clone() for model in (runner.alg.actor, runner.alg.critic)]
        assert "time_outs" not in extras, "Finite-horizon episodes must not bootstrap PPO returns"
        process(obs, reward, dones, extras)
        if args.constraint_arm == "lag":
            torch.testing.assert_close(runner.alg.costs[index], extras["cmdp_costs"], rtol=0, atol=0)
        for model, count in zip((runner.alg.actor, runner.alg.critic), counts):
            torch.testing.assert_close(model.obs_normalizer.count, count + args.worlds)
        torch.testing.assert_close(runner.alg.storage.soft_dones[index].reshape(-1), delta)
        torch.testing.assert_close(runner.alg.storage.rewards[index].reshape(-1), expected)
        torch.testing.assert_close(runner.alg.storage.dones[index].reshape(-1).bool(), dones.reshape(-1).bool())

    runner.alg.process_env_step = check_reward
    # The vector wrapper's construction reset preceded installation of the training reset hook.
    assert runner.current_learning_iteration == 0
    assert not runner.alg.optimizer.state
    assert all(group["lr"] == initial_lr for group in runner.alg.optimizer.param_groups)
    initial = u20_overspeed.models_receipt(runner.alg)
    assert initial["normalizer_samples"] == [u20_overspeed.PARENT_SAMPLES] * 2
    (args.output / "fresh-initial.json").write_text(json.dumps(initial, sort_keys=True))
    algorithm = runner.alg
    assert algorithm.schedule == "adaptive" and algorithm.desired_kl == .01

    def record_first_adam(optimizer, _args, _kwargs):
        actual_lr = optimizer.param_groups[0]["lr"]
        assert not optimizer.state and actual_lr == algorithm.learning_rate == initial_lr
        (args.output / "first-adam.json").write_text(json.dumps(dict(
            initial_lr=initial_lr, actual_lr=actual_lr, schedule=algorithm.schedule,
            target_kl=algorithm.desired_kl, completed_updates=runner.current_learning_iteration)))
        actions = algorithm.storage.actions.detach().contiguous().cpu().numpy()
        checksum = hashlib.sha256(actions.tobytes()).hexdigest()
        (args.output / "first-rollout-actions.txt").write_text(checksum + "\n")
        if args.smoke:
            torch.save(torch.from_numpy(actions.copy()), args.output / "first-rollout-actions.pt")
        first_step_hook.remove()

    first_step_hook = algorithm.optimizer.register_step_pre_hook(record_first_adam)
    wrapped.reset()
    runner.learn(updates)
    if startup_probe is not None:
        (args.output / "startup-probe.json").write_text(json.dumps(dict(
            fields=probe_fields, strata=["frame_zero", "moving_rsi"], rollout=startup_probe.tolist())))
    (args.output / "overspeed-training.json").write_text(json.dumps(stop_ledger.history, allow_nan=False))
    if args.smoke:
        assert set(reset_proof) == {"frame_zero", "moving"}
        (args.output / "dr-reset-proof.json").write_text(json.dumps(reset_proof, allow_nan=False))
    (args.output / "reference-starts.json").write_text(json.dumps(dict(
        counts_by_physics_frame=start_counts.tolist(), evaluation_start_frame=0, **({"frame_zero_probability": .5+.5/171} if zero_share else {"probability_per_frame": 1/171}))))
    if args.constraint_arm == "lag":
        assert len(runner.alg.history) == updates
        (args.output / "lag-training.json").write_text(json.dumps(runner.alg.history, indent=2, allow_nan=False))
    assert control_index == updates * 24 and len(cap_history) == len(credit_history) == updates
    (args.output / "constraint-training.json").write_text(json.dumps(dict(
        command_bins=soft_command_rate.BINS, command_columns=soft_command_rate.COLUMNS,
        command_ceiling_history=command_caps, command_credit_by_rollout=command_credit.history,
        arm=arm, family_names=NAMES, family_columns=COLUMNS, family_by_rollout=family_ledger.history, family_caps_by_rollout=family_caps_history, pmax_by_update=cap_history, phase_names=PHASES,
        phase_columns=['observed', 'positive_delta', 'applied_delta_sum'], phase_by_rollout=phase_history,
        applied_peak_and_subceiling_count_by_update=applied_history,
        columns=["payouts","positive_payouts","survival_weighted_payout_sum","raw_payout_sum",
                 "physical_contact_terminations","unit_delta_steps","applied_delta_sum"],
        counts_by_update=credit_history), allow_nan=False))
    final = args.output / f"model_{updates - 1}.pt"
    info = runner.load(str(final), load_cfg={"actor": True, "critic": True}, strict=True)
    assert info["optimized_objective"] == objective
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
        receipt = dict(phase_equivalents=[float(phase_equivalents)], cohort=study, bank_ids=list(bank.ids), sampler_seed=seed,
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
    assert torch.isfinite(rate_total) and (float(rate_total) > 0) == (rate_weight > 0)
    assert torch.isfinite(rtt_total) and (float(rtt_total) > 0 if rtt_gain else float(rtt_total) == 0)
    terminal_counts["rtt_cost_sum"] = float(rtt_total)
    assert torch.isfinite(speed_total) and (float(speed_total) > 0) == (speed_weight > 0)
    terminal_counts["speed_cost_sum"] = float(speed_total)
    terminal_counts["action_rate_cost_sum"] = float(rate_total)
    (args.output / "qualified.json").write_text(json.dumps({"updates": updates, "objective": objective, "checked_terminal_transitions": terminal_counts,
        **({"training_telemetry": "training-telemetry.json"} if study else {})}))


if __name__ == "__main__":
    main()
