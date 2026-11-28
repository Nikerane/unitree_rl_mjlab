"""Pre-clip finite-action guard for the exact impact-speed action signature."""

from __future__ import annotations

import torch
from mjlab.rl import RslRlVecEnvWrapper

from src.tasks.hammer.mdp.impact_speed import (
  ImpactSpeedState,
  validate_speed_goal_weight,
)


IMPACT_SPEED_ACTION_SIGNATURE = ("joint_position", "joint_stiffness", "strike_speed")


def _require_pilot_controller(cfg, sampled_pd500, gain_mode):
  from src.tasks.hammer.mdp.spline_exploration_pilot import pilot_setting
  setting = pilot_setting(cfg)
  if setting is not None:
    expected = 'fixed' if setting == 'fixed_nominal' else 'variable'
    if sampled_pd500 is not True or gain_mode != expected:
      raise ValueError('pilot requires its declared sampled controller gain mode')


def configure_impact_speed_controller(env_cfg, *, sampled_pd500: bool, gain_mode: str,
                                      physics_dt_s: float = .00025) -> None:
  """Select the physical controller before constructing the environment."""
  _require_pilot_controller(env_cfg, sampled_pd500, gain_mode)
  from src.tasks.hammer.mdp.spline_learning_variants import learning_variant
  if learning_variant(env_cfg) is not None and (not sampled_pd500 or gain_mode != "variable"):
    raise ValueError("learning treatment requires sampled variable-impedance control")
  if gain_mode not in ("fixed", "variable"):
    raise ValueError("sampled PD gain mode must be fixed or variable")
  if not sampled_pd500:
    if gain_mode == "variable":
      raise ValueError("variable gain mode requires sampled PD control")
    return
  from src.tasks.hammer.mdp.sampled_pd500 import configure_sampled_pd500
  configure_sampled_pd500(env_cfg, gain_mode=gain_mode, physics_dt_s=physics_dt_s)


def install_impact_speed_controller(env, *, sampled_pd500: bool, gain_mode: str,
                                    startup_ramp_s: float | None = None):
  """Install torque authority before environment wrapping and runner creation."""
  _require_pilot_controller(env.cfg, sampled_pd500, gain_mode)
  from src.tasks.hammer.mdp.spline_learning_variants import learning_variant
  variant = learning_variant(env.cfg)
  if variant is not None and (not sampled_pd500 or gain_mode != "variable"):
    raise ValueError("learning treatment requires sampled variable-impedance control")
  if sampled_pd500:
    from src.tasks.hammer.mdp.sampled_pd500 import install_sampled_pd500
    if startup_ramp_s is None:
      # No implicit smoothing in training/evaluation, including human paths.
      # Preserve the named historical R treatment; archived ramp-trained
      # checkpoints require an explicit duration before strict loading.
      startup_ramp_s = .1 if variant == "R" else 0.
    return install_sampled_pd500(
      env, gain_mode=gain_mode, startup_ramp_s=startup_ramp_s)
  return None


class ImpactSpeedVecEnvWrapper(RslRlVecEnvWrapper):
  def step(self, actions: torch.Tensor):
    if not bool(torch.isfinite(actions).all()):
      raise ValueError("raw policy actions must be finite before clipping")
    return super().step(actions)


def wrap_impact_speed_env(env, clip_actions: float | None):
  """Guard only the experimental 13-coordinate environment."""
  terms = tuple(env.unwrapped.action_manager.active_terms)
  if (
    terms == IMPACT_SPEED_ACTION_SIGNATURE
    and env.unwrapped.action_manager.total_action_dim == 13
  ):
    return ImpactSpeedVecEnvWrapper(env, clip_actions=clip_actions)
  return RslRlVecEnvWrapper(env, clip_actions=clip_actions)


def require_impact_speed_experiment_cfg(env_cfg) -> None:
  """Reject an uncalibrated speed interval or event coefficient before env creation."""
  signature = tuple(env_cfg.actions)
  if "strike_speed" in signature and signature != IMPACT_SPEED_ACTION_SIGNATURE:
    raise ValueError("impact speed action signature must be exactly position, stiffness, speed")
  if signature != IMPACT_SPEED_ACTION_SIGNATURE:
    return
  speed = env_cfg.actions["strike_speed"]
  if speed.bounds is None:
    raise ValueError("impact speed bounds must be supplied explicitly")
  # Share the action state's strict domain validation without creating a native environment.
  ImpactSpeedState(1, "cpu", speed.bounds, speed.mode)
  from src.tasks.hammer.rl.demo_progress_campaign import configured
  from src.tasks.hammer.rl.reward_grid_campaign import configured as grid_configured
  from src.tasks.hammer.rl.split_impulse_campaign import configured as split_configured
  from src.tasks.hammer.rl.safety_factorial_campaign import configured as factorial_configured
  from src.tasks.hammer.rl.recovery_budget_campaign import configured as recovery_configured
  validate_speed_goal_weight(env_cfg.rewards["speed_goal"].weight, allow_zero=configured(env_cfg) is not None or grid_configured(env_cfg) is not None or split_configured(env_cfg) is not None or factorial_configured(env_cfg) is not None or recovery_configured(env_cfg) is not None)


def configure_impact_speed_experiment(
  env_cfg,
  *,
  bounds: tuple[float, float] | None,
  cost: float | None,
  mode: str | None = None,
) -> None:
  """Apply explicit CLI calibration, then fail closed on omissions."""
  if (
    "strike_speed" in env_cfg.actions
    and tuple(env_cfg.actions) != IMPACT_SPEED_ACTION_SIGNATURE
  ):
    raise ValueError("impact speed action signature must be exactly position, stiffness, speed")
  if tuple(env_cfg.actions) != IMPACT_SPEED_ACTION_SIGNATURE:
    if bounds is not None or cost is not None or mode is not None:
      raise ValueError("impact speed options require the experimental task")
    return
  speed = env_cfg.actions["strike_speed"]
  if bounds is not None:
    speed.bounds = tuple(bounds)
  if mode is not None:
    speed.mode = mode
  if cost is not None:
    from src.tasks.hammer.rl.demo_progress_campaign import configured
    from src.tasks.hammer.rl.reward_grid_campaign import configured as grid_configured
    from src.tasks.hammer.rl.split_impulse_campaign import configured as split_configured
    from src.tasks.hammer.rl.safety_factorial_campaign import configured as factorial_configured
    from src.tasks.hammer.rl.recovery_budget_campaign import configured as recovery_configured
    validate_speed_goal_weight(-cost, allow_zero=configured(env_cfg) is not None or grid_configured(env_cfg) is not None or split_configured(env_cfg) is not None or factorial_configured(env_cfg) is not None or recovery_configured(env_cfg) is not None)
    env_cfg.rewards["speed_goal"].weight = -cost
  require_impact_speed_experiment_cfg(env_cfg)
