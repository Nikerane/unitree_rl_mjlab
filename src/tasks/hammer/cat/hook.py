"""C3: env-side soft-CaT hook (full-step MetricsTerm).

Each control step, this term: evaluates the CaT constraint funcs, folds their raw margins into the C0
``CaT`` δ-math, and writes δ (``extras["cat_delta"]``) and ``r_pos`` (``extras["cat_r_pos"]``) into
``env.extras`` for ``CatPPO`` to consume. It is a **metrics** term, so it CANNOT feed ``reset_buf`` —
a soft violation never ends the episode (Decision 5). It runs at ``manager_based_rl_env.py:441``,
after ``reward_manager.compute`` (so ``_step_reward`` is fresh) and after the decimation loop
(``joint_vel`` current), but before ``_reset_idx`` — so δ describes the just-completed transition.
Returns δ (B,) as the metric value for episode-mean logging. Mirrors the proven
``SubstepPeakJointVel`` / ``CaTJointVelConstraint`` lifecycle in ``velocity_bound.py``.

See docs/research/reward-design/FAITHFUL_SOFT_CAT_IMPL_PLAN.md §4 + the C3 design.
"""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from mjlab.managers.manager_base import ManagerTermBase, ManagerTermBaseCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from src.tasks.hammer.cat.constraint_manager import CaT
from src.tasks.hammer.cat.constraints import joint_impulse_excess, joint_velocity_excess
from src.tasks.hammer.cat.keys import CAT_DELTA_KEY, CAT_R_POS_KEY
from src.tasks.hammer.cat.velocity_pressure import (
  PRESSURE_STATE_SCHEMA,
  VelocityPressure,
  contract_digest,
  require_counter,
)
from src.tasks.hammer.mdp.impulse_bound import (
  Z1_JOINT_IMPULSE_LIMIT,
  _ENV_SUBSTEP_IMPULSE_ATTR,
  _joint_count,
)
from src.tasks.hammer.mdp.velocity_bound import (
  _ARM_CFG,
  _ENV_SUBSTEP_ATTR,
  Z1_JOINT_VEL_LIMIT,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

# Reward terms with negative weight. r_neg rides through the discount UNSCALED (Decision 1) — only the
# positive task return is multiplied by (1−δ). This is the complete negative set for the
# fixed-joint treatments (action_rate=-0.01, joint_pos_limits=-10, r_tt=-1). ``r_tt`` emits a
# positive raw cost; its negative reward weight must ride through CaT unscaled.
_NEG_TERMS: tuple[str, ...] = ("action_rate", "joint_pos_limits", "r_tt")
# Keep the legacy tuple stable: the frozen FIC evaluator checks its historical identity.
# Experimental costs are explicitly allowed when present, never inferred by sign alone.
_OPTIONAL_NEG_TERMS: tuple[str, ...] = ("speed_goal", "spline_path_cost")

# Where the velocity margin |q̇_j| is sampled. "control_rate" is the shipped signal (post-decimation
# joint_vel — it ALIASES the within-window strike spike). "substep" reads the per-joint 500 Hz peak
# the SubstepPeakJointVel tracker holds over the control window. Opt-in and FAIL-CLOSED: a missing
# tracker raises rather than falling back, because a silent fallback trains a weaker treatment than
# the configured one, indistinguishably.
_VEL_DETECTION_MODES: tuple[str, ...] = ("control_rate", "substep")

# ``winner_constraint`` values returned by ``constraint_telemetry``. Integers keep the live survey
# compact and device-local while making NONE and a positive-probability TIE unambiguous.
WINNER_NONE = 0
WINNER_VELOCITY = 1
WINNER_IMPULSE = 2
WINNER_TIE = 3


class CatSoftHook(ManagerTermBase):
  """Full-step MetricsTerm: computes soft-CaT δ + r_pos and writes them to ``env.extras``."""

  @staticmethod
  def _validate_params(p: dict) -> None:
    """Loud construction-time guards for expressible misconfigurations (2026-07 review findings).

    Standalone (no env) so it is unit-testable; called from __init__ before any state is built.
    """
    use_vel = bool(p.get("use_vel", True))
    use_impulse = bool(p.get("use_impulse", False))
    if not (use_vel or use_impulse):
      raise RuntimeError(
        "CatSoftHook: use_vel and use_impulse are both False — the hook would emit a shape-(0,) δ "
        "that detonates later inside CatPPO. Enable at least one constraint."
      )
    if use_impulse and "imp_limit" not in p:
      raise RuntimeError(
        "CatSoftHook: use_impulse=True requires an explicit imp_limit (the project-defined "
        "per-joint boundary "
        "from derive_impulse_thresholds.py). The Z1_JOINT_IMPULSE_LIMIT placeholder must never be "
        "a silent fallback."
      )
    imp_max_p = float(p.get("imp_max_p", 0.0))
    min_p = float(p.get("min_p", 0.0))
    max_p = float(p.get("max_p", 0.5))
    tau = float(p.get("tau", 0.95))
    imp_seed = float(p.get("imp_seed", 1e-3))
    # Full-domain validation (2026-07-19 audit F5): the checks below only caught the imp_max_p<min_p
    # inversion + the placeholder limit. A δ ceiling > 1 (e.g. a CLI sweep --imp-max-p 2) yields a
    # termination probability > 1; tau outside [0,1) breaks the EMA; a non-positive/non-finite seed
    # collapses the normalizer. All safe at the shipped values (0 / 0.5 / 0.95 / 1e-3) but a one-flag
    # enforcement override could reach them — fail loud at construction, not silently mid-training.
    for name, v in (("imp_max_p", imp_max_p), ("min_p", min_p), ("max_p", max_p)):
      if not (0.0 <= v <= 1.0):
        raise RuntimeError(f"CatSoftHook: {name}={v} out of range — a probability must be in [0, 1].")
    if not (min_p <= max_p):
      raise RuntimeError(f"CatSoftHook: min_p={min_p} > max_p={max_p} — the δ floor exceeds its ceiling.")
    if not (0.0 <= tau < 1.0):
      raise RuntimeError(f"CatSoftHook: tau={tau} out of range — the EMA factor must be in [0, 1).")
    vel_detection = str(p.get("vel_detection", "control_rate"))
    if vel_detection not in _VEL_DETECTION_MODES:
      raise RuntimeError(
        f"CatSoftHook: vel_detection={vel_detection!r} is not one of {_VEL_DETECTION_MODES}. "
        "A typo must never silently degrade to the aliased control-rate signal."
      )
    # FAIL-OPEN guards (2026-08 review): use_vel/max_p/vel_detection are all tyro-exposed
    # (see env_cfgs.py's --env.metrics.cat-soft.params.* note), and BOTH of the settings below
    # make δ_vel identically zero while the arm still looks like the velocity arm. With the
    # impulse constraint log-only (imp_max_p=0), δ would then be ≡0 and the arm would train as
    # a bit-for-bit copy of its unenforced control — making "CaT did not bound velocity"
    # indistinguishable from "CaT was never on". Fail at construction instead.
    if vel_detection == "substep" and not use_vel:
      raise RuntimeError(
        "CatSoftHook: vel_detection='substep' with use_vel=False — the substep tracker would be "
        "installed and read by nothing, yielding δ_vel ≡ 0. Set use_vel=True or drop the "
        "substep detection; a silently unenforced velocity arm is not an experiment."
      )
    if use_vel and max_p == 0.0:
      raise RuntimeError(
        "CatSoftHook: use_vel=True with max_p=0.0 — the velocity constraint is measured but "
        "δ_vel ≡ 0, so nothing is enforced. Use use_vel=False for a log-only velocity arm so "
        "the intent is explicit and recorded."
      )
    if not (imp_seed == imp_seed and imp_seed not in (float("inf"), float("-inf")) and imp_seed > 0.0):
      raise RuntimeError(f"CatSoftHook: imp_seed={imp_seed} must be finite and > 0 (normalizer floor).")
    if use_impulse and 0.0 < imp_max_p < min_p:
      raise RuntimeError(
        f"CatSoftHook: imp_max_p={imp_max_p} < min_p={min_p} — δ would be INVERSELY graded "
        "(largest for the smallest violations). Set imp_max_p ≥ min_p (or 0 for log-only)."
      )
    il = p.get("imp_limit", None)
    if use_impulse and imp_max_p > 0.0 and il is not None:
      # Covers the scalar, list, AND tensor forms (2026-07-14 audit: the original isinstance
      # (int, float) check let a per-joint [0.1]*6 slip through to enforcement silently).
      il_t = torch.as_tensor(il, dtype=torch.float32)
      if not bool(torch.isfinite(il_t).all() and (il_t > 0.0).all()):
        raise RuntimeError(
          f"CatSoftHook: imp_limit={il} must be all finite and > 0 (per-joint impulse caps). "
          "A zero/NaN cap makes the margin Λ−limit undefined or trivially violated."
        )
      if bool((il_t == Z1_JOINT_IMPULSE_LIMIT).all()):
        raise RuntimeError(
          "CatSoftHook: enforcement (imp_max_p > 0) against the Z1_JOINT_IMPULSE_LIMIT placeholder "
          "(0.1) — flipping imp_max_p alone is the exact mistake this guard exists for. Pass the "
          "explicit project-defined per-joint tensor as imp_limit."
        )

  def __init__(self, cfg: ManagerTermBaseCfg, env: "ManagerBasedRlEnv"):
    super().__init__(env)
    p = cfg.params
    self._validate_params(p)
    self._cat = CaT(tau=p.get("tau", 0.95), min_p=p.get("min_p", 0.0), device=env.device)
    self._max_p: float = float(p.get("max_p", 0.5))
    self._limit: float = float(p.get("limit", Z1_JOINT_VEL_LIMIT))
    # Resolve a FRESH copy, never the passed instance (2026-07-14 audit): env_cfgs shares ONE
    # SceneEntityCfg across the terminations dict, three metric params, and this hook — and the
    # module-global _ARM_CFG is the default. Resolving the shared/global object in place would
    # bind it to THIS env's scene for every other consumer (latent cross-env contamination; the
    # accumulators already copy-then-resolve, see impulse_bound.py).
    src_cfg = p.get("robot_cfg", _ARM_CFG)
    self._robot_cfg = SceneEntityCfg(src_cfg.name, joint_names=src_cfg.joint_names)
    self._robot_cfg.resolve(env.scene)
    # Which constraints this arm enforces. Defaults reproduce the velocity-only -CaT-Soft arm; the
    # -CaT-Impulse arm sets use_vel=False, use_impulse=True for clean attribution (the two are
    # physically correlated, so a combined arm cannot attribute the safety gain — combined is C5).
    self._use_vel: bool = bool(p.get("use_vel", True))
    self._use_impulse: bool = bool(p.get("use_impulse", False))
    # Velocity sampling rate (see _VEL_DETECTION_MODES). Resolve the tracker NOW when substep is
    # requested so a missing per_substep metric fails at env build, not on the first training step.
    # Ordering holds because cfg.metrics inserts substep_peak_qv before cat_soft, and the metrics
    # manager constructs terms in dict order.
    self._vel_detection: str = str(p.get("vel_detection", "control_rate"))
    if self._use_vel and self._vel_detection == "substep":
      self._assert_joint_sets_match(self._substep_tracker(env), env, "substep velocity tracker")
    # Normalize the limit to a device-resident tensor: the C2 per-joint caps arrive as a (6,)
    # tensor or list from cfg params — a CPU tensor on a CUDA env or a plain list would only
    # detonate at the first constraint eval on GPU.
    self._imp_limit = torch.as_tensor(
      p.get("imp_limit", Z1_JOINT_IMPULSE_LIMIT), dtype=torch.float32, device=env.device
    )
    self._imp_max_p: float = float(p.get("imp_max_p", 0.0))  # 0.0 ⇒ C0 LOG-ONLY (δ_imp ≡ 0)
    # Normalizer DECAY FLOOR only (units no longer critical): the per-column scale self-seeds from
    # the first over-limit sample (CaT.add's own first-batch seeding), so a tiny floor cannot cause
    # cold-start saturation and no "excess p95" statistic is needed from the gate.
    self._imp_seed: float = float(p.get("imp_seed", 1e-3))
    # Slice-safe joint count (SceneEntityCfg.resolve optimizes all-joints to slice(None); len() raises).
    robot = env.scene[self._robot_cfg.name]
    J = _joint_count(robot.data.joint_pos, self._robot_cfg.joint_ids)
    self._imp_cmax = torch.full((1, J), self._imp_seed, device=env.device)
    self._imp_seeded = torch.zeros(1, J, dtype=torch.bool, device=env.device)
    self._last_impulse: torch.Tensor | None = None
    # Negative-term column indices into reward_manager._step_reward. Resolved LAZILY on first __call__
    # (manager build order is not guaranteed, so the reward manager may not be fully built in __init__).
    self._neg_idx: list[int] | None = None
    self._velocity_pressure = None
    self._pressure_last_counter = 0
    self._pressure_frames: list[dict] = []
    if "velocity_pressure" in p:
      pressure = VelocityPressure.from_config(p["velocity_pressure"])
      if pressure.total_steps % 24:
        raise ValueError("velocity_pressure total_steps must contain whole 24-step rollouts")
      if not (self._use_vel and self._use_impulse):
        raise ValueError("velocity_pressure requires the combined velocity/impulse hook")
      if pressure.final != self._max_p or pressure.initial < self._cat.min_p:
        raise ValueError("velocity_pressure must end at max_p and start at or above min_p")
      if require_counter(env.common_step_counter) != 0:
        raise ValueError("construct velocity_pressure at counter 0; restore through runner.load")
      self._velocity_pressure = pressure
      ids = self._normalized_joint_ids(self._robot_cfg.joint_ids, robot.data.joint_pos.shape[1])
      source_files = (Path(__file__), Path(__file__).with_name("velocity_pressure.py"),
                      Path(__file__).with_name("constraint_manager.py"))
      self._pressure_definition = {
        "velocity_pressure": pressure.to_dict(),
        "joint_names": [robot.joint_names[i] for i in ids],
        "velocity_limit": self._limit,
        "velocity_detection": self._vel_detection,
        "impulse_limit": self._imp_limit.detach().cpu().tolist(),
        "impulse_max_p": self._imp_max_p,
        "impulse_seed": self._imp_seed,
        "min_p": self._cat.min_p,
        "tau": self._cat.tau,
        "rollout_steps": 24,
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files},
      }

  @property
  def velocity_pressure_enabled(self) -> bool:
    return self._velocity_pressure is not None

  @property
  def pressure_counter(self) -> int:
    return self._pressure_last_counter

  @property
  def pressure_total_steps(self) -> int:
    return self._velocity_pressure.total_steps

  def pressure_state(self, counter: int) -> dict:
    """Checkpoint only persistent learning state, not physical/RNG resume state."""
    counter = require_counter(counter)
    if not self.velocity_pressure_enabled or counter != self._pressure_last_counter:
      raise ValueError("velocity pressure checkpoint counter differs from last hook call")
    if counter % 24 or counter > self._velocity_pressure.total_steps:
      raise ValueError("velocity pressure checkpoints require an in-budget rollout boundary")
    velocity = self._cat.running_maxes.get("joint_velocity_excess")
    state = {
      "schema": PRESSURE_STATE_SCHEMA,
      "definition": copy.deepcopy(self._pressure_definition),
      "definition_sha256": contract_digest(self._pressure_definition),
      "common_step_counter": counter,
      "last_applied": self._velocity_pressure.describe(counter - 1) if counter else None,
      "next_transition": self._velocity_pressure.describe(counter),
      "velocity_cmax": None if velocity is None else velocity.detach().cpu().clone(),
      "impulse_cmax": self._imp_cmax.detach().cpu().clone(),
      "impulse_seeded": self._imp_seeded.detach().cpu().clone(),
      "last_rollout_step_telemetry": [
        {k: v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v for k, v in frame.items()}
        for frame in self._pressure_frames
      ],
      "resume_scope": "learning clock and CaT normalizers; physical state and RNG not restored",
    }
    self.validate_pressure_state(state, counter)
    return state

  def validate_pressure_state(self, state: object, counter: object) -> None:
    """Check opt-in resume metadata before any model/optimizer or live hook mutation."""
    counter = require_counter(counter)
    if not isinstance(state, dict) or state.get("schema") != PRESSURE_STATE_SCHEMA:
      raise ValueError("opt-in velocity pressure resume requires pressure checkpoint state")
    if (state.get("definition") != self._pressure_definition or
        state.get("definition_sha256") != contract_digest(self._pressure_definition)):
      raise ValueError("velocity pressure checkpoint definition/source/joint identity mismatch")
    if (state.get("common_step_counter") != counter or counter % 24 or
        counter > self._velocity_pressure.total_steps):
      raise ValueError("velocity pressure checkpoint clock is inconsistent or off rollout boundary")
    last = self._velocity_pressure.describe(counter - 1) if counter else None
    if state.get("last_applied") != last or state.get("next_transition") != self._velocity_pressure.describe(counter):
      raise ValueError("velocity pressure checkpoint applied/next pressure mismatch")
    shape = self._imp_cmax.shape
    # _imp_cmax is the RAW EMA; only delta_map's input is clamped to imp_seed.
    # Preserve legitimate sub-seed values instead of changing the resumed treatment.
    for name, floor in (("velocity_cmax", 0.0), ("impulse_cmax", 0.0)):
      value = state.get(name)
      if name == "velocity_cmax" and counter == 0 and value is None:
        continue
      if (not isinstance(value, torch.Tensor) or value.shape != shape or
          value.dtype != self._imp_cmax.dtype or
          not bool(torch.isfinite(value).all() and (value > floor).all())):
        raise ValueError(f"invalid velocity pressure checkpoint {name}")
    seeded = state.get("impulse_seeded")
    if not isinstance(seeded, torch.Tensor) or seeded.shape != shape or seeded.dtype != torch.bool:
      raise ValueError("invalid velocity pressure checkpoint impulse_seeded")
    frames = state.get("last_rollout_step_telemetry")
    if not isinstance(frames, list) or len(frames) != min(counter, 24):
      raise ValueError("invalid velocity pressure checkpoint telemetry length")
    for expected, frame in zip(range(counter - len(frames) + 1, counter + 1), frames):
      if not isinstance(frame, dict) or frame.get("common_step_counter") != expected:
        raise ValueError("invalid velocity pressure checkpoint telemetry clock")
      if frame.get("velocity_max_p") != self._velocity_pressure.at(expected - 1):
        raise ValueError("invalid velocity pressure checkpoint telemetry ceiling")
      for value in frame.values():
        if isinstance(value, torch.Tensor) and not bool(torch.isfinite(value).all()):
          raise ValueError("nonfinite velocity pressure checkpoint telemetry")

  def restore_pressure_state(self, state: dict, counter: int) -> None:
    self.validate_pressure_state(state, counter)
    velocity = state["velocity_cmax"]
    self._cat.running_maxes.clear()
    if velocity is not None:
      self._cat.running_maxes["joint_velocity_excess"] = velocity.to(self.device).clone()
    self._imp_cmax = state["impulse_cmax"].to(self.device).clone()
    self._imp_seeded = state["impulse_seeded"].to(self.device).clone()
    self._pressure_last_counter = counter
    self._pressure_frames = [
      {k: v.to(self.device).clone() if isinstance(v, torch.Tensor) else v for k, v in frame.items()}
      for frame in state["last_rollout_step_telemetry"]
    ]
    self.reset()

  def _record_pressure(self, env, counter: int, ceiling: float) -> None:
    """Bounded detached per-transition evidence; logging never recomputes a constraint."""
    # Reduce the authoritative buffers without the full (B,J) diagnostic snapshot.
    # Only the small detached summaries are retained; all three new arms share this path.
    velocity = self._cat.probs["joint_velocity_excess"].max(dim=1).values
    impulse = self._cat.probs["joint_impulse_excess"].max(dim=1).values
    delta_by_term = {"velocity": velocity, "impulse": impulse}
    active = torch.maximum(velocity, impulse) > 0.0
    winners = {
      "velocity": active & (velocity > impulse),
      "impulse": active & (impulse > velocity),
      "tie": active & (velocity == impulse),
    }
    frame = {"common_step_counter": counter, "velocity_max_p": ceiling}
    log = env.extras.setdefault("log", {})
    log["CaTPressure/velocity_max_p_applied"] = ceiling
    log["CaTPressure/impulse_max_p_applied"] = self._imp_max_p
    first_k = ((counter - 1) // 24) * 24
    log["CaTPressure/velocity_max_p_rollout_first"] = self._velocity_pressure.at(first_k)
    log["CaTPressure/velocity_max_p_rollout_last"] = self._velocity_pressure.at(first_k + 23)
    log["CaTPressure/plateau_fraction"] = float(
      self._velocity_pressure.mode == "constant" or counter - 1 >= self._velocity_pressure.ramp_steps
    )
    for term in ("velocity", "impulse"):
      delta = delta_by_term[term]
      for name, value in (("mean", delta.mean()), ("step_max", delta.max()),
                          ("active_fraction", (delta > 0).float().mean())):
        frame[f"{term}_delta_{name}"] = value.detach().clone()
        log[f"CaTPressure/{term}_delta_{name}"] = frame[f"{term}_delta_{name}"]
      frame[f"{term}_margin_batch_max_per_joint"] = self._cat.raw_constraints[
        f"joint_{term}_excess"].max(dim=0).values.detach().clone()
    for name, mask in winners.items():
      value = mask.float().mean()
      frame[f"winner_{name}_fraction"] = value.detach().clone()
      log[f"CaTPressure/winner_{name}_fraction"] = frame[f"winner_{name}_fraction"]
    frame["velocity_cmax"] = self._cat.running_maxes["joint_velocity_excess"].detach().clone()
    frame["impulse_cmax"] = self._imp_cmax.detach().clone()
    frame["delta_step_max"] = torch.maximum(velocity, impulse).max().detach().clone()
    self._pressure_frames.append(frame)
    self._pressure_frames = self._pressure_frames[-24:]
    self._pressure_last_counter = counter

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    # Clears the per-step probs/raw buffers; running_maxes (the EMA normalizer) intentionally persists
    # (population statistic — see CaT.reset()).
    self._cat.reset()
    self._last_impulse = None
    return None

  def _neg_indices(self, env: "ManagerBasedRlEnv") -> list[int]:
    rm = env.reward_manager
    if self._neg_idx is None:
      if not hasattr(rm, "_step_reward"):
        raise RuntimeError(
          "CatSoftHook needs reward_manager._step_reward (mjlab 1.4.0 internal). Pin mjlab or adapt "
          "the r_pos recipe in CatSoftHook._compute_r_pos."
        )
      if not getattr(rm, "_scale_by_dt", True):
        raise RuntimeError(
          "CatSoftHook assumes the reward manager scales by dt (reward_buf = rate*dt); r_pos is "
          "dt-scaled to match. reward_manager._scale_by_dt is False -- adapt _compute_r_pos."
        )
      if rm._step_reward.shape[1] != len(rm.active_terms):
        raise RuntimeError("CatSoftHook: reward_manager._step_reward column count != #active_terms.")
      self._neg_idx = [rm.active_terms.index(n) for n in (*_NEG_TERMS, *_OPTIONAL_NEG_TERMS) if n in rm.active_terms]
    # MF-3 guard, re-validated EVERY call (2026-07-19 audit F4): any negative-weight reward term NOT in
    # _NEG_TERMS would be silently discounted by (1-δ) under scale-positives -- the penalty-evasion
    # exploit Decision 1 exists to prevent. Originally this ran ONCE (inside the _neg_idx is None block),
    # so a reward_curriculum that ramps a positive term's weight negative AFTER the first call would slip
    # through with a stale _neg_idx. A ~8-term weight scan per step is negligible; fail loud if one appears.
    for n in rm.active_terms:
      if rm.get_term_cfg(n).weight < 0 and n not in (*_NEG_TERMS, *_OPTIONAL_NEG_TERMS):
        raise RuntimeError(
          f"CatSoftHook: reward term '{n}' has negative weight {rm.get_term_cfg(n).weight} but is "
          f"not in the known negative terms {(*_NEG_TERMS, *_OPTIONAL_NEG_TERMS)}; "
          f"scale-positives would discount it by (1-δ) "
          f"(penalty-evasion exploit, Decision 1). Add it to _NEG_TERMS."
        )
    return self._neg_idx

  @staticmethod
  def _substep_tracker(env: "ManagerBasedRlEnv"):
    tracker = getattr(env, _ENV_SUBSTEP_ATTR, None)
    if tracker is None:
      raise RuntimeError(
        "CatSoftHook: vel_detection='substep' requires the SubstepPeakJointVel per_substep metric "
        "wired into cfg.metrics (env_cfgs.py vel_cat_substep). Refusing to fall back to the "
        "control-rate sample — that would enforce a weaker constraint than the one configured."
      )
    return tracker

  def _vel_margin(self, env: "ManagerBasedRlEnv") -> torch.Tensor:
    """Raw per-joint velocity margin ``c_j = |q̇_j| − limit``, shape (B, J)."""
    if self._vel_detection != "substep":
      return joint_velocity_excess(env, limit=self._limit, robot_cfg=self._robot_cfg)
    tracker = self._substep_tracker(env)
    self._assert_joint_sets_match(tracker, env, "substep velocity tracker")
    return tracker.peak_qv_joint - self._limit  # (B, J) 500 Hz peak-held over the window

  @staticmethod
  def _normalized_joint_ids(joint_ids, total_joints: int) -> list[int]:
    """Expand SceneEntityCfg's slice optimization into a comparable ordered ID list."""
    if isinstance(joint_ids, slice):
      return list(range(total_joints))[joint_ids]
    if isinstance(joint_ids, torch.Tensor):
      return [int(value) for value in joint_ids.flatten().tolist()]
    if isinstance(joint_ids, int):
      return [joint_ids]
    return [int(value) for value in joint_ids]

  def _assert_joint_sets_match(self, tracker, env: "ManagerBasedRlEnv", source: str) -> None:
    """Compare joint IDENTITY, not merely column count (2026-08 review).

    The tracker fixes its joint set from the module-global ``_ARM_CFG``; this hook takes
    ``robot_cfg`` from cfg params, which is overridable. A same-width but permuted or
    different six-joint set passes a shape check while every margin column is normalized by
    (and attributed to) the wrong joint's EMA — silently, and forever.
    """
    tracker_ids = getattr(tracker, "_joint_ids", None)
    if tracker_ids is None:
      raise RuntimeError(f"CatSoftHook: {source} does not expose its joint ids.")
    total_joints = int(env.scene[self._robot_cfg.name].data.joint_pos.shape[1])
    theirs = self._normalized_joint_ids(tracker_ids, total_joints)
    ours = self._normalized_joint_ids(self._robot_cfg.joint_ids, total_joints)
    if theirs != ours:
      raise RuntimeError(
        f"CatSoftHook: the {source} uses joint ids {theirs} but this hook's "
        f"robot_cfg selects {ours} — the joint sets must match exactly (same joints, same "
        "order), or each margin column would be attributed to the wrong joint."
      )

  def _compute_r_pos(self, env: "ManagerBasedRlEnv") -> torch.Tensor:
    """r_pos (sum of positive reward terms), dt-scaled to match the reward CatPPO discounts.

    ``_step_reward[:, k]`` is ``raw·weight`` (un-dt-scaled rate); ``reward_buf`` (what CatPPO scales)
    is dt-scaled. So compute the rate then multiply by ``step_dt``.
    """
    step = env.reward_manager._step_reward          # (B, num_terms), raw*weight (rate)
    r_total_rate = step.sum(dim=1)                  # == reward_buf / dt
    neg = self._neg_indices(env)
    r_neg_rate = step[:, neg].sum(dim=1) if neg else torch.zeros_like(r_total_rate)
    r_pos_rate = r_total_rate - r_neg_rate          # positive-term weighted rates
    return r_pos_rate * env.step_dt                 # dt-scaled domain (matches reward_buf)

  def _add_impulse_constraint(self, env: "ManagerBasedRlEnv") -> None:
    """Fold the per-joint impact-impulse margin into the CaT soft-OR with a SPARSE-signal normalizer.

    The impulse margin is nonzero only around contact — while the sliding window still contains
    reaction (impulse_bound.py, TIME-based sliding window since 2026-07-13: up to ~3 consecutive
    50 Hz reads per event; see the δ MULTI-READ calibration note there before raising imp_max_p) —
    so the velocity batch-max EMA (which updates every step)
    would decay to the ~1e-6 floor between strikes and saturate δ to max_p on every contact
    (IMPULSE_CAT_IMPL_PLAN.md §4). Instead the normalizer ``_imp_cmax`` is updated PER-COLUMN and
    only on that joint's over-limit samples, FLOORED at ``imp_seed`` (the C0 histogram scale), so
    idle steps cannot collapse it and a violating joint cannot erode a compliant joint's scale.
    δ is written straight into the manager's per-term dicts — the CaT δ-engine itself is unchanged,
    and ``get_probs`` MAXes this term in with any velocity term (soft-OR).

    LOG-ONLY (``imp_max_p == 0``) is a hard invariant: δ_imp ≡ 0 regardless of ``min_p`` (the
    δ formula's min_p floor would otherwise leak min_p·(1−normalized) > 0 — 2026-07 review), the
    normalizer stays untouched, and only the RAW margin is recorded for the gate / histogram.
    """
    accumulator = getattr(env, _ENV_SUBSTEP_IMPULSE_ATTR, None)
    if accumulator is None:
      raise RuntimeError(
        "CatSoftHook impulse telemetry requires the SubstepImpulseAccumulator metric."
      )
    self._assert_joint_sets_match(accumulator, env, "substep impulse accumulator")
    # Keep the authoritative accumulator value. Reconstructing Lambda as (Lambda-cap)+cap is not
    # generally reversible in float32 and can shift a near-boundary sample by one representable bit.
    self._last_impulse = accumulator.impulse.detach().clone()
    c = joint_impulse_excess(env, limit=self._imp_limit)  # (B,J) raw margin
    self._cat.raw_constraints["joint_impulse_excess"] = c
    if c.shape[1] != self._imp_cmax.shape[1]:
      raise RuntimeError(
        f"CatSoftHook: impulse margin has {c.shape[1]} joints (the accumulator's robot_cfg) but the "
        f"hook's normalizer has {self._imp_cmax.shape[1]} (the hook's robot_cfg) — the two joint "
        "sets must match, or δ would silently broadcast per-column normalizers onto wrong joints."
      )
    if self._imp_max_p <= 0.0:  # C0 log-only: a TRUE no-op beyond the raw-margin log
      self._cat.probs["joint_impulse_excess"] = torch.zeros_like(c)
      return
    batch_max = c.clamp_min(0.0).max(dim=0, keepdim=True).values  # (1,J)
    violated = batch_max > 0.0
    # First over-limit sample per column SEEDS the scale directly (CaT.add's first-batch seeding,
    # floored at imp_seed) — no cold-start saturation however small the floor; thereafter a
    # per-column violation-masked EMA (compliant joints keep their cmax).
    first = violated & ~self._imp_seeded
    ema = self._cat.tau * self._imp_cmax + (1.0 - self._cat.tau) * batch_max
    self._imp_cmax = torch.where(
      first, batch_max.clamp_min(self._imp_seed), torch.where(violated, ema, self._imp_cmax)
    )
    self._imp_seeded = self._imp_seeded | violated
    # δ via the shared formula (CaT.delta_map) — the impulse normalizer floor is imp_seed (vs the
    # velocity path's 1e-6), so floor cmax here and hand the pre-floored value to the pure map.
    cmax = self._imp_cmax.clamp_min(self._imp_seed)
    self._cat.probs["joint_impulse_excess"] = CaT.delta_map(
      c, cmax, self._cat.min_p, self._imp_max_p
    )

  def __call__(self, env: "ManagerBasedRlEnv", **params) -> torch.Tensor:
    # δ: feed each enabled constraint's RAW per-joint margin into the CaT math (soft-OR over terms/cols).
    ceiling = self._max_p
    if self.velocity_pressure_enabled:
      if params.get("velocity_pressure") != self._velocity_pressure.to_dict():
        raise ValueError("velocity_pressure configuration changed after hook construction")
      counter = require_counter(env.common_step_counter)
      if counter != self._pressure_last_counter + 1:
        raise ValueError("velocity pressure clock skipped/repeated a transition; restore its state")
      ceiling = self._velocity_pressure.at(counter - 1)
    if getattr(self, "_cmdp_method", None) == "n-p3o":
      self._cmdp_collect()
      # Keep physical margins available to U22 telemetry and disable CaT pressure.
      accumulator = getattr(env, _ENV_SUBSTEP_IMPULSE_ATTR)
      self._last_impulse = accumulator.impulse.detach().clone()
      for name, margin in (
        ("joint_velocity_excess", self._vel_margin(env)),
        ("joint_impulse_excess", joint_impulse_excess(env, limit=self._imp_limit)),
      ):
        self._cat.raw_constraints[name] = margin
        self._cat.probs[name] = torch.zeros_like(margin)
      delta = torch.zeros(env.num_envs, device=env.device)
      env.extras[CAT_DELTA_KEY] = delta
      env.extras[CAT_R_POS_KEY] = self._compute_r_pos(env)
      return delta
    if self._use_vel:
      c = self._vel_margin(env)                     # (B, J), control-rate or 500 Hz substep peak
      self._cat.add("joint_velocity_excess", c, max_p=ceiling)
    if self._use_impulse:
      self._add_impulse_constraint(env)
    peak_update = getattr(self, "_peak_contact_update", None)
    if peak_update is not None:
      peak_update()
    delta = self._cat.get_probs()                   # (B,) ∈ [min_p, max_p] on violation, else 0
    # Deliver to CatPPO via top-level extras (survives wrapper -> runner -> alg unmodified).
    env.extras[CAT_DELTA_KEY] = delta
    env.extras[CAT_R_POS_KEY] = self._compute_r_pos(env)
    if self.velocity_pressure_enabled:
      self._record_pressure(env, counter, ceiling)
    return delta                                    # logged as Episode_Metrics/cat_soft mean

  def constraint_telemetry(self) -> dict[str, torch.Tensor]:
    """Return a detached snapshot attributing the most recently computed soft-OR.

    This is deliberately a pull-only view over the existing ``CaT`` buffers: it does not call a
    constraint, update an EMA, or write to the environment. Consequently, reading it cannot alter
    physics, actions, rewards, PPO data, or the aggregate CaT result.
    """
    impulse_margin = self._cat.raw_constraints.get("joint_impulse_excess")
    impulse_per_joint = self._cat.probs.get("joint_impulse_excess")
    if impulse_margin is None or impulse_per_joint is None:
      raise RuntimeError(
        "CatSoftHook.constraint_telemetry requires use_impulse=True and one completed hook call."
      )
    if impulse_margin.ndim != 2 or impulse_per_joint.shape != impulse_margin.shape:
      raise RuntimeError(
        "CatSoftHook.constraint_telemetry expected impulse margin/probability shape (B, J), got "
        f"{tuple(impulse_margin.shape)} and {tuple(impulse_per_joint.shape)}."
      )

    velocity_per_joint = self._cat.probs.get("joint_velocity_excess")
    if velocity_per_joint is None:
      velocity_per_joint = torch.zeros_like(impulse_per_joint)
    elif velocity_per_joint.shape != impulse_per_joint.shape:
      raise RuntimeError(
        "CatSoftHook.constraint_telemetry requires velocity and impulse joint shapes to match, got "
        f"{tuple(velocity_per_joint.shape)} and {tuple(impulse_per_joint.shape)}."
      )

    active_limit = torch.as_tensor(
      self._imp_limit, dtype=impulse_margin.dtype, device=impulse_margin.device
    )
    if active_limit.ndim == 0:
      active_limit = active_limit.expand(impulse_margin.shape[1])
    if active_limit.shape != (impulse_margin.shape[1],):
      raise RuntimeError(
        "CatSoftHook.constraint_telemetry expected one cap per joint, got imp_limit "
        f"shape {tuple(active_limit.shape)} for {impulse_margin.shape[1]} joints."
      )
    if not bool(torch.isfinite(active_limit).all() and (active_limit > 0.0).all()):
      raise RuntimeError("CatSoftHook.constraint_telemetry requires finite positive active limits.")

    if self._last_impulse is None or self._last_impulse.shape != impulse_margin.shape:
      raise RuntimeError(
        "CatSoftHook.constraint_telemetry has no authoritative impulse snapshot for this hook call."
      )
    lambda_per_joint = self._last_impulse
    delta_velocity = velocity_per_joint.max(dim=1).values
    delta_impulse = impulse_per_joint.max(dim=1).values
    delta = torch.maximum(delta_velocity, delta_impulse)

    winner_constraint = torch.full_like(delta_velocity, WINNER_NONE, dtype=torch.long)
    active = delta > 0.0
    velocity_wins = active & (delta_velocity > delta_impulse)
    impulse_wins = active & (delta_impulse > delta_velocity)
    ties = active & (delta_velocity == delta_impulse)
    winner_constraint = torch.where(
      velocity_wins,
      torch.full_like(winner_constraint, WINNER_VELOCITY),
      winner_constraint,
    )
    winner_constraint = torch.where(
      impulse_wins,
      torch.full_like(winner_constraint, WINNER_IMPULSE),
      winner_constraint,
    )
    winner_constraint = torch.where(
      ties, torch.full_like(winner_constraint, WINNER_TIE), winner_constraint
    )

    velocity_joint = velocity_per_joint.argmax(dim=1)
    impulse_joint = impulse_per_joint.argmax(dim=1)
    winner_joint = torch.full_like(velocity_joint, -1)
    winner_joint = torch.where(velocity_wins, velocity_joint, winner_joint)
    winner_joint = torch.where(impulse_wins, impulse_joint, winner_joint)

    telemetry = {
      "delta_velocity_per_joint": velocity_per_joint,
      "delta_impulse_per_joint": impulse_per_joint,
      "delta_velocity": delta_velocity,
      "delta_impulse": delta_impulse,
      "delta": delta,
      "winner_constraint": winner_constraint,
      "winner_joint": winner_joint,
      "lambda_per_joint": lambda_per_joint,
      "active_limit_per_joint": active_limit,
      "cap_utilization_per_joint": lambda_per_joint / active_limit,
      "raw_margin_per_joint": impulse_margin,
      "positive_margin_per_joint": impulse_margin.clamp_min(0.0),
    }
    snapshot: dict[str, torch.Tensor] = {}
    for name, value in telemetry.items():
      if not bool(torch.isfinite(value).all()):
        raise RuntimeError(f"CatSoftHook.constraint_telemetry field {name!r} is not finite.")
      snapshot[name] = value.detach().clone()
    return snapshot
