"""Versioned native position actions for the timed Z1 studies."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import mujoco
import numpy as np
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.scene import Scene

from src.tasks.hammer.config.z1.joint_position_contract import (
    JOINT_NAMES,
    load_joint_position_contract,
)


MECHANICAL = "z1_mechanical_midpoint_v1"
LEGACY = "z1_banked_default_offset_v1"
MAPPING_VERSIONS = (MECHANICAL, LEGACY)
METADATA_KEY = "position_action_mapping"
_STAGE1_CONTRACT_PATH = Path(__file__).with_name("data") / "z1_joint_position_stage1.json"


@dataclass(frozen=True)
class PositionActionMapping:
    """Canonical joint limits and affine parameters in radians."""

    version: str
    joint_limits_rad: np.ndarray
    offset_rad: np.ndarray
    scale_rad: np.ndarray
    clip_rad: np.ndarray

    @property
    def command_bounds_rad(self) -> np.ndarray:
        if self.version == MECHANICAL:
            return self.joint_limits_rad.copy()
        return np.column_stack((
            np.maximum(self.clip_rad[:, 0], self.offset_rad - self.scale_rad),
            np.minimum(self.clip_rad[:, 1], self.offset_rad + self.scale_rad),
        ))

    def inverse(self, targets_rad) -> np.ndarray:
        """Convert position targets to normalized actions, allowing float32 roundoff."""
        targets = np.asarray(targets_rad, dtype=np.float64)
        if not targets.ndim or targets.shape[-1] != len(JOINT_NAMES) or not np.isfinite(targets).all():
            raise ValueError("position targets must contain six finite canonical joint coordinates")
        lower, upper = self.command_bounds_rad.T
        tolerance = np.finfo(np.float32).eps * np.maximum(1., np.maximum(abs(lower), abs(upper)))
        if ((targets < lower - tolerance) | (targets > upper + tolerance)).any():
            raise ValueError("position target outside admitted joint command bounds")
        targets = np.clip(targets, lower, upper)
        return np.clip((targets - self.offset_rad) / self.scale_rad, -1., 1.)

    def metadata(self) -> dict:
        return {
            "version": self.version,
            "source": ("compiled_mujoco_joint_limits" if self.version == MECHANICAL
                       else "banked_z1_joint_position_stage1"),
            "joint_names": list(JOINT_NAMES),
            "joint_limits_rad": self.joint_limits_rad.tolist(),
            "offset_rad": self.offset_rad.tolist(),
            "scale_rad": self.scale_rad.tolist(),
            "clip_rad": self.clip_rad.tolist(),
            "raw_action_bounds": [-1., 1.],
            "use_default_offset": self.version == LEGACY,
        }


def select_position_action_mapping(saved_objective, override: str | None) -> str:
    """New studies default to mechanical; an absent historical marker means legacy."""
    if override is not None and override not in MAPPING_VERSIONS:
        raise ValueError("unknown position action mapping version")
    if saved_objective is None:
        return override or MECHANICAL

    version = LEGACY
    if METADATA_KEY in saved_objective:
        marker = saved_objective[METADATA_KEY]
        version = marker.get("version") if isinstance(marker, dict) else None
        if version not in MAPPING_VERSIONS:
            raise ValueError("invalid checkpoint position action mapping version")
    if override is not None and override != version:
        raise ValueError("position action mapping override must match the evaluated checkpoint")
    return version


def _model_joint_ids(model: mujoco.MjModel, entity_name: str) -> list[int]:
    ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{entity_name}/{name}")
           for name in JOINT_NAMES]
    if -1 in ids or len(set(ids)) != len(JOINT_NAMES):
        raise ValueError("compiled model lacks the six canonical Z1 arm joints")
    return ids


def model_joint_limits(model: mujoco.MjModel, entity_name: str) -> np.ndarray:
    ids = _model_joint_ids(model, entity_name)
    if (not np.all(model.jnt_type[ids] == mujoco.mjtJoint.mjJNT_HINGE)
            or not np.all(model.jnt_limited[ids])):
        raise ValueError("each Z1 arm joint must be a limited hinge")
    limits = model.jnt_range[ids]
    if not np.isfinite(limits).all() or not (limits[:, 1] > limits[:, 0]).all():
        raise ValueError("Z1 model joint limits must be finite and strictly increasing")
    return limits


def _mechanical_mapping(limits: np.ndarray) -> PositionActionMapping:
    lower, upper = limits.T
    return PositionActionMapping(MECHANICAL, limits, (upper + lower) / 2.,
                                 (upper - lower) / 2., limits)


def _joint_values(values: np.ndarray) -> dict:
    return dict(zip(JOINT_NAMES, values.tolist(), strict=True))


def _joint_clip(limits: np.ndarray) -> dict[str, tuple[float, float]]:
    return {name: (lower, upper) for name, (lower, upper) in _joint_values(limits).items()}


def configure_position_action_mapping(cfg, version: str) -> None:
    """Set the native mapping before mjlab constructs the action term."""
    if version == LEGACY:
        return
    if version != MECHANICAL:
        raise ValueError("unknown position action mapping version")
    action = cfg.actions["joint_position"]
    if type(action) is not JointPositionActionCfg or tuple(action.actuator_names) != JOINT_NAMES:
        raise ValueError("mechanical mapping requires the native canonical Z1 position action")
    model = Scene(cfg.scene, device="cpu").compile()
    mapping = _mechanical_mapping(model_joint_limits(model, action.entity_name))
    action.offset = _joint_values(mapping.offset_rad)
    action.scale = _joint_values(mapping.scale_rad)
    action.clip = _joint_clip(mapping.clip_rad)
    action.use_default_offset = False


def _matches_tensor(actual, expected: np.ndarray) -> bool:
    values = actual.detach().cpu().numpy()
    return bool(np.array_equal(values, np.broadcast_to(expected.astype(values.dtype), values.shape)))


def live_position_action_mapping(env, version: str, *, saved=None) -> PositionActionMapping:
    """Validate the compiled model, native affine term and checkpoint identity."""
    if version not in MAPPING_VERSIONS:
        raise ValueError("unknown position action mapping version")
    action = env.action_manager.get_term("joint_position")
    if (type(action) is not JointPositionAction or tuple(action.target_names) != JOINT_NAMES
            or tuple(action.cfg.actuator_names) != JOINT_NAMES):
        raise ValueError("live position action must target the native canonical Z1 joint order")
    robot = env.scene[action.cfg.entity_name]
    model = env.sim.mj_model
    joint_ids = _model_joint_ids(model, action.cfg.entity_name)
    limits = model_joint_limits(model, action.cfg.entity_name)
    if not _matches_tensor(env.sim.model.jnt_range[..., joint_ids, :], limits):
        raise ValueError("runtime joint limits differ from the compiled Z1 joint limits")

    stiffness = env.action_manager.get_term("joint_stiffness")
    control_ids = stiffness.control_ids.detach().cpu().numpy()
    if (robot.indexing.joint_ids[action.target_ids].tolist() != joint_ids
            or stiffness.joint_names != JOINT_NAMES
            or not np.all(model.actuator_trntype[control_ids] == mujoco.mjtTrn.mjTRN_JOINT)
            or model.actuator_trnid[control_ids, 0].tolist() != joint_ids):
        raise ValueError("live position and stiffness actions must address the same canonical Z1 joints")

    if action.cfg.clip != _joint_clip(limits):
        raise ValueError("configured position clipping differs from the compiled Z1 joint limits")
    if version == MECHANICAL:
        mapping = _mechanical_mapping(limits)
        if action.cfg.offset != _joint_values(mapping.offset_rad):
            raise ValueError("configured position offset differs from the mechanical midpoint")
        expected_offset = mapping.offset_rad
        expected_scale = mapping.scale_rad
    else:
        contract = load_joint_position_contract(_STAGE1_CONTRACT_PATH)
        if not np.array_equal(limits, contract.physical_clip_rad):
            raise ValueError("compiled Z1 joint limits differ from the banked legacy position clip")
        expected_offset = contract.default_joint_pos_rad
        expected_scale = contract.scale_rad

    # mjlab exposes the affine tensors publicly. Its clip tensor is read-only here.
    if (action.cfg.use_default_offset != (version == LEGACY)
            or action.cfg.scale != _joint_values(expected_scale)
            or not _matches_tensor(action.offset, expected_offset)
            or not _matches_tensor(action.scale, expected_scale)
            or not _matches_tensor(action._clip, limits)):
        raise ValueError(f"live native position affine parameters or clipping differ from {version}")

    if version == LEGACY:
        # Retain the native tensor precision used by the historical IK inverse.
        mapping = PositionActionMapping(
            LEGACY, limits, action.offset[0].detach().cpu().numpy().copy(),
            action.scale[0].detach().cpu().numpy().copy(), contract.physical_clip_rad,
        )
    if saved is not None and METADATA_KEY in saved:
        try:
            recorded = json.dumps(saved[METADATA_KEY], sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise ValueError("invalid checkpoint position action mapping parameters") from error
        if recorded != json.dumps(mapping.metadata(), sort_keys=True, allow_nan=False):
            raise ValueError("checkpoint position action mapping differs from the live model and parameters")
    return mapping
