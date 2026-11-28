"""Contract tests for the timed study's native joint-position actions."""

from copy import deepcopy

import mujoco
import numpy as np
import pytest
import torch

from scripts.z1_safety_factorial import build_config
from scripts.z1_u22_timed_pair import configure_tracking_controller
from src.tasks.hammer.config.z1 import position_action_mapping as mapping
from src.tasks.hammer.rl.impact_speed_wrapper import (
    configure_impact_speed_experiment,
    install_impact_speed_controller,
)


LIMITS = np.array([
    [-2.61799, 2.61799],
    [0., 2.96706],
    [-2.87979, 0.],
    [-1.51844, 1.51844],
    [-1.34390, 1.34390],
    [-2.79253, 2.79253],
])
MIDPOINT = np.array([0., 1.48353, -1.439895, 0., 0., 0.])


@pytest.fixture(scope="module", params=[mapping.MECHANICAL, mapping.LEGACY])
def mode_env(request):
    from mjlab.envs import ManagerBasedRlEnv

    _, study = build_config("B", 0)
    cfg = study.env
    cfg.scene.num_envs = 4
    configure_tracking_controller(cfg, gain_mode=study.sampled_pd500_gain_mode)
    configure_impact_speed_experiment(
        cfg, bounds=study.speed_bounds, cost=study.speed_cost, mode=study.speed_mode)
    mapping.configure_position_action_mapping(cfg, request.param)
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        controller = install_impact_speed_controller(
            env, sampled_pd500=True, gain_mode=study.sampled_pd500_gain_mode)
        yield request.param, env, controller
    finally:
        env.close()


def test_native_joint_position_targets_use_the_selected_affine_mapping(mode_env):
    version, env, _ = mode_env
    env.reset()
    live = mapping.live_position_action_mapping(env, version)
    native = env.action_manager.get_term("joint_position")
    custom = [-.25, .5, -.5, 1., -.75, .25]
    actions = torch.tensor([[-1.] * 6, [0.] * 6, [1.] * 6, custom])
    native.process_actions(actions)
    native.apply_actions()
    actual = env.scene["robot"].data.joint_pos_target[:, native.target_ids].cpu().numpy()
    if version == mapping.MECHANICAL:
        expected = np.vstack((LIMITS[:, 0], MIDPOINT, LIMITS[:, 1],
                              [-.6544975, 2.225295, -2.1598425, 1.51844, -1.007925, .6981325]))
        assert not native.cfg.use_default_offset
    else:
        expected = np.clip(native.offset.cpu().numpy() + actions.numpy() * native.scale.cpu().numpy(),
                           LIMITS[:, 0], LIMITS[:, 1])
        assert native.cfg.use_default_offset
    np.testing.assert_allclose(actual, expected, atol=3e-7, rtol=0)
    np.testing.assert_array_equal(live.joint_limits_rad, LIMITS)


def test_live_inverse_accepts_endpoint_roundoff_and_rejects_outside_targets(mode_env):
    version, env, _ = mode_env
    live = mapping.live_position_action_mapping(env, version)
    bounds = live.command_bounds_rad
    desired = np.vstack((bounds[:, 0], bounds.mean(axis=1), bounds[:, 1])).astype(np.float32)
    raw = live.inverse(desired)
    np.testing.assert_allclose(raw * live.scale_rad + live.offset_rad, desired, atol=3e-7, rtol=0)
    assert np.max(np.abs(raw)) <= 1.

    for bad in (np.r_[bounds[0, 1] + 1e-4, desired[1, 1:]],
                np.r_[np.nan, desired[1, 1:]], desired[:, :5]):
        with pytest.raises(ValueError):
            live.inverse(bad)


def test_live_mapping_rejects_compiled_model_drift(mode_env):
    version, env, _ = mode_env
    model = env.sim.mj_model
    joint = model.joint("robot/joint2").id
    saved_range = model.jnt_range[joint].copy()
    try:
        model.jnt_range[joint, 1] += .001
        with pytest.raises(ValueError, match="limit"):
            mapping.live_position_action_mapping(env, version)
    finally:
        model.jnt_range[joint] = saved_range


def test_compiler_reads_joint_limits_by_name_and_checks_hinge_and_limit_status():
    joints = "".join(
        f'<body><joint name="robot/joint{i}" range="{-i} {i + 1}"/><geom size=".01"/></body>'
        for i in reversed(range(1, 7))
    )
    model = mujoco.MjModel.from_xml_string(
        f'<mujoco><compiler angle="radian"/><worldbody>{joints}</worldbody></mujoco>')
    np.testing.assert_array_equal(
        mapping.model_joint_limits(model, "robot"), [[-i, i + 1] for i in range(1, 7)])
    joint = model.joint("robot/joint2").id
    model.jnt_limited[joint] = False
    with pytest.raises(ValueError, match="limited hinge"):
        mapping.model_joint_limits(model, "robot")
    model.jnt_limited[joint] = True
    model.jnt_type[joint] = mujoco.mjtJoint.mjJNT_SLIDE
    with pytest.raises(ValueError, match="limited hinge"):
        mapping.model_joint_limits(model, "robot")
    model.jnt_type[joint] = mujoco.mjtJoint.mjJNT_HINGE
    model.jnt_range[joint, 1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        mapping.model_joint_limits(model, "robot")


def test_checkpoint_mapping_selection_keeps_unmarked_objectives_legacy():
    legacy = {"coefficient_per_m2": 100., "termination": {"mode": "contact"}}
    original = deepcopy(legacy)
    assert mapping.select_position_action_mapping(None, None) == mapping.MECHANICAL
    assert mapping.select_position_action_mapping(None, mapping.LEGACY) == mapping.LEGACY
    assert mapping.select_position_action_mapping(legacy, None) == mapping.LEGACY
    assert legacy == original
    with pytest.raises(ValueError, match="must match"):
        mapping.select_position_action_mapping(legacy, mapping.MECHANICAL)
    with pytest.raises(ValueError, match="version"):
        mapping.select_position_action_mapping({mapping.METADATA_KEY: None}, None)


def test_versioned_checkpoint_metadata_must_match_the_live_map(mode_env):
    version, env, _ = mode_env
    metadata = mapping.live_position_action_mapping(env, version).metadata()
    objective = {mapping.METADATA_KEY: metadata}
    assert mapping.select_position_action_mapping(objective, None) == version
    opposite = mapping.LEGACY if version == mapping.MECHANICAL else mapping.MECHANICAL
    with pytest.raises(ValueError, match="must match"):
        mapping.select_position_action_mapping(objective, opposite)
    mapping.live_position_action_mapping(env, version, saved=objective)
    for key, replacement in (
        ("joint_names", list(reversed(metadata["joint_names"]))),
        ("joint_limits_rad", LIMITS[::-1].tolist()),
        ("offset_rad", [0.] * 6),
        ("scale_rad", [1.] * 6),
        ("clip_rad", [[-1., 1.]] * 6),
        ("source", "different source"),
    ):
        bad = {mapping.METADATA_KEY: {**metadata, key: replacement}}
        with pytest.raises(ValueError, match="checkpoint"):
            mapping.live_position_action_mapping(env, version, saved=bad)


@pytest.mark.parametrize("drift", ["configured_scale", "configured_offset", "second_world_offset"])
def test_unmarked_checkpoint_requires_banked_native_parameters(drift):
    from dataclasses import replace

    from mjlab.envs import ManagerBasedRlEnv

    _, study = build_config("B", 0)
    cfg = study.env
    cfg.scene.num_envs = 2
    configure_tracking_controller(cfg, gain_mode=study.sampled_pd500_gain_mode)
    configure_impact_speed_experiment(
        cfg, bounds=study.speed_bounds, cost=study.speed_cost, mode=study.speed_mode)
    if drift == "configured_scale":
        cfg.actions["joint_position"].scale["joint1"] *= 2.
    elif drift == "configured_offset":
        robot_cfg = cfg.scene.entities["robot"]
        joint_pos = dict(robot_cfg.init_state.joint_pos)
        joint_pos["joint1"] += .01
        robot_cfg.init_state = replace(robot_cfg.init_state, joint_pos=joint_pos)

    historical_objective = {"coefficient_per_m2": 100., "termination": {"mode": "contact"}}
    version = mapping.select_position_action_mapping(historical_objective, None)
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        if drift == "second_world_offset":
            action = env.action_manager.get_term("joint_position")
            env.scene["robot"].data.default_joint_pos[1, action.target_ids[0]] += .01
            action.offset[1, 0] += .01
        with pytest.raises(ValueError, match="banked"):
            mapping.live_position_action_mapping(env, version, saved=historical_objective)
    finally:
        env.close()
