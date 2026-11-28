"""The startup treatment changes delivered targets, not raw policy processing."""

import pytest
import torch

from mjlab.envs import ManagerBasedRlEnv
from src.tasks.hammer.config.z1 import _spline_speed_variant_env_cfg
from src.tasks.hammer.mdp.sampled_pd500 import (
    configure_sampled_pd500,
    install_sampled_pd500,
)
from src.tasks.hammer.mdp.trackability import joint_target_squared_error


@pytest.fixture
def make_env():
    environments = []

    def build(ramp_s=0.1, *, variant=None, through_wrapper=False):
        if variant is None:
            cfg = _spline_speed_variant_env_cfg(play=True, variant="O")
        else:
            from src.tasks.hammer.config.z1.spline_learning_cfg import spline_learning_env_cfg
            cfg = spline_learning_env_cfg(play=True, variant=variant)
        cfg.scene.num_envs = 2
        configure_sampled_pd500(cfg, gain_mode="variable")
        env = ManagerBasedRlEnv(cfg, device="cpu")
        environments.append(env)
        if through_wrapper:
            from src.tasks.hammer.rl.impact_speed_wrapper import install_impact_speed_controller
            controller = install_impact_speed_controller(
                env, sampled_pd500=True, gain_mode="variable")
        else:
            controller = install_sampled_pd500(
                env, gain_mode="variable", startup_ramp_s=ramp_s
            )
        env.reset(seed=14)
        return env, controller

    yield build
    for env in environments:
        env.close()


def _apply(env, actions):
    env.action_manager.process_action(actions)
    env.action_manager.apply_action()
    env.scene.write_data_to_sim()


def test_ramp_starts_at_measured_pose_after_encoder_correction_without_mutating_raw(make_env):
    env, controller = make_env()
    position = env.action_manager.get_term("joint_position")
    reset = env.sim.data.qpos[:, controller.qids[controller.ids]].clone()
    position._entity.data.encoder_bias[:, position.target_ids] = 0.02
    actions = torch.zeros(2, 13)
    actions[:, :6] = 0.5
    actions[:, 6:12] = torch.tensor([-1., 0., 1., -.5, .5, 0.])
    _apply(env, actions)
    raw = env.sim.data.ctrl.clone()
    raw_joint_targets = position._entity.data.joint_pos_target.clone()
    env.sim.data.qvel[:, controller.vids[controller.ids]] = 0.

    env.sim.step()

    torch.testing.assert_close(controller.requested_joint_position, raw[:, controller.ids])
    torch.testing.assert_close(controller.applied_joint_position, reset, rtol=0, atol=0)
    torch.testing.assert_close(controller.requested_torque[:, controller.ids], torch.zeros(2, 6))
    torch.testing.assert_close(env.sim.data.ctrl[:], raw, rtol=0, atol=0)
    torch.testing.assert_close(position._entity.data.joint_pos_target, raw_joint_targets, rtol=0, atol=0)
    torch.testing.assert_close(controller.applied_kp[0], torch.tensor([204.8, 384., 480., 256./1.25**.5, 192.*1.25**.5, 128.]))


@pytest.mark.parametrize("ramp_s", [0., .1])
def test_actual_reset_clock_advances_with_physics_and_ignores_policy_episode_counter(make_env, ramp_s):
    env, controller = make_env(ramp_s)
    env.episode_length_buf[:] = 873
    torch.testing.assert_close(controller.startup_age, torch.zeros(2))
    for _ in range(80):
        env.sim.step()
    torch.testing.assert_close(controller.startup_age, torch.full((2,), .2))
    assert torch.equal(controller.physics_substeps_since_reset, torch.full((2,), 80))

    env.sim.data.qpos[:, controller.qids[controller.ids]] += .2
    env._reset_idx(torch.tensor([0]))
    physical_reset = env.sim.data.qpos[0, controller.qids[controller.ids]]
    torch.testing.assert_close(controller.reset_joint_position[0], physical_reset, rtol=0, atol=0)
    torch.testing.assert_close(controller.startup_age, torch.tensor([0., .2]))
    assert torch.equal(controller.physics_substeps_since_reset, torch.tensor([0, 80]))


def test_ramp_interpolates_at_pd_samples_and_holds_between_them(make_env):
    env, controller = make_env()
    reset = controller.reset_joint_position.clone()
    raw = reset + .1
    env.sim.data.ctrl[:, controller.ids] = raw
    env.sim.step()
    first_torque = controller.torque.clone()
    for _ in range(7):
        env.sim.step()
        torch.testing.assert_close(controller.applied_joint_position, reset, rtol=0, atol=0)
        torch.testing.assert_close(controller.torque, first_torque, rtol=0, atol=0)
    env.sim.step()
    torch.testing.assert_close(controller.applied_joint_position, reset + .002)
    assert controller.updates == 2
    assert controller.count == 9


def test_ramp_has_exact_raw_target_and_torque_parity_at_and_after_100ms(make_env):
    env, controller = make_env()
    for _ in range(400):
        env.sim.step()
    env.sim.data.qpos[:, controller.qids] = 0.
    env.sim.data.qvel[:, controller.vids] = .25
    env.sim.data.ctrl[:] = .02
    env.sim.step()
    torch.testing.assert_close(controller.applied_joint_position, torch.full((2, 6), .02), rtol=0, atol=0)
    torch.testing.assert_close(controller.requested_torque[:, controller.ids], torch.tensor([3.52, 6.08, 6.08, 3.52, 2.24, .96]).expand(2, -1))
    torch.testing.assert_close(controller.startup_age, torch.ones(2))
    for _ in range(7):
        env.sim.step()
    env.sim.data.ctrl[:, controller.ids] = -.01
    env.sim.step()
    torch.testing.assert_close(controller.applied_joint_position, torch.full((2, 6), -.01), rtol=0, atol=0)


def test_partial_reset_restarts_only_its_ramp_and_trackability_uses_delivered_target(make_env):
    env, controller = make_env()
    actions = torch.zeros(2, 13)
    actions[:, :6] = .5
    _apply(env, actions)
    env.sim.step()
    arm_cfg = env.reward_manager.get_term_cfg("r_tt").params["robot_cfg"]
    actual = env.scene["robot"].data.joint_pos[:, arm_cfg.joint_ids]
    expected = ((controller.applied_joint_position - actual) ** 2).sum(-1)
    torch.testing.assert_close(joint_target_squared_error(env, arm_cfg), expected)
    assert bool((joint_target_squared_error(env, arm_cfg) < .001).all())
    raw_cost = ((env.scene["robot"].data.joint_pos_target[:, arm_cfg.joint_ids] - actual) ** 2).sum(-1)
    assert bool((raw_cost > .01).all())
    for _ in range(79):
        env.sim.step()
    other_clock = controller.physics_substeps_since_reset[1].clone()
    other_target = controller.applied_joint_position[1].clone()
    env.reset(env_ids=torch.tensor([0]))
    assert controller.physics_substeps_since_reset[0] == 0
    assert controller.physics_substeps_since_reset[1] == other_clock
    torch.testing.assert_close(controller.applied_joint_position[1], other_target, rtol=0, atol=0)
    torch.testing.assert_close(joint_target_squared_error(env, arm_cfg)[0], torch.tensor(0.))
    _apply(env, actions)
    env.sim.step()
    torch.testing.assert_close(controller.applied_joint_position[0], controller.reset_joint_position[0], rtol=0, atol=0)


def test_controller_metadata_distinguishes_ramp_and_checks_reset_hook(make_env):
    _, baseline = make_env(0.)
    env, ramp = make_env(.1)
    assert "startup_target_ramp" not in baseline.metadata()
    assert ramp.metadata()["startup_target_ramp"]["duration_s"] == .1
    env._reset_idx = ramp.original_reset_idx
    with pytest.raises(ValueError, match="installed"):
        ramp.metadata()


@pytest.mark.parametrize("variant", [None, "A", "N", "R"])
def test_controller_wrapper_ramps_only_R_physical_target(make_env, variant):
    env, controller = make_env(variant=variant, through_wrapper=True)
    actions = torch.zeros(2, 13)
    actions[:, :6] = .5
    _apply(env, actions)
    raw = env.sim.data.ctrl[:, controller.ids].clone()
    env.sim.step()
    expected = controller.reset_joint_position if variant == "R" else raw
    torch.testing.assert_close(controller.applied_joint_position, expected, rtol=0, atol=0)


def test_ramp_trackability_rejects_mismatched_joint_order(make_env):
    env, controller = make_env()
    arm_cfg = env.reward_manager.get_term_cfg("r_tt").params["robot_cfg"]
    controller.joint_ids = tuple(reversed(controller.joint_ids))
    with pytest.raises(ValueError, match="joint order"):
        joint_target_squared_error(env, arm_cfg)


@pytest.mark.parametrize("sampled,mode", [(False, "fixed"), (True, "fixed"), (False, "variable")])
def test_learning_controller_configuration_rejects_nonvariable_execution(sampled, mode):
    from src.tasks.hammer.config.z1.spline_learning_cfg import spline_learning_env_cfg
    from src.tasks.hammer.rl.impact_speed_wrapper import configure_impact_speed_controller
    cfg = spline_learning_env_cfg(play=True, variant="R")
    with pytest.raises(ValueError, match="learning treatment"):
        configure_impact_speed_controller(cfg, sampled_pd500=sampled, gain_mode=mode)


@pytest.mark.parametrize("duration", [-.1, .02, .2, float("nan"), True])
def test_only_approved_ramp_duration_is_accepted(make_env, duration):
    with pytest.raises(ValueError, match="startup_ramp_s"):
        make_env(duration)
