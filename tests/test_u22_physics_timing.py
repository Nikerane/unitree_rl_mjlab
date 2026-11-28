"""Keep U22's controller, policy, impulse and terminal clocks consistent."""

import math
from types import SimpleNamespace

import pytest
import torch

from mjlab.envs import ManagerBasedRlEnv
from scripts import z1_u22_timed_pair as tracking
from src.tasks.hammer.mdp.sampled_pd500 import (
    configure_sampled_pd500,
    install_sampled_pd500,
)
from src.tasks.hammer.mdp.spline_horizon import horizon_window_complete
from tests.test_first_strike_event import _arm, _tracker
from tests.test_sampled_pd500 import config


def test_u22_selects_two_ms_without_changing_shared_default():
    from scripts.z1_safety_factorial import build_config

    _, study = build_config("B", 0)
    tracking.configure_tracking_controller(study.env, gain_mode=study.sampled_pd500_gain_mode)
    assert study.env.sim.mujoco.timestep == .002
    assert study.env.decimation == 10
    assert tracking.configure_termination(study.env, 21, "contact") == 250
    assert study.env.terminations["nail_driven"].params == {"window_s": .2}
    legacy = config()
    configure_sampled_pd500(legacy)
    assert legacy.sim.mujoco.timestep == .00025
    assert legacy.decimation == 80


def test_u22_environment_keeps_20ms_policy_steps_and_200ms_contact_timer():
    from scripts.z1_safety_factorial import build_config
    from src.tasks.hammer.rl.impact_speed_wrapper import (
        configure_impact_speed_experiment,
        install_impact_speed_controller,
    )

    _, study = build_config("B", 0)
    cfg = study.env
    cfg.scene.num_envs = 2
    tracking.configure_tracking_controller(cfg, gain_mode=study.sampled_pd500_gain_mode)
    tracking.configure_termination(cfg, 21, "contact")
    configure_impact_speed_experiment(
        cfg, bounds=study.speed_bounds, cost=study.speed_cost, mode=study.speed_mode)
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        controller = install_impact_speed_controller(
            env, sampled_pd500=True, gain_mode=study.sampled_pd500_gain_mode)
        env.reset()
        for _ in range(2):
            obs, reward, _, _, _ = env.step(torch.zeros(2, 13))
            assert all(torch.isfinite(value).all() for value in obs.values())
            assert torch.isfinite(reward).all()
        assert controller.count == controller.updates == 20
        assert env.max_episode_length == 250
        assert env.cfg.terminations["nail_driven"].params == {"window_s": .2}
        assert controller.metadata()["physics_dt_s"] == .002
        # A completed first strike reaches exactly 200ms after the next policy
        # interval. Exercise the actual termination, collection and reset order.
        tracker = env._hammer_first_strike
        tracker._state.fill_(3)
        tracker.finalized.fill_(True)
        tracker.first_contact_time_s.fill_(.002)
        tracker._substep_count.fill_(91)
        _, _, terminated, truncated, _ = env.step(torch.zeros(2, 13))
        assert terminated.all() and not truncated.any()
        assert env.episode_length_buf.eq(0).all()
        assert controller.count == controller.updates == 30
    finally:
        env.close()


@pytest.mark.parametrize("dt,decimation,window", [(.002, 10, 25), (.00025, 80, 200)])
@pytest.mark.parametrize("mode", ["fixed", "variable"])
def test_live_controller_recalculates_at_500_hz_and_reports_actual_timing(dt, decimation, window, mode):
    cfg = config()
    configure_sampled_pd500(cfg, gain_mode=mode, physics_dt_s=dt)
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        controller = install_sampled_pd500(env, gain_mode=mode)
        env.reset()
        env.sim.data.ctrl[:] = 10.
        env.sim.step()
        first = controller.torque.clone()
        env.sim.data.ctrl[:] = -10.
        hold = round(.002 / dt)
        for _ in range(hold - 1):
            env.sim.step()
            torch.testing.assert_close(controller.torque, first, rtol=0, atol=0)
        assert controller.updates == 1
        env.sim.step()
        assert controller.updates == 2
        assert bool((controller.torque[:, controller.ids] < 0).all())
        for _ in range(decimation - hold - 1):
            env.sim.step()
        assert controller.count == decimation
        assert controller.updates == 10
        assert env.step_dt == .02
        torch.testing.assert_close(controller.startup_age, torch.full((2,), .2))
        assert env._hammer_first_strike._window == window
        assert env._hammer_substep_impulse._window == window
        assert env._hammer_substep_delivered._window == window
        assert env._hammer_substep_delivered._rearm_gap == window
        metadata = controller.metadata()
        assert metadata["physics_dt_s"] == dt
        assert metadata["pd_dt_s"] == .002
        assert metadata["policy_dt_s"] == .02
        assert metadata["event_window_s"] == .05
        env.sim.model.opt.timestep[0] = .001
        with pytest.raises(ValueError, match="timestep"):
            controller.metadata()
    finally:
        env.close()


@pytest.mark.parametrize("dt,decimation", [(.002, 10), (.00025, 80)])
def test_constant_force_integrates_for_50ms_and_contact_termination_waits_200ms(dt, decimation):
    window = round(.05 / dt)
    tracker, step = _tracker(window=window, physics_dt=dt, finalize_on_depth=False,
                             quality_instrumentation=False)
    env = tracker._env
    env.cfg = SimpleNamespace(episode_length_s=5.)
    _arm(step)
    for tick in range(window):
        step(head_z=.09, depth=.003, contact_on=True, downward_force=10.)
        assert bool(tracker.finalized[0]) == (tick == window - 1)
    assert tracker.delivered.item() == pytest.approx(.5, rel=1e-5)
    onset_tick = round(tracker.first_contact_time_s.item() / dt)
    final_tick = math.ceil((onset_tick + round(.2 / dt)) / decimation) * decimation
    while tracker._substep_count < final_tick:
        if tracker._substep_count % decimation == 0:
            assert not horizon_window_complete(env, .2).any()
        step(head_z=.09, depth=.003, contact_on=True, downward_force=100.)
    assert horizon_window_complete(env, .2).all()
    assert tracker.delivered.item() == pytest.approx(.5, rel=1e-5)


@pytest.mark.parametrize("dt", [.001, 0., True, float("nan")])
def test_unqualified_physics_timestep_is_rejected(dt):
    with pytest.raises(ValueError, match="physics"):
        configure_sampled_pd500(config(), physics_dt_s=dt)


@pytest.mark.parametrize("dt,period", [(.002, 10), (.00025, 80)])
@pytest.mark.parametrize("alpha", [1., .5, .25])
def test_inherited_ledger_and_critic_context_keep_physical_deadlines(dt, period, alpha):
    from src.tasks.hammer.mdp.spline_credit_deadline import CREDIT_EVENT_FIELDS, elapsed_contact_ticks
    from src.tasks.hammer.mdp.split_impulse import SplitImpulseDeliveredImpulse, event_observation
    from tests.test_split_impulse_campaign import event_env

    env = event_env(period)
    env.physics_dt = dt
    tracker = env._hammer_first_strike
    onset = torch.arange(3, 3 + period)
    tracker.first_contact_time_s = onset.float() * dt
    owner = SplitImpulseDeliveredImpulse(SimpleNamespace(params={"early_fraction": alpha}), env)
    early_ticks, final_ticks = round(.05 / dt), round(.2 / dt)
    early = ((onset + early_ticks + period - 1) // period) * period
    final = ((onset + final_ticks + period - 1) // period) * period
    total = torch.zeros(period)
    for tick in range(period, int(final.max()) + period, period):
        tracker._substep_count[:] = tick
        tracker.started = tick >= onset
        elapsed = elapsed_contact_ticks(env)
        tracker.finalized = elapsed >= early_ticks - 1
        env.reset_buf = tick >= final
        payout = owner(env, i_ref=.5, saturate=False, early_fraction=alpha) * env.step_dt
        expected = (early == tick).float() * alpha + (final == tick).float() * (1 - alpha)
        torch.testing.assert_close(payout, expected)
        total += payout
        obs = torch.cat([event_observation(env, field=f) for f in CREDIT_EVENT_FIELDS], -1)
        torch.testing.assert_close(obs[:, 1], (elapsed.float() / final_ticks).clamp(0., 1.))
        pending = ((early <= tick) & (final > tick)).float() * (1 - alpha)
        torch.testing.assert_close(obs[:, 2], pending)
        torch.testing.assert_close(obs[:, 3], torch.where(pending > 0, (final - tick).float() / final_ticks, 0.))
    torch.testing.assert_close(total, torch.ones(period))


@pytest.mark.parametrize("dt", [.002, .00025])
def test_inherited_depth_observer_keeps_200ms_completion_boundary(dt):
    from tests.test_depth_reward031 import scene_env, sample

    env = scene_env("A2")
    env.physics_dt = dt
    tracker = env._hammer_first_strike
    tracker.first_contact_time_s.fill_(dt)
    sample(env, [.030, .030])
    tracker._substep_count.fill_(round(.2 / dt))
    env.common_step_counter += 1
    assert env._z1_depth_credit031.collect()["completion_paid"].eq(0).all()
    sample(env, [.030, .030])
    env.common_step_counter += 1
    env.reset_buf.fill_(True)
    assert env._z1_depth_credit031.collect()["completion_paid"].eq(1).all()
