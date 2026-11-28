"""Pure source-path adjudication: no simulation or environment constructors."""
from types import SimpleNamespace

import pytest
import torch

from src.tasks.hammer.mdp.first_strike import FirstStrikeEventTracker
from src.tasks.hammer.mdp.spline_curriculum import accepted_strike_window_complete
from src.tasks.hammer.rl.cat_ppo import CatPPO


@pytest.mark.parametrize("dt,decimation", [(.002, 10), (.00025, 80)])
@pytest.mark.parametrize("window", [.05, .2])
def test_real_timer_expression_across_20_second_episode(window, dt, decimation):
    # Base and actual sampled-PD controller timings, both 20 ms policy. Every feasible
    # onset count includes every policy-step phase and all reset-relative ages.
    onset = torch.arange(1, round(20. / dt) - round(window / dt) + 1, dtype=torch.int64)
    tracker = object.__new__(FirstStrikeEventTracker)
    tracker._env = SimpleNamespace(physics_dt=dt)
    tracker._state = torch.full_like(onset, 2)
    tracker._first_contact_time_s = onset.float() * dt
    first_policy_count = ((onset + decimation - 1) // decimation) * decimation
    ideal_first = ((onset + round(window / dt) + decimation - 1) // decimation) * decimation
    found = torch.zeros_like(onset)
    max_error = 0.
    for offset in range(12):
        tracker._substep_count = first_policy_count + offset * decimation
        actual = tracker.elapsed_since_contact_s
        physical = (tracker._substep_count - onset).double() * dt
        max_error = max(max_error, (actual.double() - physical).abs().max().item())
        flags = accepted_strike_window_complete(SimpleNamespace(_hammer_first_strike=tracker), window)
        found = torch.where((found == 0) & flags, tracker._substep_count, found)
    delayed = found - ideal_first
    print(f"dt={dt}s decimation={decimation} window={window}s max_elapsed_error={max_error:.12g}s "
          f"late_worlds={(delayed > 0).sum().item()} "
          f"early_worlds={(delayed < 0).sum().item()} "
          f"max_delay={delayed.max().item() * dt:.12g}s")
    if (delayed > 0).any():
        ix = (delayed > 0).nonzero()[0].item()
        boundary = ideal_first[ix].item()
        elapsed = (torch.tensor(boundary, dtype=torch.float32) * dt
                   - tracker._first_contact_time_s[ix]).item()
        print(f"first_counterexample onset_count={onset[ix].item()} "
              f"onset_s={onset[ix].item() * dt:.12g} "
              f"ideal_boundary_count={boundary} actual_elapsed_s={elapsed:.12g} "
              f"physical_elapsed_s={(boundary-onset[ix].item()) * dt:.12g}")
    assert (found > 0).all()
    assert (delayed > 0).any(), "retain evidence of the historical float32 boundary defect"
    assert (delayed >= 0).all()


def test_intermediate_soft_cat_delta_reduces_later_payout_without_hard_reset():
    def returns(intermediate_delta):
        rewards = torch.zeros(11, 1, 1)
        rewards[-1] = 1.
        soft = torch.zeros_like(rewards)
        soft[5] = intermediate_delta
        hard = torch.zeros_like(rewards, dtype=torch.uint8)
        hard[-1] = 1
        st = SimpleNamespace(num_transitions_per_env=11, rewards=rewards,
                             values=torch.zeros_like(rewards), dones=hard,
                             soft_dones=soft, returns=torch.zeros_like(rewards))
        alg = SimpleNamespace(storage=st, gamma=.99, lam=.95,
                              normalize_advantage_per_mini_batch=True,
                              critic=lambda obs: torch.zeros(1, 1))
        CatPPO.compute_returns(alg, None)
        return st.returns
    clean, violated = returns(0.), returns(.5)
    assert clean[-1].item() == violated[-1].item() == 1.
    assert violated[0].item() == pytest.approx(clean[0].item() * .5)
    assert violated[6].item() == clean[6].item()


@pytest.mark.parametrize("dt,decimation", [(.002, 10), (.00025, 80)])
@pytest.mark.parametrize("window", [.05, .2])
def test_opt_in_integer_timer_all_phases_and_ages(window, dt, decimation):
    from src.tasks.hammer.mdp.spline_horizon import horizon_window_complete
    onset = torch.arange(1, round(20. / dt) + 1, dtype=torch.int64)
    tracker = object.__new__(FirstStrikeEventTracker)
    tracker._state = torch.full_like(onset, 2)
    tracker._first_contact_time_s = onset.float() * dt
    ticks = round(window / dt)
    boundary = ((onset + ticks + decimation - 1) // decimation) * decimation
    env = SimpleNamespace(_hammer_first_strike=tracker, physics_dt=dt,
                          cfg=SimpleNamespace(episode_length_s=20.))
    # Reconstructing the stored timestamps recovers every exact onset tick.
    assert torch.equal(torch.round(tracker.first_contact_time_s.double() / dt).long(), onset)
    tracker._substep_count = boundary - decimation
    assert not horizon_window_complete(env, window).any()
    tracker._substep_count = boundary
    assert horizon_window_complete(env, window).all()
    tracker._state.zero_()
    tracker._first_contact_time_s.zero_()
    tracker._substep_count.zero_()
    assert not horizon_window_complete(env, window).any()


@pytest.mark.parametrize("dt,window,episode", [(.001, .05, 20.), (.00025, .1, 20.),
                                                (.002, .2, 21.), (.002, .05, 0.)])
def test_opt_in_timer_refuses_unadmitted_domain(dt, window, episode):
    from src.tasks.hammer.mdp.spline_horizon import horizon_window_complete
    env = SimpleNamespace(physics_dt=dt, cfg=SimpleNamespace(episode_length_s=episode))
    with pytest.raises(ValueError):
        horizon_window_complete(env, window)


def test_actual_sampled_controller_configuration_selects_swept_timing():
    from src.tasks.hammer.mdp.sampled_pd500 import configure_sampled_pd500
    cfg = SimpleNamespace(sim=SimpleNamespace(mujoco=SimpleNamespace(timestep=.002)),
                          decimation=10,
                          actions=dict.fromkeys(("joint_position", "joint_stiffness", "strike_speed")),
                          metrics={name: SimpleNamespace(params={}) for name in
                                   ("first_strike", "substep_impulse", "substep_delivered")})
    configure_sampled_pd500(cfg, gain_mode="variable")
    assert cfg.sim.mujoco.timestep == .00025
    assert cfg.decimation == 80
