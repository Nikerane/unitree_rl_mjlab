"""Nonphysical checks for the isolated contact-relative training horizon."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from src.tasks.hammer.mdp.spline_curriculum import accepted_strike_window_complete
from src.tasks.hammer.mdp.spline_horizon import horizon_window_complete


def horizon_module():
    from src.tasks.hammer.config.z1 import spline_horizon_cfg
    return spline_horizon_cfg


@pytest.mark.parametrize("arm,window", [("native50", .05), ("extended200", .2)])
def test_horizon_config_changes_only_contact_timer_and_preserves_legacy_d(arm, window):
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from src.tasks.hammer.mdp.spline_learning_variants import TASKS
    from tests.test_spline_speed_variants import config_value
    module = horizon_module()
    for play in (False, True):
        original = load_env_cfg(TASKS["D"], play=play)
        baseline = config_value(original)
        cfg = load_env_cfg(module.TASKS[arm], play=play)
        term = cfg.terminations["nail_driven"]
        assert term.func is horizon_window_complete
        assert term.time_out is False
        assert term.params == {"window_s": window}
        term.func = accepted_strike_window_complete
        term.params["window_s"] = .05
        assert config_value(cfg) == baseline
        assert config_value(load_env_cfg(TASKS["D"], play=play)) == baseline
        assert config_value(load_rl_cfg(module.TASKS[arm])) == config_value(load_rl_cfg(TASKS["D"]))


@pytest.mark.parametrize("window", [.05, .2])
def test_first_normal_policy_boundary_after_timer_is_true_terminal(window):
    # Substep contact may occur anywhere within a 20 ms policy step.
    for phase in (0., .00025, .00975, .01975):
        samples = torch.arange(1, 30, dtype=torch.float64) * .02 - phase
        tracker = SimpleNamespace(started=torch.ones(len(samples), dtype=torch.bool),
                                  elapsed_since_contact_s=samples)
        flags = accepted_strike_window_complete(SimpleNamespace(_hammer_first_strike=tracker), window)
        first = samples[flags][0].item()
        assert window - 1e-7 <= first < window + .02
        tracker.started.zero_()
        assert not accepted_strike_window_complete(SimpleNamespace(_hammer_first_strike=tracker), window).any()


@pytest.mark.parametrize("arm,window", [("native50", .05), ("extended200", .2)])
@pytest.mark.parametrize("cause", ["completion", "failure", "timeout"])
def test_credit_waits_for_real_reset_and_pays_once_without_changing_flags(arm, window, cause):
    from tests.test_spline_boundary_credit import setup_credit, accepted_onset
    env, _, tracker, params, reward = setup_credit(0.)
    accepted_onset(tracker)
    assert reward(env, **params).eq(0).all()
    tracker.elapsed_since_contact_s[:] = window - .001
    assert reward(env, **params).eq(0).all()
    if cause == "completion":
        tracker.elapsed_since_contact_s[0] = window
        env.reset_buf = accepted_strike_window_complete(env, window)
        env.reset_terminated = env.reset_buf.clone()
    else:
        env.reset_buf[0] = True
        getattr(env, "reset_terminated" if cause == "failure" else "reset_time_outs")[0] = True
    flags = deepcopy((env.reset_terminated, env.reset_time_outs))
    torch.testing.assert_close(reward(env, **params) * env.step_dt, torch.tensor([1., 0.]))
    assert reward(env, **params).eq(0).all()
    for got, want in zip((env.reset_terminated, env.reset_time_outs), flags):
        torch.testing.assert_close(got, want)
    assert horizon_module().WINDOWS_S[arm] == window


def test_metadata_distinguishes_horizons_without_relabeling_old_contract():
    from src.tasks.hammer.rl.impact_speed_contract import (
        _spline_reward_profile, validate_impact_speed_metadata,
    )
    from tests.test_spline_boundary_credit import setup_credit
    module = horizon_module()
    contracts = []
    for arm, window in module.WINDOWS_S.items():
        env, _, _, params, reward = setup_credit(0.)
        credit = SimpleNamespace(func=reward, weight=1., params={"onset_fraction": 0.})
        term = SimpleNamespace(func=horizon_window_complete, params={"window_s": window})
        env.reward_manager = SimpleNamespace(active_terms=["accepted_spline_strike"], get_term_cfg=lambda name: credit)
        env.termination_manager = SimpleNamespace(get_term_cfg=lambda name: term)
        profile = _spline_reward_profile(env)
        assert profile["termination"]["impl"] == "src.tasks.hammer.mdp.spline_horizon.horizon_window_complete"
        term.func = accepted_strike_window_complete
        legacy_profile = _spline_reward_profile(env)
        assert legacy_profile["termination"]["impl"] == "src.tasks.hammer.mdp.spline_curriculum.accepted_strike_window_complete"
        term.func = horizon_window_complete
        expected = f"accepted_strike_{round(window * 1000)}ms_window_complete_not_nail_depth"
        assert profile["termination"]["success_semantics"] == expected
        assert profile["termination"]["params"] == {"window_s": window}
        assert profile["credit_timing"]["eligible_failure_and_timeout"] == "pay_remaining_balance_once"
        contract = {"schema_version": "impact_speed_v1", "reward_profile": profile}
        validate_impact_speed_metadata(contract, contract)
        contracts.append(contract)
    with pytest.raises(ValueError, match="metadata mismatch"):
        validate_impact_speed_metadata(contracts[0], contracts[1])


@pytest.mark.parametrize("arm", ["", "D", "extended", "native", None])
def test_unadmitted_horizon_names_are_rejected(arm):
    with pytest.raises(ValueError, match="horizon arm"):
        horizon_module().spline_horizon_env_cfg(play=False, arm=arm)
