"""Pure configuration isolation for the eight credit-deadline/critic cells."""

from copy import deepcopy
import importlib

import pytest

from src.tasks.hammer.config.z1.spline_horizon_cfg import (
    TASKS as HORIZON_TASKS,
    spline_horizon_env_cfg,
)
from src.tasks.hammer.config.z1.spline_learning_cfg import spline_credit_rl_cfg
from tests.test_spline_speed_variants import config_value


DEADLINES = (50, 100, 150, 200)
MODES = ("current", "event")
FIELDS = ("credit_contact_seen", "credit_contact_age", "credit_unpaid", "credit_time_to_payout")


def experiment():
    name = "src.tasks.hammer.config.z1.spline_credit_critic_cfg"
    assert importlib.util.find_spec(name) is not None, "credit/critic configuration module is missing"
    return importlib.import_module(name)


def test_exact_matrix_has_eight_distinct_explicit_task_identities():
    module = experiment()
    assert module.DEADLINES_MS == DEADLINES
    assert module.CRITIC_MODES == MODES
    assert set(module.TASKS) == {(deadline, mode) for deadline in DEADLINES for mode in MODES}
    assert len(set(module.TASKS.values())) == 8
    for (deadline, mode), task in module.TASKS.items():
        assert task == HORIZON_TASKS["extended200"] + f"-Credit{deadline}-Critic{mode.title()}"


@pytest.mark.parametrize("play", [False, True])
@pytest.mark.parametrize("deadline", DEADLINES)
@pytest.mark.parametrize("mode", MODES)
def test_each_cell_changes_only_credit_and_declared_critic_features(play, deadline, mode):
    module = experiment()
    from src.tasks.hammer.mdp.spline_credit_deadline import (
        CREDIT_EVENT_FIELDS, DeadlineSplineStrikeReward, credit_event_observation,
    )

    baseline = spline_horizon_env_cfg(play=play, arm="extended200")
    expected = config_value(baseline)
    cfg = module.credit_critic_env_cfg(
        play=play, credit_deadline_ms=deadline, critic_mode=mode,
    )
    reward = cfg.rewards["accepted_spline_strike"]
    assert reward.func is DeadlineSplineStrikeReward
    assert reward.weight == 1.
    assert reward.params == {
        **{key: value for key, value in baseline.rewards["accepted_spline_strike"].params.items()
           if key != "onset_fraction"},
        "credit_deadline_ms": deadline,
    }
    assert type(reward.params["credit_deadline_ms"]) is int
    assert "onset_fraction" not in reward.params
    assert config_value(cfg.observations["actor"]) == config_value(baseline.observations["actor"])
    assert cfg.terminations["nail_driven"].params == {"window_s": .2}
    assert not cfg.terminations["nail_driven"].time_out
    assert cfg.observations["critic"].enable_corruption is False
    assert tuple(CREDIT_EVENT_FIELDS) == FIELDS
    if mode == "event":
        assert tuple(cfg.observations["critic"].terms) == (
            *baseline.observations["critic"].terms, *FIELDS,
        )
        for field in FIELDS:
            term = cfg.observations["critic"].terms.pop(field)
            assert term.func is credit_event_observation
            assert term.params == {"field": field, "credit_deadline_ms": deadline}
            assert term.noise is None
            assert term.clip is None and term.scale is None
            assert term.history_length == 0
            assert term.delay_min_lag == term.delay_max_lag == term.delay_hold_prob == term.delay_update_period == 0
    else:
        assert all(field not in cfg.observations["critic"].terms for field in FIELDS)
    # Undo precisely the intended treatment, then compare the entire config.
    cfg.rewards["accepted_spline_strike"] = deepcopy(baseline.rewards["accepted_spline_strike"])
    assert config_value(cfg) == expected
    assert config_value(spline_horizon_env_cfg(play=play, arm="extended200")) == expected


@pytest.mark.parametrize("mode", MODES)
def test_rl_config_changes_only_event_critic_class(mode):
    module = experiment()
    baseline = spline_credit_rl_cfg("D")
    cfg = module.credit_critic_rl_cfg(critic_mode=mode)
    assert config_value(cfg.actor) == config_value(baseline.actor)
    if mode == "event":
        assert cfg.critic.class_name == "src.tasks.hammer.rl.spline_credit_critic:CreditEventCritic"
        cfg.critic.class_name = baseline.critic.class_name
    assert config_value(cfg) == config_value(baseline)
    assert config_value(spline_credit_rl_cfg("D")) == config_value(baseline)


@pytest.mark.parametrize("deadline", [True, False, 50., "50", None, 0, 49, 250, float("nan")])
def test_unadmitted_or_noninteger_deadline_is_refused(deadline):
    with pytest.raises(ValueError, match="deadline"):
        experiment().credit_critic_env_cfg(play=False, credit_deadline_ms=deadline, critic_mode="current")


@pytest.mark.parametrize("mode", [None, True, "Current", "enriched", "", []])
def test_undeclared_critic_mode_is_refused_by_both_factories(mode):
    module = experiment()
    with pytest.raises(ValueError, match="critic"):
        module.credit_critic_env_cfg(play=False, credit_deadline_ms=50, critic_mode=mode)
    with pytest.raises(ValueError, match="critic"):
        module.credit_critic_rl_cfg(critic_mode=mode)


def test_registration_exposes_all_eight_configs_and_legacy_runner_without_aliasing():
    module = experiment()
    from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
    from src.tasks.hammer.rl.runner import HammerOnPolicyRunner

    registered = set(module.TASKS.values()) & set(list_tasks())
    assert not registered or registered == set(module.TASKS.values()), "partial matrix must not masquerade as registered"
    assert registered == set(module.TASKS.values()), "package import must register every cell without a test fallback"
    for (deadline, mode), task in module.TASKS.items():
        assert load_runner_cls(task) is HammerOnPolicyRunner
        for play in (False, True):
            expected = module.credit_critic_env_cfg(play=play, credit_deadline_ms=deadline, critic_mode=mode)
            assert config_value(load_env_cfg(task, play=play)) == config_value(expected)
        assert config_value(load_rl_cfg(task)) == config_value(module.credit_critic_rl_cfg(critic_mode=mode))
        changed = load_env_cfg(task)
        changed.rewards["accepted_spline_strike"].params["credit_deadline_ms"] = 999
        assert load_env_cfg(task).rewards["accepted_spline_strike"].params["credit_deadline_ms"] == deadline
