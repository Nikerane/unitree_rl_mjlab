"""Contract tests for the isolated spline-path tracking-weight tasks."""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from enum import Enum
from pathlib import Path
from types import SimpleNamespace

import torch

import src.tasks  # noqa: F401
from mjlab.tasks.registry import load_env_cfg

from src.tasks.hammer.config.z1.spline_path_weight_cfg import (
    BASE_TASK,
    TASKS,
    WEIGHTS,
)
from src.tasks.hammer.mdp.spline_curriculum import SplinePathDeviationCost


def _config_signature(value):
    if is_dataclass(value):
        return (type(value).__qualname__, tuple((field.name, _config_signature(getattr(value, field.name)))
                                               for field in fields(value)))
    if isinstance(value, dict):
        return tuple(sorted((key, _config_signature(item)) for key, item in value.items()))
    if isinstance(value, (tuple, list)):
        return tuple(_config_signature(item) for item in value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if torch.is_tensor(value):
        return (str(value.dtype), tuple(value.shape), value.detach().cpu().tolist())
    if callable(value):
        return (value.__module__, value.__qualname__)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def test_weight_arms_are_exactly_one_five_and_twenty_times_baseline():
    assert WEIGHTS == {"1x": -0.2, "5x": -1.0, "20x": -4.0}
    assert set(TASKS) == set(WEIGHTS)
    base = load_env_cfg(BASE_TASK)
    assert base.rewards["spline_path_cost"].weight == -0.2
    for arm, task in TASKS.items():
        cfg = load_env_cfg(task)
        assert cfg.rewards["spline_path_cost"].weight == WEIGHTS[arm]


def test_weight_arms_preserve_the_o_contract_and_change_only_path_weight():
    baseline = load_env_cfg(BASE_TASK)
    for task in TASKS.values():
        candidate = load_env_cfg(task)
        path_term = candidate.rewards["spline_path_cost"]
        base_path_term = baseline.rewards["spline_path_cost"]
        assert path_term.func is base_path_term.func
        assert path_term.params == base_path_term.params
        path_term.weight = base_path_term.weight
        assert _config_signature(candidate) == _config_signature(baseline)


def test_weight_levels_scale_identical_fixed_path_errors_and_keep_the_cap():
    errors = torch.tensor([0.005, 0.010, 0.020])

    class Reference:
        @staticmethod
        def approach_height_coordinate(_head):
            return torch.zeros_like(errors)

        @staticmethod
        def diagnose_current_height(_head):
            return None, None, errors

    env = SimpleNamespace(
        scene={"robot": SimpleNamespace(data=SimpleNamespace(site_pos_w=torch.zeros(3, 1, 3)))},
        _strike_reference=Reference(),
        _hammer_first_strike=SimpleNamespace(started=torch.zeros(3, dtype=torch.bool)),
        step_dt=0.02,
    )
    robot_cfg = SimpleNamespace(name="robot", site_ids=[0])
    raw_cost = SplinePathDeviationCost.__call__(None, env, robot_cfg)
    assert torch.equal(raw_cost, torch.tensor([0.25, 1.0, 4.0]))

    earned = {arm: raw_cost * weight * env.step_dt for arm, weight in WEIGHTS.items()}
    torch.testing.assert_close(earned["5x"], earned["1x"] * 5, rtol=0, atol=1e-8)
    torch.testing.assert_close(earned["20x"], earned["1x"] * 20, rtol=1e-6, atol=1e-8)
    torch.testing.assert_close(earned["1x"], torch.tensor([-0.001, -0.004, -0.016]), rtol=0, atol=1e-8)
