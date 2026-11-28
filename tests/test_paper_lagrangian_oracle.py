"""Independent CPU oracles for the paper-aligned PPO-Lagrangian update.

These checks use hand-calculated clipping branches and a scalar Adam oracle;
they neither construct a simulator nor start a training/evaluation job.
"""
import math

import pytest
import torch

from src.tasks.hammer.rl.paper_lagrangian_update import (
    paper_surrogate,
    standardize_cost_advantages,
)
from src.tasks.hammer.rl.cmdp import DualMultipliers, cost_gae


def test_separate_clipping_matches_known_loss_and_log_ratio_gradients():
    # Both clipped and unclipped branches occur for each kind of advantage.
    # In particular, negative costs clip in the opposite direction to rewards.
    ratios = torch.tensor([.7, .9, 1.1, 1.3, 1.05, .95], dtype=torch.float64)
    log_ratios = ratios.log().requires_grad_()
    reward = torch.tensor([-2., -3., 1., 2., .5, -1.], dtype=torch.float64)
    costs = torch.tensor([
        [1., -1.], [-2., .5], [-.5, 2.],
        [1.5, -2.], [2., -.5], [-1., 1.],
    ], dtype=torch.float64)
    multipliers = torch.tensor([.4, .7], dtype=torch.float64)

    loss = paper_surrogate(log_ratios.exp(), reward, costs, multipliers, .2)

    # Clipped reward sum=-1.225; max-clipped cost sums=[1.55,-.025].
    expected = (1.225 + .4 * 1.55 - .7 * .025) / 6
    assert loss.item() == pytest.approx(expected, abs=1e-12)
    loss.backward()
    # Analytic d(loss)/d(log rho): rho * branch derivative / batch size.
    expected_gradient = torch.tensor([
        -.7 * .7 / 6,
        2.55 * .9 / 6,
        .2 * 1.1 / 6,
        .6 * 1.3 / 6,
        -.05 * 1.05 / 6,
        1.3 * .95 / 6,
    ], dtype=torch.float64)
    assert torch.allclose(log_ratios.grad, expected_gradient, atol=1e-12, rtol=0)


def test_separate_cost_clipping_is_not_combined_advantage_clipping():
    ratios = torch.tensor([.7, 1.3], dtype=torch.float64)
    rewards = torch.ones(2, dtype=torch.float64)
    costs = torch.tensor([[2., -1.], [-2., 1.]], dtype=torch.float64)
    multipliers = torch.tensor([1., .5], dtype=torch.float64)
    paper_loss = paper_surrogate(ratios, rewards, costs, multipliers, .2)
    assert paper_loss.item() == pytest.approx(-1.2, abs=1e-12)

    # A competing combined-advantage loss produces different numbers, even
    # before its additional denominator. This fixture guards the actual seam.
    combined = rewards - (costs * multipliers).sum(-1)
    combined_loss = -torch.minimum(ratios * combined, ratios.clamp(.8, 1.2) * combined).mean()
    assert combined_loss.item() == pytest.approx(-1.3, abs=1e-12)
    omnisafe_loss = combined_loss / (1 + multipliers.sum())
    assert omnisafe_loss.item() == pytest.approx(-.52, abs=1e-12)
    assert not torch.isclose(paper_loss, combined_loss)
    assert not torch.isclose(paper_loss, omnisafe_loss)


def test_cost_standardization_is_per_channel_over_time_and_worlds():
    costs = torch.tensor([
        [[1., 100.], [3., 300.]],
        [[5., 500.], [7., 700.]],
    ], dtype=torch.float64)
    actual = standardize_cost_advantages(costs)
    expected_one_channel = torch.tensor([-3., -1., 1., 3.], dtype=torch.float64)
    expected_one_channel /= math.sqrt(20 / 3)
    expected = expected_one_channel.reshape(2, 2, 1).expand(-1, -1, 2)
    assert actual.shape == costs.shape
    assert torch.allclose(actual, expected, atol=1e-8, rtol=1e-8)
    assert torch.allclose(actual.mean((0, 1)), torch.zeros(2, dtype=torch.float64), atol=1e-12)


def test_constant_cost_channel_is_finite_zero_without_rescaling_other_channel():
    costs = torch.tensor([
        [[4., 1.], [4., 3.]],
        [[4., 5.], [4., 7.]],
    ], dtype=torch.float64)
    actual = standardize_cost_advantages(costs)
    assert torch.isfinite(actual).all()
    assert torch.equal(actual[..., 0], torch.zeros(2, 2, dtype=torch.float64))
    expected = torch.tensor([[-3., -1.], [1., 3.]], dtype=torch.float64) / math.sqrt(20 / 3)
    assert torch.allclose(actual[..., 1], expected, atol=1e-8, rtol=1e-8)
    assert torch.equal(standardize_cost_advantages(torch.zeros_like(costs)), torch.zeros_like(costs))


def test_cost_gae_known_values_keep_terminal_cost_and_cut_only_native_done():
    costs = torch.tensor([[[1., 0.]], [[0., 2.]], [[3., 1.]]], dtype=torch.float64)
    values = torch.tensor([[[.5, .25]], [[.8, .4]], [[.6, .1]]], dtype=torch.float64)
    # The middle sample is terminal (including a native time limit); the last
    # sample belongs to its reset episode and ends at an algorithmic rollout cut.
    dones = torch.tensor([[[False]], [[True]], [[False]]])
    last_value = torch.tensor([[.7, .2]], dtype=torch.float64)
    targets, advantages = cost_gae(costs, dones, values, last_value, .9, .8)
    expected_advantages = torch.tensor([[[.644, 1.262]], [[-.8, 1.6]], [[3.03, 1.08]]], dtype=torch.float64)
    expected_targets = torch.tensor([[[1.144, 1.512]], [[0., 2.]], [[3.63, 1.18]]], dtype=torch.float64)
    assert torch.allclose(advantages, expected_advantages, atol=1e-12, rtol=0)
    assert torch.allclose(targets, expected_targets, atol=1e-12, rtol=0)
    # Changing the final reset-episode bootstrap cannot reach through the done.
    changed_targets, changed_advantages = cost_gae(costs, dones, values, last_value + 10, .9, .8)
    assert torch.equal(changed_targets[:2], targets[:2])
    assert torch.equal(changed_advantages[:2], advantages[:2])


def test_cost_gae_lambda_one_recovers_discounted_returns_per_channel():
    costs = torch.tensor([[[1., 2.]], [[3., 4.]], [[5., 6.]]], dtype=torch.float64)
    values = torch.tensor([[[.2, .3]], [[.4, .5]], [[.6, .7]]], dtype=torch.float64)
    dones = torch.tensor([[[False]], [[False]], [[True]]])
    targets, advantages = cost_gae(costs, dones, values, torch.full((1, 2), 100., dtype=torch.float64), .5, 1.)
    expected = torch.tensor([[[3.75, 5.5]], [[5.5, 7.]], [[5., 6.]]], dtype=torch.float64)
    assert torch.allclose(targets, expected, atol=1e-12, rtol=0)
    assert torch.allclose(advantages, expected - values, atol=1e-12, rtol=0)


def _scalar_adam_reference(raw, moment, square_moment, gradients, step):
    # Independent scalar arithmetic, with the Adam defaults fixed by the
    # publication-aligned implementation contract. No torch optimizer is used.
    result, next_moment, next_square = [], [], []
    for parameter, m, v, gradient in zip(raw, moment, square_moment, gradients):
        m = .9 * m + .1 * gradient
        v = .999 * v + .001 * gradient * gradient
        m_hat = m / (1 - .9 ** step)
        v_hat = v / (1 - .999 ** step)
        result.append(parameter - .001 * m_hat / (math.sqrt(v_hat) + 1e-8))
        next_moment.append(m)
        next_square.append(v)
    return result, next_moment, next_square


def test_dual_raw_adam_matches_independent_multistep_oracle_and_skips_empty():
    dual = DualMultipliers(device="cpu")
    assert isinstance(dual.raw, torch.nn.Parameter)
    assert dual.raw.shape == (2,)
    assert torch.allclose(dual.raw.detach(), torch.full((2,), -1.3))
    initial = math.log1p(math.exp(-1.3))
    assert torch.allclose(dual.multipliers, torch.full((2,), initial), atol=1e-7, rtol=0)
    assert isinstance(dual.optimizer, torch.optim.Adam)
    assert dual.optimizer.param_groups[0]["lr"] == .001

    # Positive cost only in channel0, then only channel1, then zero costs.
    # Raw-parameter dual loss gives gradient=-mean(cost), with no Softplus
    # derivative. Adam momentum legitimately moves a channel after its cost=0.
    samples = [torch.tensor([[1., 0.], [3., 0.]]),
               torch.tensor([[0., 2.]]),
               torch.zeros(2, 2)]
    gradients = [[-2., 0.], [0., -2.], [0., 0.]]
    raw, moment, square = [-1.3, -1.3], [0., 0.], [0., 0.]
    previous = dual.raw.detach().clone()
    for step, (sample, gradient) in enumerate(zip(samples, gradients), 1):
        raw, moment, square = _scalar_adam_reference(raw, moment, square, gradient, step)
        dual.update(sample)
        assert torch.allclose(dual.raw.detach().double(), torch.tensor(raw, dtype=torch.float64), atol=2e-7, rtol=0)
        expected = torch.tensor([math.log1p(math.exp(x)) for x in raw], dtype=dual.raw.dtype)
        assert torch.allclose(dual.multipliers, expected, atol=1e-7, rtol=0)
        if step == 1:
            assert dual.raw[0] > previous[0]
            assert dual.raw[1] == previous[1]
        else:
            assert bool((dual.raw > previous).all())
        previous = dual.raw.detach().clone()

    before_raw = dual.raw.detach().clone()
    before_state = {name: value.clone() if torch.is_tensor(value) else value
                    for name, value in dual.optimizer.state[dual.raw].items()}
    dual.update(torch.empty(0, 2))
    assert torch.equal(dual.raw, before_raw)
    after_state = dual.optimizer.state[dual.raw]
    assert before_state.keys() == after_state.keys()
    for name, value in before_state.items():
        if torch.is_tensor(value):
            assert torch.equal(value, after_state[name])
        else:
            assert value == after_state[name]
