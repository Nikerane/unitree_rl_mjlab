"""Population telemetry must retain reset data without changing the learner."""
from copy import deepcopy
import importlib
import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from src.tasks.hammer.cat.constraint_manager import CaT
from src.tasks.hammer.rl.cat_ppo import CatPPO


def trace_module():
    name = 'src.tasks.hammer.rl.reward_transform_trace'
    assert importlib.util.find_spec(name) is not None, 'reward-transform telemetry is missing'
    return importlib.import_module(name)


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, obs):
        self.calls += 1
        return torch.tensor([[1.], [2.], [3.]])


class Metrics:
    def __init__(self, env):
        self.env = env
        self.cfg = {'cat_soft': SimpleNamespace(func=env.hook)}

    def compute(self):
        self.env.extras.update(cat_delta=self.env.delta, cat_r_pos=self.env.positive)
        return 'native metrics'


class Algorithm:
    compute_returns = CatPPO.compute_returns

    def __init__(self, storage, mode):
        self.storage, self.cat_reward_transform = storage, mode
        self.gamma, self.lam = .9, .95
        self.normalize_advantage_per_mini_batch = False
        self.transition = SimpleNamespace(values=None)
        self.critic = Critic()


def setup(mode):
    values = torch.tensor([[[2.], [4.], [6.]], [[1.], [2.], [3.]]])
    rewards = [[-1.6, 1., 0.], [-1., 3., -1.]] if mode == 'preserve_negative' else [[.9, 1.5, 0.], [0., 3., 0.]]
    storage = SimpleNamespace(num_transitions_per_env=2, step=0, values=values,
        rewards=torch.tensor(rewards).unsqueeze(-1),
        soft_dones=torch.tensor([[.5, .25, 0.], [.5, 0., 1.]]).unsqueeze(-1),
        dones=torch.tensor([[1, 0, 0], [0, 0, 1]], dtype=torch.uint8).unsqueeze(-1),
        returns=torch.zeros_like(values), advantages=torch.zeros_like(values))
    env = SimpleNamespace(num_envs=3, step_dt=.02, extras={},
        hook=SimpleNamespace(_cat=CaT(), _neg_idx=[1]),
        reward_manager=SimpleNamespace(active_terms=['task', 'cost'], _scale_by_dt=True))
    env.metrics_manager = Metrics(env)
    return SimpleNamespace(env=SimpleNamespace(unwrapped=env), alg=Algorithm(storage, mode))


def collect(runner, *, count=2):
    env, alg = runner.env.unwrapped, runner.alg
    raws = torch.tensor([[-2., 2., 0.], [-1., 3., 4.]])
    positives = torch.tensor([[1., 4., 0.], [0., 3., 5.]])
    probabilities = torch.tensor([[[.5, .25], [.25, 0.], [0., 0.]], [[.5, 0.], [0., 0.], [1., .5]]])
    for step in range(count):
        alg.storage.step = step
        env.reward_buf, env.positive = raws[step].clone(), positives[step].clone()
        env.delta = alg.storage.soft_dones[step, :, 0].clone()
        env.reset_buf = alg.storage.dones[step, :, 0].bool()
        env.reset_time_outs = torch.tensor([step == 0, False, False])
        env.reset_terminated = env.reset_buf & ~env.reset_time_outs
        env.reward_manager._step_reward = torch.stack((env.positive, env.reward_buf-env.positive), dim=1) / env.step_dt
        env.hook._cat.probs['joint_velocity_excess'] = probabilities[step].clone()
        env.hook._cat.running_maxes['joint_velocity_excess'] = torch.tensor([[1., 2.]]) * (step + 1)
        alg.transition.values = alg.storage.values[step].clone()
        assert env.metrics_manager.compute() == 'native metrics'
        # Native reset clears/reuses these tensors and the per-step CaT dictionaries.
        for value in (env.reward_buf, env.positive, env.delta, env.reward_manager._step_reward,
                      env.reset_buf, env.reset_time_outs, env.reset_terminated, alg.transition.values):
            value.zero_()
        env.hook._cat.probs['joint_velocity_excess'].zero_()
        env.hook._cat.reset()
        env.hook._cat.running_maxes['joint_velocity_excess'].zero_()
    alg.storage.step = count


@pytest.mark.parametrize('mode,selected_mean,clipped', [('preserve_negative', -1/12, 0.), ('reference_clipped', .75, 1/3)])
def test_population_counts_bootstrap_join_and_pre_reset_clones_do_not_change_learning(tmp_path, mode, selected_mean, clipped):
    runner = setup(mode)
    original = deepcopy(runner.alg.storage)
    control = deepcopy(runner.alg)
    control.compute_returns(None)
    rng = torch.random.get_rng_state().clone()
    path = tmp_path / 'trace.jsonl'
    with trace_module().attach_reward_transform_trace(runner, path):
        collect(runner)
        runner.alg.compute_returns(None)
    torch.testing.assert_close(torch.random.get_rng_state(), rng, rtol=0, atol=0)
    for name in ('rewards', 'values', 'soft_dones', 'dones'):
        torch.testing.assert_close(getattr(runner.alg.storage, name), getattr(original, name), rtol=0, atol=0)
    for name in ('returns', 'advantages'):
        torch.testing.assert_close(getattr(runner.alg.storage, name), getattr(control.storage, name), rtol=0, atol=0)
    assert runner.alg.critic.calls == 1
    assert 'compute' not in runner.env.unwrapped.metrics_manager.__dict__
    assert 'compute_returns' not in runner.alg.__dict__
    row = json.loads(path.read_text())
    assert row['samples'] == 6 and row['num_envs'] == 3 and row['rollout_steps'] == 2
    assert row['cat_reward_transform'] == mode
    assert row['reward']['raw']['mean'] == pytest.approx(1.)
    assert row['reward']['positive']['sum'] == pytest.approx(13.)
    assert row['reward']['negative_raw_minus_positive']['sum'] == pytest.approx(-7.)
    assert row['reward']['negative_producer_sum']['sum'] == pytest.approx(-7.)
    assert row['reward_terms']['task']['sum'] == pytest.approx(13.)
    assert row['reward_terms']['cost']['sum'] == pytest.approx(-7.)
    assert row['raw_net_negative_fraction'] == pytest.approx(1/3)
    assert row['reference_unclipped_negative_fraction'] == pytest.approx(1/3)
    assert row['actually_clipped_fraction'] == pytest.approx(clipped)
    assert row['reward']['selected_before_bootstrap']['mean'] == pytest.approx(selected_mean, abs=1e-7)
    assert row['reward']['timeout_bootstrap']['sum'] == pytest.approx(.9)
    assert row['timeout_fraction'] == pytest.approx(1/6)
    assert row['hard_done_fraction'] == pytest.approx(1/3)
    assert row['hard_termination_fraction'] == pytest.approx(1/6)
    assert row['join_verified'] is True
    assert row['delta']['sum'] == pytest.approx(2.25)
    constraint = row['constraints']['joint_velocity_excess']
    assert constraint['per_joint']['mean'] == pytest.approx([.375, .125])
    assert constraint['per_joint']['max'] == [1., .5]
    assert constraint['aggregate']['sum'] == pytest.approx(2.25)
    assert row['cmax']['joint_velocity_excess']['first'] == [1., 2.]
    assert row['cmax']['joint_velocity_excess']['last'] == [2., 4.]
    assert path.stat().st_size < 5000


@pytest.mark.parametrize('corruption', ['rewards', 'values', 'soft_dones', 'dones', 'nonfinite', 'partial', 'cap'])
def test_invalid_join_never_writes_a_row_and_restores_hooks(tmp_path, corruption):
    runner = setup('preserve_negative')
    path = tmp_path / 'trace.jsonl'
    with pytest.raises(ValueError):
        with trace_module().attach_reward_transform_trace(runner, path, max_bytes=1 if corruption == 'cap' else 10000):
            collect(runner, count=1 if corruption == 'partial' else 2)
            if corruption in ('rewards', 'values', 'soft_dones', 'dones'):
                getattr(runner.alg.storage, corruption)[0, 0] += 1
            if corruption == 'nonfinite':
                runner.alg.storage.rewards[0, 0] = float('nan')
            runner.alg.compute_returns(None)
    assert path.read_bytes() == b''
    assert 'compute' not in runner.env.unwrapped.metrics_manager.__dict__
    assert 'compute_returns' not in runner.alg.__dict__


def test_existing_evidence_is_not_overwritten(tmp_path):
    path = tmp_path / 'trace.jsonl'
    path.write_text('existing evidence')
    with pytest.raises(FileExistsError):
        with trace_module().attach_reward_transform_trace(setup('preserve_negative'), path):
            pass
    assert path.read_text() == 'existing evidence'


def test_multiple_updates_are_bounded_and_partial_context_exit_fails(tmp_path):
    runner = setup('preserve_negative')
    path = tmp_path / 'trace.jsonl'
    with pytest.raises(ValueError):
        with trace_module().attach_reward_transform_trace(runner, path, max_updates=2):
            for _ in range(3):
                collect(runner)
                runner.alg.compute_returns(None)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row['update'] for row in rows] == [0, 1]
    assert [row['samples'] for row in rows] == [6, 6]
    assert 'compute' not in runner.env.unwrapped.metrics_manager.__dict__
    assert 'compute_returns' not in runner.alg.__dict__
    path = tmp_path / 'partial.jsonl'
    with pytest.raises(ValueError):
        with trace_module().attach_reward_transform_trace(runner, path):
            collect(runner, count=1)
    assert path.read_bytes() == b''


def test_native_failure_restores_preexisting_instance_overrides(tmp_path):
    runner = setup('preserve_negative')
    def native_failure(obs):
        raise RuntimeError('native failure')
    runner.alg.compute_returns = native_failure
    original_metrics = runner.env.unwrapped.metrics_manager.compute
    runner.env.unwrapped.metrics_manager.compute = original_metrics
    with pytest.raises(RuntimeError, match='native failure'):
        with trace_module().attach_reward_transform_trace(runner, tmp_path / 'trace.jsonl'):
            collect(runner)
            runner.alg.compute_returns(None)
    assert runner.alg.compute_returns is native_failure
    assert runner.env.unwrapped.metrics_manager.compute is original_metrics
