"""CPU reward-transform ablation checks against real PPO storage and checkpoints."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict
from rsl_rl.models import MLPModel

from src.tasks.hammer.rl.cat_ppo import CatPPO
from src.tasks.hammer.rl.cat_storage import CatRolloutStorage


_UNSET = object()


def _algorithm(transform=_UNSET, *, steps=2):
    obs = TensorDict({'policy': torch.zeros(4, 3)}, [4])
    groups = {'actor': ['policy'], 'critic': ['policy']}
    actor = MLPModel(obs, groups, 'actor', 2, hidden_dims=(4,), distribution_cfg={
        'class_name': 'GaussianDistribution', 'init_std': 1., 'std_type': 'scalar'})
    critic = MLPModel(obs, groups, 'critic', 1, hidden_dims=(4,), distribution_cfg=None)
    storage = CatRolloutStorage('rl', 4, steps, obs, [2], 'cpu')
    kwargs = {} if transform is _UNSET else {'cat_reward_transform': transform}
    alg = CatPPO(actor, critic, storage, num_mini_batches=1,
                 normalize_advantage_per_mini_batch=True, **kwargs)
    return alg, obs


@pytest.mark.parametrize('transform,want', [
    (_UNSET, [0., -8., -9., -2.]),
    ('preserve_negative', [0., -8., -9., -2.]),
    ('reference_clipped', [1., 0., 0., 0.]),
])
def test_selected_transform_reaches_real_storage_without_mutating_inputs(transform, want):
    alg, obs = _algorithm(transform)
    rewards = torch.tensor([2., -8., -8., 3.])
    delta = torch.tensor([.5, 0., .5, 1.])
    r_pos = torch.tensor([4., 2., 2., 5.])
    done = torch.tensor([False, False, True, True])
    before = [value.clone() for value in (rewards, delta, r_pos, done)]
    alg.act(obs)
    alg.process_env_step(obs, rewards, done, {'cat_delta': delta, 'cat_r_pos': r_pos})
    torch.testing.assert_close(alg.storage.rewards[0, :, 0], torch.tensor(want))
    torch.testing.assert_close(alg.storage.soft_dones[0, :, 0], delta)
    torch.testing.assert_close(alg.storage.dones[0, :, 0], done.to(torch.uint8))
    for value, original in zip((rewards, delta, r_pos, done), before, strict=True):
        torch.testing.assert_close(value, original, rtol=0, atol=0)
    rewards.fill_(999.)
    delta.fill_(.99)
    torch.testing.assert_close(alg.storage.rewards[0, :, 0], torch.tensor(want))
    torch.testing.assert_close(alg.storage.soft_dones[0, :, 0], before[1])
    assert alg.cat_reward_transform == ('preserve_negative' if transform is _UNSET else transform)


@pytest.mark.parametrize('shape', [(4,), (4, 1)])
def test_reference_helper_clips_zero_delta_negatives_and_preserves_input_shape(shape):
    rewards = torch.tensor([2., -8., -8., 3.]).reshape(shape)
    delta = torch.tensor([.5, 0., .5, 1.])
    original = rewards.clone()
    out = CatPPO._cat_reference_reward(rewards, delta)
    torch.testing.assert_close(out, torch.tensor([1., 0., 0., 0.]).reshape(shape))
    assert out.data_ptr() != rewards.data_ptr()
    torch.testing.assert_close(rewards, original, rtol=0, atol=0)


@pytest.mark.parametrize('invalid', ['', 'clip', 'PRESERVE_NEGATIVE', None, False, 1, []])
def test_unknown_transform_is_rejected_at_construction(invalid):
    with pytest.raises(ValueError, match='cat_reward_transform'):
        _algorithm(invalid)


@pytest.mark.parametrize('transform,want', [
    ('preserve_negative', [4.95, 11.8, -13.95, -2.]),
    ('reference_clipped', [5.95, 19.8, -4.95, 0.]),
])
def test_timeout_bootstrap_occurs_after_transform_once_including_negative_values(transform, want):
    alg, obs = _algorithm(transform, steps=1)
    rewards = torch.tensor([2., -8., -8., 3.])
    delta = torch.tensor([.5, 0., .5, 1.])
    extras = {'cat_delta': delta, 'cat_r_pos': torch.tensor([4., 2., 2., 5.]),
              'time_outs': torch.ones(4)}
    before = {name: value.clone() for name, value in extras.items()}
    alg.act(obs)
    alg.transition.values = torch.tensor([[10.], [20.], [-10.], [100.]])
    alg.process_env_step(obs, rewards, torch.ones(4, dtype=torch.bool), extras)
    alg.compute_returns(obs)
    torch.testing.assert_close(alg.storage.rewards[0, :, 0], torch.tensor(want))
    torch.testing.assert_close(alg.storage.returns[0, :, 0], torch.tensor(want))
    assert set(extras) == set(before)
    for name in extras:
        torch.testing.assert_close(extras[name], before[name], rtol=0, atol=0)
    torch.testing.assert_close(rewards, torch.tensor([2., -8., -8., 3.]))


@pytest.mark.parametrize('transform,want', [
    ('preserve_negative', [0., -8., -9., -2.]),
    ('reference_clipped', [1., 0., 0., 0.]),
])
def test_true_terminal_uses_transformed_reward_without_future_bootstrap(transform, want):
    alg, obs = _algorithm(transform, steps=1)
    alg.act(obs)
    alg.process_env_step(obs, torch.tensor([2., -8., -8., 3.]), torch.ones(4, dtype=torch.bool),
                         {'cat_delta': torch.tensor([.5, 0., .5, 1.]),
                          'cat_r_pos': torch.tensor([4., 2., 2., 5.])})
    alg.compute_returns(obs)
    torch.testing.assert_close(alg.storage.returns[0, :, 0], torch.tensor(want))


def _runner(alg, tmp_path, monkeypatch):
    import src.tasks.hammer.rl.runner as module
    runner = object.__new__(module.HammerOnPolicyRunner)
    runner.alg = alg
    runner.env = SimpleNamespace(unwrapped=SimpleNamespace(
        action_manager=SimpleNamespace(active_terms=('test_action',)), common_step_counter=0),
        clip_actions=1.)
    runner.current_learning_iteration = 0
    runner.cfg = {'upload_model': False, 'logger': 'tensorboard'}
    runner.logger = SimpleNamespace(logger_type='tensorboard')
    runner._get_export_paths = lambda path: (tmp_path, 'unused.onnx', tmp_path / 'unused.onnx')
    runner.export_policy_to_onnx = lambda *args: None
    # Exclude unrelated live-robot metadata and ONNX export, retaining actual PT I/O.
    monkeypatch.setattr(module, '_get_hammer_metadata', lambda *args, **kwargs: {})
    monkeypatch.setattr(module, 'attach_metadata_to_onnx', lambda *args: None)
    return runner


@pytest.mark.parametrize('transform', ['preserve_negative', 'reference_clipped'])
def test_save_persists_actual_transform_without_mutating_caller_infos(tmp_path, monkeypatch, transform):
    alg, _ = _algorithm(transform)
    runner = _runner(alg, tmp_path, monkeypatch)
    caller = {'unrelated': 7, 'cat_reward_transform': 'stale'}
    path = tmp_path / 'checkpoint.pt'
    runner.save(str(path), caller)
    saved = torch.load(path, weights_only=False)
    assert saved['infos']['cat_reward_transform'] == transform
    assert saved['infos']['unrelated'] == 7
    assert caller == {'unrelated': 7, 'cat_reward_transform': 'stale'}


@pytest.mark.parametrize('saved_marker,target_transform', [
    (_UNSET, 'preserve_negative'),
    ('preserve_negative', 'preserve_negative'),
    ('reference_clipped', 'reference_clipped'),
])
def test_matching_or_legacy_checkpoint_loads_real_weights(tmp_path, monkeypatch, saved_marker, target_transform):
    alg, _ = _algorithm(target_transform)
    runner = _runner(alg, tmp_path, monkeypatch)
    checkpoint = deepcopy(alg.save())
    for value in checkpoint['actor_state_dict'].values():
        value.fill_(.25)
    infos = {'env_state': {'common_step_counter': 24}}
    if saved_marker is not _UNSET:
        infos['cat_reward_transform'] = saved_marker
    checkpoint.update(iter=3, infos=infos)
    path = tmp_path / 'checkpoint.pt'
    torch.save(checkpoint, path)
    runner.load(str(path))
    for value in alg.actor.state_dict().values():
        torch.testing.assert_close(value, torch.full_like(value, .25))
    assert runner.current_learning_iteration == 3
    assert runner.env.unwrapped.common_step_counter == 24


@pytest.mark.parametrize('saved_marker,target_transform', [
    (_UNSET, 'reference_clipped'),
    ('preserve_negative', 'reference_clipped'),
    ('reference_clipped', 'preserve_negative'),
    ('unknown', 'preserve_negative'),
    (None, 'preserve_negative'),
])
@pytest.mark.parametrize('load_cfg', [None, {'actor': True}])
def test_checkpoint_mismatch_rejects_before_weights_or_clock_mutation(
        tmp_path, monkeypatch, saved_marker, target_transform, load_cfg):
    alg, _ = _algorithm(target_transform)
    runner = _runner(alg, tmp_path, monkeypatch)
    before = deepcopy(alg.actor.state_dict())
    checkpoint = deepcopy(alg.save())
    for value in checkpoint['actor_state_dict'].values():
        value.fill_(.25)
    infos = {'env_state': {'common_step_counter': 24}}
    if saved_marker is not _UNSET:
        infos['cat_reward_transform'] = saved_marker
    checkpoint.update(iter=3, infos=infos)
    path = tmp_path / 'checkpoint.pt'
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match='cat_reward_transform'):
        runner.load(str(path), load_cfg=load_cfg)
    for name, value in alg.actor.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    assert runner.current_learning_iteration == 0
    assert runner.env.unwrapped.common_step_counter == 0


@pytest.mark.parametrize('saved_marker', [_UNSET, 'preserve_negative'])
def test_qualification_transfer_also_rejects_transform_mismatch(tmp_path, monkeypatch, saved_marker):
    import src.tasks.hammer.rl.runner as module
    alg, _ = _algorithm('reference_clipped')
    runner = _runner(alg, tmp_path, monkeypatch)
    runner.device = 'cpu'
    runner.env.unwrapped.action_manager.active_terms = ('strike_speed',)
    monkeypatch.setattr(module, 'build_impact_speed_metadata', lambda *args: {'speed_mode': 'policy'})
    monkeypatch.setattr(module, 'validate_impact_speed_models', lambda *args: None)
    monkeypatch.setattr(module, 'validate_impact_speed_metadata', lambda *args, **kwargs: None)
    monkeypatch.setattr(module, '_require_zero_pending_input', lambda *args: None)
    monkeypatch.setattr(module, 'initialize_selector_for_autonomy', lambda *args: None)
    checkpoint = deepcopy(alg.save())
    infos = {'impact_speed_contract': {'speed_mode': 'external'}}
    if saved_marker is not _UNSET:
        infos['cat_reward_transform'] = saved_marker
    checkpoint.update(iter=0, infos=infos)
    path = tmp_path / 'qualification.pt'
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match='cat_reward_transform'):
        runner.load_qualification_checkpoint(str(path))
