"""Synthetic CPU checks at the actor/PPO interface; no simulator or robot rollout."""
from copy import deepcopy
import math

import pytest
import torch
from tensordict import TensorDict


def models(setting='gsde', worlds=8):
    from src.tasks.hammer.rl.reward_exploration038 import ExplorationActor038
    from src.tasks.hammer.rl.spline_credit_critic import CreditEventCritic
    torch.manual_seed(172)
    x = torch.randn(worlds, 43)
    x[:, -1] = 1.
    obs = TensorDict({'actor': x, 'critic': torch.cat((x, x.new_zeros(worlds, 4)), -1)}, [worlds])
    groups = {'actor': ['actor'], 'critic': ['critic']}
    actor = ExplorationActor038(obs, groups, 'actor', 13, hidden_dims=(16, 16),
        obs_normalization=True, distribution_cfg={
            'class_name': 'src.tasks.hammer.rl.reward_exploration038:ExplorationGaussian038',
            'mode': 'independent' if setting == 'fixed_nominal' else setting,
            'fixed_nominal': setting == 'fixed_nominal', 'feature_dim': 16})
    critic = CreditEventCritic(obs, groups, 'critic', 1, hidden_dims=(16, 16),
                              obs_normalization=True, distribution_cfg=None)
    return actor, critic, obs


def test_gsde_uses_existing_hidden_features_and_calibrates_sampled_noise():
    actor, _, obs = models()
    original_keys = set(actor.mlp.state_dict())
    parameter = actor.distribution.sde_log_std
    report = actor.calibrate_exploration(obs)
    means = actor(obs)
    actor(obs, stochastic_output=True)
    d = actor.distribution
    assert d.features.shape == (8, 16)
    assert not d.features.requires_grad
    assert d.sde_log_std is parameter  # optimizer references must survive calibration
    assert set(actor.mlp.state_dict()) == original_keys
    assert report['sampled_position_noise_rms'] == pytest.approx([.3] * 6, abs=1e-6)
    assert torch.isfinite(means).all()


def test_sb3_variance_worked_example_and_position_gradient():
    from src.tasks.hammer.rl.reward_exploration038 import ExplorationGaussian038
    d = ExplorationGaussian038(13, mode='gsde', feature_dim=2)
    with torch.no_grad():
        d.sde_log_std.copy_(torch.tensor([[math.log(.1)] * 6, [math.log(.3)] * 6]))
    d.features = torch.tensor([[1., 2.], [3., 4.]])
    d.activity_mask = torch.ones(2, 13)
    d.update(torch.zeros(2, 13))
    # Independent worked variance: .1² + 4*.3² and 9*.1² + 16*.3², plus SB3 epsilon.
    assert torch.allclose(d.std[:, 0].square(), torch.tensor([.370001, 1.530001]), atol=1e-7)
    d.entropy.sum().backward()
    assert d.sde_log_std.grad.abs().sum() > 0


def algorithm(setting='gsde', worlds=8, steps=4, learning_rate=.001):
    from src.tasks.hammer.rl.reward_exploration038 import ExplorationPPO038
    from src.tasks.hammer.rl.cat_storage import CatRolloutStorage
    actor, critic, obs = models(setting, worlds)
    storage = CatRolloutStorage('rl', worlds, steps, obs, [13], device='cpu')
    alg = ExplorationPPO038(actor, critic, storage, num_learning_epochs=1,
                           num_mini_batches=2, schedule='fixed', learning_rate=learning_rate)
    return alg, obs


@pytest.mark.parametrize('setting', ['independent', 'dependent', 'gsde', 'fixed_nominal'])
def test_likelihood_replay_freezes_normalization_until_real_cpu_update(setting):
    alg, obs = algorithm(setting)
    original = deepcopy(alg.actor.state_dict())
    queued = []
    frozen = None
    with torch.inference_mode():
        for step in range(4):
            alg.act(obs)
            if frozen is None:
                frozen = deepcopy(alg.actor.obs_normalizer.state_dict())
                with torch.inference_mode(False):
                    expected = deepcopy(alg.actor.obs_normalizer)
            next_obs = obs.clone()
            next_obs['actor'][:, :40] += .1 * (step + 1)
            next_obs['critic'][:, :40] += .1 * (step + 1)
            queued.append(next_obs.clone())
            alg.process_env_step(next_obs, torch.ones(8), torch.tensor([step == 1] + [False] * 7),
                                 {'cat_delta': torch.zeros(8), 'cat_r_pos': torch.ones(8)})
            assert all(torch.equal(value, frozen[key]) for key, value in alg.actor.obs_normalizer.state_dict().items())
            obs = next_obs
        before_bootstrap = deepcopy(alg.critic.obs_normalizer.state_dict())
        alg.compute_returns(obs)
        assert all(torch.equal(value, before_bootstrap[key]) for key, value in alg.critic.obs_normalizer.state_dict().items())
    # Score the stored RAW observations with the same active normalization.
    for step in range(4):
        sample = alg.storage.observations[step]
        alg.actor(sample, stochastic_output=True)
        logp = alg.actor.get_output_log_prob(alg.storage.actions[step])
        assert torch.allclose(logp, alg.storage.actions_log_prob[step].flatten(), atol=1e-6)
        old = tuple(value[step] for value in alg.storage.distribution_params)
        with torch.no_grad():  # stock PPO also evaluates adaptive KL without gradients
            assert torch.allclose(alg.actor.get_kl_divergence(old, alg.actor.output_distribution_params), torch.zeros(8), atol=1e-6)
    # The real CPU optimizer must work after inference-mode collection.
    losses = alg.update()
    assert losses and all(math.isfinite(v) for v in losses.values())
    assert alg.optimizer.state
    assert any(not torch.equal(value, original[key]) for key, value in alg.actor.state_dict().items() if key.startswith('mlp.'))
    for row in queued:
        expected.update(row['actor'])
    assert all(torch.equal(value, expected.state_dict()[key]) for key, value in alg.actor.obs_normalizer.state_dict().items())
    assert alg.pending_normalization == []
    assert alg.actor.distribution.noise_matrices is None


@pytest.mark.parametrize('worlds', [1, 8])
def test_gsde_noise_lifecycle_preserves_other_worlds_and_scoring(worlds):
    actor, _, obs = models(worlds=worlds)
    rng = torch.random.get_rng_state().clone()
    actor.calibrate_exploration(obs)
    assert torch.equal(rng, torch.random.get_rng_state())
    d = actor.distribution
    draws = []
    for step in range(5):
        d.begin_collection(step, worlds)
        actor(obs, stochastic_output=True)
        draws.append(d.noise_matrices.clone())
        d.end_collection()
    assert torch.equal(draws[0], draws[3])
    assert not torch.equal(draws[0], draws[4])
    before = d.noise_matrices.clone()
    dones = torch.zeros(worlds, dtype=torch.bool)
    dones[-1] = True
    actor.reset(dones)
    assert not torch.equal(before[-1], d.noise_matrices[-1])
    if worlds > 1:
        assert torch.equal(before[:-1], d.noise_matrices[:-1])
    before = d.noise_matrices.clone()
    actor(obs, stochastic_output=True)  # scoring never refreshes collection matrices
    assert torch.equal(before, d.noise_matrices)


def test_nonuniform_gsde_sample_variance_matches_upstream_marginal_minus_epsilon():
    from src.tasks.hammer.rl.reward_exploration038 import ExplorationGaussian038
    torch.manual_seed(73)
    d = ExplorationGaussian038(13, mode='gsde', feature_dim=2)
    with torch.no_grad():
        d.sde_log_std.copy_(torch.tensor([[math.log(.1)] * 6, [math.log(.3)] * 6]))
    d.features = torch.tensor([1., 2.]).expand(20000, 2)
    d.update(torch.zeros(20000, 13))
    d.begin_collection(0, 20000)
    noise = d.sample()[:, :6]
    assert torch.allclose(noise.var(0), torch.full((6,), .37), atol=.012)
    assert torch.allclose(d.std[0, :6].square(), torch.full((6,), .370001), atol=1e-7)


@pytest.mark.parametrize('setting', ['independent', 'dependent', 'gsde', 'fixed_nominal'])
def test_checkpoint_and_deterministic_export_preserve_mean_and_probability(setting):
    actor, critic, obs = models(setting)
    actor.calibrate_exploration(obs)
    expected = actor(obs).detach().clone()
    actor(obs, stochastic_output=True)
    actions = actor.distribution.mean.detach() + .1
    old = actor.get_output_log_prob(actions).detach()
    saved = deepcopy(actor.state_dict())
    restored, _, _ = models(setting)
    restored.load_state_dict(saved, strict=True)
    assert torch.equal(expected, restored(obs))
    restored(obs, stochastic_output=True)
    assert torch.equal(old, restored.get_output_log_prob(actions))
    exported = torch.jit.script(restored.as_jit())
    assert torch.equal(expected, exported(obs['actor']))
    if setting == 'gsde':
        restored.distribution.begin_collection(0, 8)
        restored.distribution.noise_matrices.fill_(999.)
        assert torch.equal(expected, restored(obs))


@pytest.mark.parametrize('setting', ['independent', 'dependent', 'gsde', 'fixed_nominal'])
def test_selector_and_fixed_gain_masks_cover_logprob_entropy_and_kl(setting):
    actor, _, obs = models(setting)
    obs['actor'][:, -1] = 0
    actor.calibrate_exploration(obs)
    actor(obs, stochastic_output=True)
    d = actor.distribution
    a = d.mean.detach().clone()
    b = a.clone()
    b[:, -1] += 1000
    if setting == 'fixed_nominal':
        b[:, 6:12] += 1000
    assert torch.equal(d.log_prob(a), d.log_prob(b))
    old = tuple(x.detach().clone() for x in d.params)
    changed = tuple(x.clone() for x in old)
    changed[0][:, -1] += 1000
    if setting == 'fixed_nominal':
        changed[0][:, 6:12] += 1000
    assert torch.equal(d.kl_divergence(old, changed), torch.zeros(8))
    expected = d._distribution.entropy()[:, :6].sum(-1)
    if setting != 'fixed_nominal':
        expected += d._distribution.entropy()[:, 6:12].sum(-1)
    assert torch.equal(d.entropy, expected)


def test_four_methods_start_with_common_mean_full_event_critic_and_primed_normalizers():
    from types import SimpleNamespace
    from src.tasks.hammer.rl.reward_exploration038 import initialize_shared_models
    rows = []
    for setting in ('independent', 'dependent', 'gsde', 'fixed_nominal'):
        alg, obs = algorithm(setting)
        cfg = {'seed': 172, 'actor': dict(hidden_dims=(16, 16), activation='elu', obs_normalization=True),
               'critic': dict(hidden_dims=(16, 16), activation='elu', obs_normalization=True)}
        runner = SimpleNamespace(cfg=cfg, device='cpu', alg=alg)
        row = initialize_shared_models(runner)
        alg.prime(obs)
        count = alg.actor.obs_normalizer.physical.count.clone()
        calibration = alg.actor.distribution.sde_log_std.clone() if setting == 'gsde' else None
        alg.prime(obs)  # no recalibration or repeated priming
        assert torch.equal(count, alg.actor.obs_normalizer.physical.count)
        if calibration is not None:
            assert torch.equal(calibration, alg.actor.distribution.sde_log_std)
        rows.append((row['actor_shared_non_std'], row['critic'], row['collection_torch_rng'],
                     deepcopy(alg.actor.obs_normalizer.state_dict())))
    for row in rows[1:]:
        assert row[:3] == rows[0][:3]
        assert all(torch.equal(value, rows[0][3][key]) for key, value in row[3].items())


def test_fixed_nominal_checkpoint_save_accepts_its_actual_gain_mask(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from tests.test_vic_rollout_telemetry import _fake_runner
    from src.tasks.hammer.rl import runner as runner_module
    from src.tasks.hammer.rl.exploration038_contract import identity
    shape = (24, 2, 13)
    masks = torch.ones(shape)
    masks[..., 6:12] = 0
    storage = SimpleNamespace(actions=torch.zeros(shape),
        distribution_params=(torch.zeros(shape), torch.ones(shape) * .3, masks),
        num_transitions_per_env=24, num_envs=2, step=0)
    runner = _fake_runner(tmp_path, monkeypatch,
        action_terms=('joint_position', 'joint_stiffness', 'strike_speed'), storage=storage)
    actor, critic, obs = models('fixed_nominal')
    actor(obs, stochastic_output=True)
    runner.alg.actor, runner.alg.critic = actor, critic
    runner._impact_speed_phase_transition = None
    metadata = dict(schema_version='impact_speed_v1', spline_exploration038=identity('fixed_nominal'),
                    speed_bounds_mps=[1., 1.5])
    monkeypatch.setattr(runner_module, 'build_impact_speed_metadata', lambda *a, **k: metadata)
    path = tmp_path / 'model_0.pt'
    runner.save(str(path))
    saved = torch.load(path, weights_only=False)['infos']['impact_speed_rollout_telemetry']
    assert saved['spline_exploration038']['setting'] == 'fixed_nominal'
    assert saved['requested_gain_semantics'] == 'IGNORED_OUTPUTS_FIXED_NOMINAL_GAINS'


def test_new_runner_rejects_algorithm_without_normalization_fix_before_learning(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from src.tasks.hammer.rl.reward_exploration038 import ExplorationRunner038
    from src.tasks.hammer.rl.reward_exploration032 import RewardExplorationPPO
    from src.tasks.hammer.rl.runner import HammerOnPolicyRunner
    alg, _ = algorithm('independent')
    wrong = RewardExplorationPPO.__new__(RewardExplorationPPO)
    wrong.actor, wrong.critic, wrong.optimizer = alg.actor, alg.critic, alg.optimizer
    runner = ExplorationRunner038.__new__(ExplorationRunner038)
    runner.alg, runner.device, runner.current_learning_iteration = wrong, 'cpu', 0
    runner.cfg = dict(seed=2026110201, resume=False,
        actor=dict(hidden_dims=(16, 16), activation='elu', obs_normalization=True),
        critic=dict(hidden_dims=(16, 16), activation='elu', obs_normalization=True))
    runner.logger = SimpleNamespace(log_dir=str(tmp_path/'train'))
    monkeypatch.setattr(HammerOnPolicyRunner, 'learn', lambda *a: None)
    with pytest.raises(ValueError, match='normalization'):
        runner.learn(500)


def test_initial_record_separates_trainable_weights_from_normalizer_buffers(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from src.tasks.hammer.rl.reward_exploration038 import ExplorationRunner038
    from src.tasks.hammer.rl.runner import HammerOnPolicyRunner
    from src.tasks.hammer.rl import impact_speed_contract
    from scripts.z1_exploration_pilot_training import tensor_state_digest
    alg, obs = algorithm('gsde')
    runner = ExplorationRunner038.__new__(ExplorationRunner038)
    runner.alg, runner.device, runner.current_learning_iteration = alg, 'cpu', 0
    runner.cfg = dict(seed=2026110201, resume=False,
        actor=dict(hidden_dims=(16, 16), activation='elu', obs_normalization=True),
        critic=dict(hidden_dims=(16, 16), activation='elu', obs_normalization=True))
    runner.logger = SimpleNamespace(log_dir=str(tmp_path/'train'))
    runner.env = SimpleNamespace(unwrapped=object(), clip_actions=1.)
    monkeypatch.setattr(impact_speed_contract, 'build_impact_speed_metadata', lambda *a: {})
    monkeypatch.setattr(HammerOnPolicyRunner, 'learn', lambda *a: alg.prime(obs))
    runner.learn(500)
    recorded = runner.initial_state_record['initial_trainable_parameter_hashes']
    for name in ('actor', 'critic'):
        model = getattr(alg, name)
        actual = lambda: tensor_state_digest({k: p for k, p in model.named_parameters() if p.requires_grad})
        assert recorded[name] == actual()
        with torch.no_grad():
            model.obs_normalizer.physical.count.add_(123)
        assert recorded[name] == actual()  # normalization changes cannot masquerade as learning
        with torch.no_grad():
            next(model.parameters()).add_(.01)
        assert recorded[name] != actual()
