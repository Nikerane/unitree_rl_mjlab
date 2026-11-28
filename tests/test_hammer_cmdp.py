"""CPU-only verification: no policy training/evaluation campaign or simulated rollout job."""
from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from src.tasks.hammer.rl.cmdp import (
    COST_KEY, SEVERITY_KEY, EpisodeCosts, HammerCMDPPPO, binary_costs, cost_gae,
)

CAPS = torch.tensor([.369, .246, .738, .369, .246, .0164])


def test_binary_channels_strict_limits_and_nonfinite():
    peak = torch.zeros(4, 6)
    impulse = torch.zeros_like(peak)
    peak[0, 1] = peak[2, 2] = 3.2
    impulse[1, 5] = impulse[2, 5] = .02
    peak[3] = 3.1415
    impulse[3] = CAPS
    cost, severity = binary_costs(peak, impulse, CAPS)
    assert cost.tolist() == [[1., 0.], [0., 1.], [1., 1.], [0., 0.]]
    assert severity[2].tolist() == pytest.approx([3.2 - 3.1415, .02 - .0164])
    peak[0, 0] = float('nan')
    with pytest.raises(ValueError, match='nonfinite'):
        binary_costs(peak, impulse, CAPS)


def test_terminal_timeout_and_cut_returns():
    costs = torch.tensor([[[0., 0.]], [[1., 1.]], [[0., 1.]]])
    done = torch.tensor([[[0]], [[1]], [[0]]])
    result, _ = cost_gae(costs, done, torch.zeros_like(costs), torch.tensor([[2., 3.]]), .9, 1.)
    assert torch.allclose(result[:, 0], torch.tensor([[.9, .9], [1., 1.], [1.8, 3.7]]))


def test_episodes_cross_rollouts_no_fresh_starts_and_no_stale_completions():
    episodes = EpisodeCosts(1, 'cpu')
    episodes.step(torch.tensor([[1., 0.]]), torch.tensor([False]), .9)
    completed, estimated = episodes.finish_rollout(torch.zeros(1, 2))
    assert completed.shape == (0, 2)
    assert estimated.tolist() == [1., 0.]
    episodes.step(torch.tensor([[0., 1.]]), torch.tensor([True]), .9)
    completed, estimated = episodes.finish_rollout(torch.zeros(1, 2))
    assert completed.tolist() == [[1., pytest.approx(.9)]]
    assert episodes.finish_rollout(torch.ones(1, 2))[0].shape == (0, 2)
    assert episodes.prefix.count_nonzero() == 0


def tiny_algorithm(method='ppo-lagrangian'):
    from rsl_rl.models import MLPModel
    from rsl_rl.storage import RolloutStorage
    obs = TensorDict({'actor': torch.randn(2, 3), 'critic': torch.randn(2, 3)}, [2])
    groups = {'actor': ['actor'], 'critic': ['critic']}
    actor = MLPModel(obs, groups, 'actor', 1, hidden_dims=[8], distribution_cfg={
        'class_name': 'rsl_rl.modules:GaussianDistribution', 'init_std': .1})
    critic = MLPModel(obs, groups, 'critic', 1, hidden_dims=[8])
    storage = RolloutStorage('rl', 2, 2, obs, [1], 'cpu')
    # CatPPO factory normally supplies this storage; use it here too.
    from src.tasks.hammer.rl.cat_storage import CatRolloutStorage
    storage = CatRolloutStorage('rl', 2, 2, obs, [1], 'cpu')
    before_rng = torch.get_rng_state().clone()
    alg = HammerCMDPPPO(actor, critic, storage, cmdp_method=method,
                        num_learning_epochs=1, num_mini_batches=1,
                        schedule='fixed', desired_kl=None, device='cpu')
    assert torch.equal(before_rng, torch.get_rng_state())
    return alg, obs


def synthetic_update(alg, obs, costs, terminal=True, delta=0.):
    with torch.inference_mode():
        for t in range(2):
            alg.act(obs)
            extras = {COST_KEY: costs[t], SEVERITY_KEY: costs[t] * .1,
                      'cat_delta': torch.full((2,), delta), 'cat_r_pos': torch.ones(2),
                      'time_outs': torch.tensor([False, t == 1])}
            alg.process_env_step(obs, torch.tensor([1., -.1]),
                                 torch.full((2,), terminal and t == 1), extras)
        alg.compute_returns(obs)
    return alg.update()


@pytest.mark.parametrize('channel', [0, 1])
def test_positive_initial_values_independent_duals_optimizer_and_no_stale_update(channel):
    alg, obs = tiny_algorithm()
    assert torch.isfinite(alg.values_cost(obs)).all()
    assert (alg.values_cost(obs) > 0).all()
    initial = alg.multipliers.clone()
    original = [deepcopy(c.state_dict()) for c in alg.cost_critics]
    costs = torch.zeros(2, 2, 2)
    costs[-1, 0, channel] = 1
    metrics = synthetic_update(alg, obs, costs)
    assert alg.multipliers[channel] > initial[channel]
    assert alg.multipliers[1-channel] == initial[1-channel]
    assert metrics[f'cmdp_{("velocity", "impulse")[channel]}_raw_count'] == 1
    assert any(not torch.equal(v, original[channel][k]) for k, v in alg.cost_critics[channel].state_dict().items())
    before = alg.multipliers.clone()
    synthetic_update(alg, obs, torch.zeros_like(costs), terminal=False)
    assert torch.equal(before, alg.multipliers)


def test_zero_cost_rollout_does_not_raise_multiplier():
    alg, obs = tiny_algorithm()
    initial = alg.multipliers.clone()
    synthetic_update(alg, obs, torch.zeros(2, 2, 2), terminal=False)
    assert torch.equal(alg.multipliers, initial)
    assert torch.isfinite(alg.cost_targets).all()


def test_strict_reload_and_prevalidation():
    alg, obs = tiny_algorithm()
    synthetic_update(alg, obs, torch.ones(2, 2, 2))
    state = deepcopy(alg.save())
    other, _ = tiny_algorithm()
    other.load(state, None, True)
    assert torch.equal(other.multipliers, alg.multipliers)
    assert torch.equal(other.values_cost(obs), alg.values_cost(obs))
    assert other.learning_rate == alg.learning_rate
    before = deepcopy(other.actor.state_dict())
    state['hammer_cmdp']['critics']['0.mlp.0.weight'] = torch.zeros(1)
    with pytest.raises(ValueError):
        other.load(state, None, True)
    assert all(torch.equal(v, before[k]) for k, v in other.actor.state_dict().items())
    state = deepcopy(alg.save())
    state['hammer_cmdp']['contract']['method'] = 'n-p3o'
    with pytest.raises(ValueError, match='contract differs'):
        other.load(state, {'actor': True}, True)


def test_randomized_episode_ages_excluded_until_native_reset():
    episodes = EpisodeCosts(2, 'cpu')
    episodes.mark_partial(torch.tensor([True, False]))
    episodes.step(torch.tensor([[1., 0.], [0., 1.]]), torch.tensor([False, False]), .5)
    completed, estimate = episodes.finish_rollout(torch.zeros(2, 2))
    assert completed.numel() == 0 and estimate.tolist() == [0., 1.]
    episodes.step(torch.tensor([[1., 0.], [0., 1.]]), torch.tensor([True, True]), .5)
    completed, _ = episodes.finish_rollout(torch.zeros(2, 2))
    assert completed.tolist() == [[0., 1.5]] and episodes.excluded.item() == 1
    episodes.step(torch.tensor([[1., 0.], [0., 1.]]), torch.tensor([True, True]), .5)
    completed, _ = episodes.finish_rollout(torch.zeros(2, 2))
    assert completed.tolist() == [[1., 0.], [0., 1.]]


@pytest.fixture(params=['cat', 'ppo-lagrangian'])
def real_runner(request):
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_runner_cls
    from scripts.z1_cmdp import build_config
    from src.tasks.hammer.rl.impact_speed_wrapper import (
        configure_impact_speed_controller, configure_impact_speed_experiment,
        install_impact_speed_controller, wrap_impact_speed_env,
    )
    _, task, cfg = build_config(request.param, 0)
    cfg.env.scene.num_envs = 4
    cfg.agent.num_steps_per_env = 2
    cfg.agent.algorithm.num_learning_epochs = 1
    cfg.agent.algorithm.num_mini_batches = 1
    configure_impact_speed_experiment(cfg.env, bounds=cfg.speed_bounds, cost=cfg.speed_cost, mode=cfg.speed_mode)
    configure_impact_speed_controller(cfg.env, sampled_pd500=True, gain_mode='variable')
    env = ManagerBasedRlEnv(cfg.env, device='cpu')
    install_impact_speed_controller(env, sampled_pd500=True, gain_mode='variable')
    wrapped = wrap_impact_speed_env(env, clip_actions=cfg.agent.clip_actions)
    runner = load_runner_cls(task)(wrapped, asdict(cfg.agent), device='cpu')
    try:
        yield runner, env, wrapped, cfg
    finally:
        env.close()


def test_runner_preserves_stock_initial_age_rng_and_next_update_clock(real_runner, monkeypatch):
    from rsl_rl.runners import OnPolicyRunner

    runner, env, wrapped, _ = real_runner
    with torch.random.fork_rng():
        state = torch.random.get_rng_state()
        expected = torch.randint_like(wrapped.episode_length_buf, high=int(wrapped.max_episode_length))
        expected_rng = torch.random.get_rng_state()
        torch.random.set_rng_state(state)

        def inherited_learn(instance, iterations, init_at_random_ep_len=False):
            assert instance is runner and iterations == 1 and not init_at_random_ep_len
            assert torch.equal(wrapped.episode_length_buf, expected)
            assert torch.equal(runner.alg.episodes.eligible, expected.reshape(-1) == 0)
            assert torch.equal(torch.random.get_rng_state(), expected_rng)
            assert runner.current_learning_iteration == env.common_step_counter // 2
            env.common_step_counter += 2

        monkeypatch.setattr(OnPolicyRunner, 'learn', inherited_learn)
        runner.learn(1, init_at_random_ep_len=True)
        runner.learn(1)


def test_real_hook_pre_reset_cost_frame_and_native_reset(real_runner):
    runner, env, wrapped, cfg = real_runner
    wrapped.reset()
    hook = env.metrics_manager.cfg['cat_soft'].func
    tracker = hook._substep_tracker(env)
    tracker._robot = SimpleNamespace(data=SimpleNamespace(joint_vel=torch.zeros(4, 6)))
    for t in range(env.cfg.decimation):
        tracker._robot.data.joint_vel.zero_()
        if t == 1:  # brief overspeed disappears before final substep
            tracker._robot.data.joint_vel[[0, 2], 2] = 3.2
        tracker(env)
    acc = env._hammer_substep_impulse
    acc._pulse[[1, 2], 5] = .02
    hook(env)
    assert env.extras[COST_KEY].tolist() == [[1., 0.], [0., 1.], [1., 1.], [0., 0.]]
    if runner.alg.cmdp_method == 'ppo-lagrangian':
        assert env.extras['cat_delta'].count_nonzero() == 0
        assert all(p.count_nonzero() == 0 for p in hook._cat.probs.values())
    else:
        assert env.extras['cat_delta'][:3].min() > 0
    saved = env.extras[COST_KEY].clone()
    env._reset_idx(torch.arange(4))
    assert acc.impulse.count_nonzero() == 0
    assert tracker.peak_qv_joint.count_nonzero() == 0
    assert torch.equal(env.extras[COST_KEY], saved)


def test_real_runner_collection_checkpoint_and_evaluator_seam(real_runner, tmp_path):
    runner, env, wrapped, cfg = real_runner
    obs, _ = wrapped.reset()
    count = 0
    hook = env.metrics_manager.cfg['cat_soft'].func
    # Real runner inference-mode boundary with synthetic transitions only.
    def step(actions):
        nonlocal count
        count += 1
        env.common_step_counter += 1
        hook._substep_tracker(env).peak_qv_joint.zero_()
        env._hammer_substep_impulse._pulse.zero_()
        if count % 2 == 0:
            hook._substep_tracker(env).peak_qv_joint[0, 1] = 3.2
            env._hammer_substep_impulse._pulse[1, 5] = .02
        hook(env)
        extras = dict(env.extras, time_outs=torch.full((4,), count % 2 == 0))
        return obs, torch.tensor([1., .2, -.1, .5]), torch.full((4,), count % 2 == 0), extras
    wrapped.step = step
    runner.learn(1, init_at_random_ep_len=False)
    assert count == 2
    path = tmp_path / 'model_0.pt'
    runner.save(str(path))
    payload = torch.load(path, weights_only=False)
    assert payload['hammer_cmdp']['contract'] == payload['infos']['impact_speed_contract']['safety']['hammer_cmdp']
    # Real physics updates this native phase buffer in inference mode. A full
    # learner reload must reset it without an illegal out-of-context write.
    with torch.inference_mode():
        env._strike_reference._phi = env._strike_reference._phi.clone()
    assert env._strike_reference._phi.is_inference()
    runner.load(str(path), strict=True)
    assert runner.current_learning_iteration == 1
    runner.load(str(path), load_cfg={'actor': True}, strict=True)
    with pytest.raises(ValueError, match='actor-only'):
        runner.learn(1)
    runner.load(str(path), strict=True)
    from scripts.z1_cmdp import configure_checkpoint_agent
    from scripts.z1_reward_training037 import build_train_config
    _, selected = build_train_config(3)
    configure_checkpoint_agent(selected.agent, payload['infos']['impact_speed_contract'])
    assert selected.agent.algorithm.cmdp_method == runner.alg.cmdp_method
    from scripts.z1_event_critic036_eval import _selected_configuration
    record = dict(training_cell={'index':3}, impact_speed_contract=payload['infos']['impact_speed_contract'],
                  schema='synthetic', task=__import__('scripts.z1_cmdp', fromlist=['build_config']).build_config(runner.alg.cmdp_method, 0)[1])
    factory = _selected_configuration(record, study='reward037')
    _, agent = factory(record['task'])
    assert agent.algorithm.cmdp_method == runner.alg.cmdp_method
    runner.load(str(path), load_cfg={'actor':True, 'critic':True, 'optimizer':True}, strict=True)
    with pytest.raises(ValueError, match='actor-only'):
        runner.learn(1)
    runner.load(str(path), strict=True)
    # Full reload from a partly filled rollout must clear the old cursor/transition.
    with torch.inference_mode():
        runner.alg.act(obs)
        runner.alg.process_env_step(obs, torch.ones(4), torch.zeros(4, dtype=torch.bool), env.extras)
    assert runner.alg.storage.step == 1
    runner.load(str(path), strict=True)
    assert runner.alg.storage.step == 0
    runner.learn(1, init_at_random_ep_len=False)
    assert runner.current_learning_iteration == 1
    assert count == 4
    payload['infos']['impact_speed_contract']['safety']['hammer_cmdp']['method'] = 'n-p3o'
    bad = tmp_path / 'bad.pt'
    torch.save(payload, bad)
    with pytest.raises(ValueError):
        runner.load(str(bad), load_cfg={'actor': True}, strict=True)


def test_real_rolling_window_counts_same_impact_across_steps(real_runner):
    runner, env, wrapped, _ = real_runner
    wrapped.reset()
    hook = env.metrics_manager.cfg['cat_soft'].func
    tracker = hook._substep_tracker(env)
    tracker._robot = SimpleNamespace(data=SimpleNamespace(joint_vel=torch.zeros(4, 6)))
    acc = env._hammer_substep_impulse
    load = torch.zeros(4, 6)
    acc._robot = SimpleNamespace(data=SimpleNamespace(_joint_dof_field=lambda name: load))
    contact = torch.zeros(4, 1)
    acc._sensor = SimpleNamespace(data=SimpleNamespace(found=contact))
    counts = []
    for step in range(4):
        for substep in range(env.cfg.decimation):
            load.zero_()
            contact.zero_()
            if step == 0 and substep == 1:
                load[0, 5] = .02 / env.physics_dt
                contact[0] = 1
            tracker(env)
            acc(env)
        hook(env)
        counts.append(env.extras[COST_KEY][0, 1].item())
    assert counts == [1., 1., 1., 0.]


def test_cat_adapter_preserves_stock_actor_update_and_rng():
    from src.tasks.hammer.rl.cat_ppo import CatPPO
    from src.tasks.hammer.rl.cat_storage import CatRolloutStorage
    adapter, obs = tiny_algorithm('cat')
    base = CatPPO(deepcopy(adapter.actor), deepcopy(adapter.critic),
                  CatRolloutStorage('rl', 2, 2, obs, [1], 'cpu'),
                  num_learning_epochs=1, num_mini_batches=1,
                  schedule='fixed', desired_kl=None, device='cpu')
    for iteration in range(2):
        rng = torch.get_rng_state().clone()
        synthetic_update(adapter, obs, torch.zeros(2, 2, 2), delta=.2)
        expected_rng = torch.get_rng_state().clone()
        torch.set_rng_state(rng)
        with torch.inference_mode():
            for t in range(2):
                base.act(obs)
                base.process_env_step(obs, torch.tensor([1., -.1]), torch.full((2,), t == 1),
                    {'cat_delta': torch.full((2,), .2), 'cat_r_pos': torch.ones(2),
                     'time_outs': torch.tensor([False, t == 1])})
            base.compute_returns(obs)
        base.update()
        assert torch.equal(expected_rng, torch.get_rng_state())
        for a, b in ((adapter.actor, base.actor), (adapter.critic, base.critic)):
            assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())


def test_matched_configuration_changes_only_declared_algorithm_fields():
    from scripts.z1_cmdp import build_config
    from scripts.z1_reward_training037 import build_train_config
    _, baseline = build_train_config(3)
    for method in ('cat', 'ppo-lagrangian'):
        _, _, config = build_config(method, 0)
        expected, actual = asdict(baseline.agent), asdict(config.agent)
        actual['algorithm'].pop('cmdp_method')
        actual['algorithm'].pop('dual_lr')
        actual['algorithm']['class_name'] = expected['algorithm']['class_name']
        assert actual == expected
        assert repr(asdict(config.env)) == repr(asdict(baseline.env))


@pytest.mark.parametrize('corrupt', ['missing_slot', 'step_shape', 'nan_lr'])
def test_corrupt_optimizer_rejected_before_actor_mutation(corrupt):
    alg, obs = tiny_algorithm()
    synthetic_update(alg, obs, torch.ones(2, 2, 2))
    saved = deepcopy(alg.save())
    slot = next(iter(saved['hammer_cmdp']['optimizer']['state'].values()))
    if corrupt == 'missing_slot':
        del slot['exp_avg']
    elif corrupt == 'step_shape':
        slot['step'] = torch.ones(2)
    else:
        saved['hammer_cmdp']['optimizer']['param_groups'][0]['lr'] = float('nan')
    before = deepcopy(alg.actor.state_dict())
    with pytest.raises(ValueError):
        alg.load(saved, None, True)
    assert all(torch.equal(v, before[k]) for k, v in alg.actor.state_dict().items())


@pytest.mark.parametrize('method', ['cat', 'ppo-lagrangian'])
def test_actual_evaluator_record_and_payload_validation(method):
    from tests.test_reward037_entry_eval import policy
    from scripts.z1_event_critic036_eval import validate_record, validate_payload, _policy_id
    from scripts.z1_thirty_evaluation023.records import expected_state_shapes
    from scripts.z1_cmdp import build_config
    from src.tasks.hammer.rl.cmdp import method_contract
    _, _, cfg = build_config(method, 0)
    record = policy(3, 499)
    contract = method_contract(method, cfg.agent.algorithm.gamma)
    record['impact_speed_contract']['safety'] = {'hammer_cmdp': contract}
    record['policy_id'] = _policy_id(3, 499, False, record['impact_speed_contract'])
    assert validate_record(record, study='reward037') is record
    payload = dict(iter=499, infos={'env_state': {'common_step_counter':12000},
                   'impact_speed_contract':record['impact_speed_contract']},
                   actor_state_dict={k:torch.ones(v) for k,v in expected_state_shapes(43,True).items()},
                   critic_state_dict={k:torch.ones(v) for k,v in expected_state_shapes(47).items()},
                   hammer_cmdp={'contract':deepcopy(contract)})
    assert validate_payload(payload, record, study='reward037')['status'] == 'PASS_PAYLOAD_ONLY'
    payload['hammer_cmdp']['contract']['method'] = 'n-p3o'
    with pytest.raises(ValueError, match='metadata differs'):
        validate_payload(payload, record, study='reward037')
    record['impact_speed_contract']['safety']['velocity_cmdp'] = {}
    with pytest.raises(ValueError, match='mixed'):
        validate_record(record, study='reward037')


def test_training_entry_uses_existing_gates_without_launch(monkeypatch, tmp_path):
    from contextlib import contextmanager
    from scripts import z1_cmdp, z1_reward_training037, train
    events = []
    @contextmanager
    def gate(index, output):
        assert index == 3
        events.append('gate')
        yield
    monkeypatch.setattr(z1_reward_training037, 'initial_state_gate', gate)
    monkeypatch.setattr(z1_reward_training037, 'selected_checkpoint_saves', gate)
    monkeypatch.setattr(train, 'run_train', lambda task, cfg, out: events.append(cfg.agent.algorithm.cmdp_method))
    z1_cmdp.main(['--method', 'ppo-lagrangian', '--seed-index', '0', '--output', str(tmp_path/'unused')])
    assert events == ['gate', 'gate', 'ppo-lagrangian']


@pytest.mark.parametrize('variation', [0., 1e-12])
def test_constant_reward_variance_cannot_amplify_cost_advantage(variation):
    from src.tasks.hammer.rl.paper_lagrangian_update import paper_surrogate, standardize_cost_advantages
    raw_reward = torch.tensor([0., variation]).reshape(2, 1, 1)
    reward = (raw_reward - raw_reward.mean()) / (raw_reward.std() + 1e-8)
    costs = torch.tensor([[[0., 0.]], [[1., 0.]]])
    cost_adv = standardize_cost_advantages(costs)
    log_ratio = torch.zeros(2, requires_grad=True)
    loss = paper_surrogate(log_ratio.exp(), reward.flatten(), cost_adv.flatten(0, 1), torch.tensor([1., 0.]), .2)
    loss.backward()
    assert torch.isfinite(loss)
    assert log_ratio.grad.abs().max() < 1.
