"""CPU-only038 recipe, controller, metadata and checkpoint contract checks."""
from copy import deepcopy
from dataclasses import asdict
import importlib
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from tests.test_reward037_recipe import live_env as reward037_env
from tests.test_spline_exploration_pilot_contract import pilot_env
from tests.test_spline_speed_variants import config_value


SETTINGS = ('independent', 'dependent', 'gsde', 'fixed_nominal')


def api(part='contract'):
    module = ('src.tasks.hammer.config.z1.spline_exploration038_cfg' if part == 'cfg'
              else 'src.tasks.hammer.rl.exploration038_contract')
    assert importlib.util.find_spec(module), 'opt-in038 implementation missing'
    return importlib.import_module(module)


def live_env(setting='independent'):
    from mjlab.managers.metrics_manager import MetricsManager
    from src.tasks.hammer.rl.impact_speed_wrapper import configure_impact_speed_controller
    env = reward037_env()
    env.cfg = api('cfg').exploration_env_cfg(play=False, setting=setting)
    configure_impact_speed_controller(env.cfg, sampled_pd500=True,
                                      gain_mode='fixed' if setting == 'fixed_nominal' else 'variable')
    if setting == 'fixed_nominal':
        env._sampled_pd500 = pilot_env('fixed_nominal', 'event')._sampled_pd500
    del env._z1_depth_credit031
    depth = MetricsManager({k:v for k,v in env.cfg.metrics.items() if k.startswith('native_depth_')}, env)
    env.metrics_manager.cfg.update(depth.cfg)
    return env


def models(setting='independent'):
    from src.tasks.hammer.rl.reward_exploration038 import ExplorationActor038
    from src.tasks.hammer.rl.spline_credit_critic import CreditEventCritic
    values = torch.zeros(3, 43)
    values[:, -1] = 1
    obs = TensorDict({'actor':values, 'critic':torch.cat((values,torch.zeros(3,4)), -1)}, batch_size=[3])
    groups = {'actor':['actor'], 'critic':['critic']}
    cfg = api('cfg').exploration_rl_cfg(setting=setting)
    distribution = dict(cfg.actor.distribution_cfg, feature_dim=8)
    actor = ExplorationActor038(obs, groups, 'actor', 13, hidden_dims=(16,8), distribution_cfg=distribution)
    critic = CreditEventCritic(obs, groups, 'critic', 1, hidden_dims=(16,8))
    return actor, critic


@pytest.mark.parametrize('setting', SETTINGS)
def test_config_preserves_reward037_recipe_and_selects_only038_models(setting):
    from src.tasks.hammer.config.z1.spline_reward037_cfg import reward_env_cfg
    from src.tasks.hammer.mdp.spline_exploration_pilot import pilot_startup_age
    cfgmod = api('cfg')
    cfg = cfgmod.exploration_env_cfg(play=False, setting=setting)
    expected = reward_env_cfg(play=False, setting='vic_baseline')
    actual, baseline = asdict(cfg), asdict(expected)
    actual['metrics']['native_depth_owner031'] = baseline['metrics']['native_depth_owner031']
    if setting == 'fixed_nominal':
        for group in ('actor','critic'):
            assert cfg.observations[group].terms['startup_age'].func is pilot_startup_age
            assert cfg.observations[group].terms['startup_age'].params == {'setting':'fixed_nominal'}
            actual['observations'][group] = baseline['observations'][group]
    assert config_value(actual) == config_value(baseline)
    rl = cfgmod.exploration_rl_cfg(setting=setting)
    assert rl.actor.class_name.endswith(':ExplorationActor038')
    assert rl.critic.class_name.endswith(':CreditEventCritic')
    assert rl.algorithm.class_name.endswith(':ExplorationPPO038')
    assert rl.actor.distribution_cfg == dict(
        class_name='src.tasks.hammer.rl.reward_exploration038:ExplorationGaussian038',
        mode='independent' if setting == 'fixed_nominal' else setting,
        feature_dim=rl.actor.hidden_dims[-1], fixed_nominal=setting == 'fixed_nominal')
    marker = api().identity(setting)
    assert marker['setting'] == setting and marker['actor_width'] == 43 and marker['critic_width'] == 47
    assert marker['added_rewards'] == dict(delivered_impulse=True, native_depth_progress031=True,
                                        native_depth_completion031=True)


@pytest.mark.parametrize('setting', SETTINGS)
def test_live_identity_and_models_dispatch_before_historical_contracts(setting):
    from src.tasks.hammer.rl.impact_speed_contract import (
        _observation_metadata, _spline_reward_profile,
        validate_impact_speed_models, validate_impact_speed_metadata,
    )
    contract = api()
    env = live_env(setting)
    marker = contract.metadata038(env)
    assert marker == contract.identity(setting)
    assert marker['gain_mode'] == ('fixed' if setting == 'fixed_nominal' else 'variable')
    full = {'schema_version':'impact_speed_v1', contract.MARKER:marker}
    actor, critic = models(setting)
    actor.distribution.std_param.data.fill_(.7)
    validate_impact_speed_models(actor, critic, full)
    validate_impact_speed_metadata(deepcopy(full), full)
    assert _observation_metadata(env)['observation_widths'] == {'actor':43,'critic':47}
    assert _spline_reward_profile(env)['credit_timing'] == marker['credit_timing']
    from src.tasks.hammer.rl.spline_reward037_contract import reward_metadata
    from src.tasks.hammer.rl.spline_split_event036_contract import split_event_metadata
    assert reward_metadata(env) is None
    with pytest.raises(ValueError):
        split_event_metadata(env)


@pytest.mark.parametrize('fault', ['configured_owner','live_owner','setting','reward_weight',
    'reward_reader','constraint','event_scale','horizon','clock','startup_marker',
    'fixed_mode','fixed_kp','fixed_applied','fixed_ignored','nominal_kd'])
def test_live_metadata_rejects_recipe_controller_and_observation_drift(fault):
    env = live_env('fixed_nominal' if fault.startswith('fixed_') else 'independent')
    if fault == 'configured_owner': env.cfg.metrics['native_depth_owner031'].func = object
    elif fault == 'live_owner': env._z1_depth_credit031 = object()
    elif fault == 'setting': env.cfg.metrics['native_depth_owner031'].params['exploration_setting'] = 'dependent'
    elif fault == 'reward_weight': env.cfg.rewards['native_depth_completion031'].weight = 0.
    elif fault == 'reward_reader': env.cfg.rewards['native_depth_progress031'].func = lambda e: None
    elif fault == 'constraint': env.metrics_manager.cfg['cat_soft'].func._max_p = .2
    elif fault == 'event_scale': env.cfg.observations['critic'].terms['credit_unpaid'].scale = 2.
    elif fault == 'horizon': env.termination_manager.get_term_cfg('nail_driven').params['window_s'] = .05
    elif fault == 'clock': env.physics_dt = .002
    elif fault == 'startup_marker': env.cfg.observations['critic'].terms['startup_age'].params = {'setting':'vic_position_low'}
    elif fault == 'fixed_mode': env._sampled_pd500.gain_mode = 'variable'
    elif fault == 'fixed_kp': env._sampled_pd500.arm_kp[0] += 1.
    elif fault == 'fixed_applied': env._sampled_pd500.gains._kp[0,0] += 1.
    elif fault == 'fixed_ignored': env._sampled_pd500.metadata()['ignored_action_indices'] = []
    else: env._sampled_pd500.arm_kd[0] += 1.
    with pytest.raises(ValueError):
        api().metadata038(env)


@pytest.mark.parametrize('fault', ['old_marker','setting','critic','actor_width','normalizer',
    'frozen_std','mask','epsilon','feature_map','feature_width','matrix_shape','std_head','dependent_law'])
def test_model_and_checkpoint_contract_rejects_shape_only_or_mixed_identity(fault):
    contract = api()
    setting = 'dependent' if fault in ('std_head','dependent_law') else 'gsde'
    metadata = {'schema_version':'impact_speed_v1', contract.MARKER:contract.identity(setting)}
    actor, critic = models(setting)
    if fault == 'old_marker': metadata['spline_reward037'] = {}
    elif fault == 'setting': actor, _ = models('independent')
    elif fault == 'critic': critic.obs_dim = 43
    elif fault == 'actor_width': actor.obs_dim = 42
    elif fault == 'normalizer': actor.obs_normalizer.physical.eps = .02
    elif fault == 'frozen_std': actor.distribution.std_param.requires_grad_(False)
    elif fault == 'mask': actor.distribution.activity_mask = torch.zeros(3,13)
    elif fault == 'epsilon': actor.distribution.variance_epsilon = 1e-12
    elif fault == 'feature_map': actor.distribution.feature_map = 'raw_observations'
    elif fault == 'feature_width': actor.distribution.feature_dim = 43
    elif fault == 'matrix_shape': actor.distribution.sde_log_std = torch.nn.Parameter(torch.zeros(44,6))
    elif fault == 'std_head': actor.std_head = None
    else: actor.distribution.position_distribution.std_type = 'scalar'
    with pytest.raises(ValueError):
        contract.validate_models(actor, critic, metadata)


def test_closed_identity_and_registration_preserve_existing_task_defaults():
    from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
    from src.tasks.hammer.rl.reward_exploration038 import ExplorationRunner038
    from src.tasks.hammer.rl.spline_reward037_contract import reward_identity
    from src.tasks.hammer.rl.reward_exploration032_contract import identity as identity032
    before = (reward_identity('vic_baseline'), identity032('gsde'))
    cfg = api('cfg')
    cfg.register_tasks()
    tasks = set(list_tasks())
    cfg.register_tasks()
    assert set(list_tasks()) == tasks
    for setting in SETTINGS:
        task = cfg.task_id(setting)
        assert task == 'Unitree-Z1-Hammer-Exploration038-' + setting and task in tasks
        assert load_runner_cls(task) is ExplorationRunner038
        assert load_rl_cfg(task).actor.class_name.endswith(':ExplorationActor038')
        assert load_env_cfg(task).rewards['delivered_impulse'].weight == 4.
    assert before == (reward_identity('vic_baseline'), identity032('gsde'))
    value = api().identity('gsde')
    value['exploration']['variance_epsilon'] = 1e-12
    with pytest.raises(ValueError): api().validate_identity(value)
    with pytest.raises(ValueError): cfg.task_id('vic_baseline')
    assert api().metadata038(reward037_env()) is None


@pytest.mark.parametrize('setting', SETTINGS)
def test_complete_metadata_dispatch_avoids_old_recognizers_with_mocked_physical_provenance(setting, monkeypatch):
    """Exercise the real build dispatch; substitute only lower physical provenance."""
    from src.tasks.hammer.rl import impact_speed_contract as main
    from src.tasks.hammer.rl import runner
    from src.tasks.hammer.mdp.impact_speed import ImpactSpeedAction, ImpactSpeedState, ImpactSpeedCost
    env = live_env(setting)
    speed = object.__new__(ImpactSpeedAction)
    speed.cfg = SimpleNamespace(bounds=(.2,.8), mode='policy')
    speed.state = ImpactSpeedState(env.num_envs,'cpu',(.2,.8),'policy')
    terms = {'strike_speed':speed, 'joint_position':SimpleNamespace(action_dim=6)}
    env.action_manager = SimpleNamespace(active_terms=('joint_position','joint_stiffness','strike_speed'),
        action_term_dim=[6,6,1],total_action_dim=13,get_term=lambda n:terms[n])
    live_cost = deepcopy(env.cfg.rewards['speed_goal'])
    live_cost.func = ImpactSpeedCost(live_cost, env)
    prior = env.reward_manager.get_term_cfg
    env.reward_manager.get_term_cfg = lambda n: live_cost if n == 'speed_goal' else prior(n)
    monkeypatch.setattr(runner,'_joint_position_metadata',lambda e,p,**k:
        dict(run_path=p,fixed_actuator_signature=[],action_term='joint_position',**k['observation_metadata']))
    monkeypatch.setattr(runner,'_vic_controller_metadata',lambda *a,**k:dict(variable_impedance={}))
    monkeypatch.setattr(main,'_sampled_vic_treatment_metadata',lambda e:dict(mocked_physical_provenance=True))
    def forbidden(*a, **k):
        raise AssertionError('038 must dispatch before old recipe recognizers')
    for module, name in (
        ('src.tasks.hammer.mdp.spline_learning_variants','learning_metadata'),
        ('src.tasks.hammer.rl.spline_credit_critic_contract','credit_critic_metadata'),
        ('src.tasks.hammer.rl.spline_reward037_contract','reward_metadata'),
        ('src.tasks.hammer.rl.spline_split_event036_contract','split_event_metadata'),
        ('src.tasks.hammer.rl.spline_split_credit_contract','split_metadata'),
        ('src.tasks.hammer.rl.reward_exploration032_contract','metadata032'),
        ('src.tasks.hammer.rl.depth_reward031_contract','depth_metadata031'),
    ):
        monkeypatch.setattr(importlib.import_module(module), name, forbidden)
    metadata = main.build_impact_speed_metadata(env, 1.)
    assert metadata[api().MARKER] == api().identity(setting)
    assert metadata['action_type'] == ('joint_position_fixed_sampled_pd' if setting == 'fixed_nominal'
                                      else 'joint_position_variable_impedance_sampled_pd')
    assert metadata['controller_identity'] == ('sampled_pd500_v1' if setting == 'fixed_nominal'
                                              else 'sampled_vic500_v1')
    assert metadata['observation_widths'] == {'actor':43,'critic':47}
    main.validate_impact_speed_metadata(metadata,deepcopy(metadata))


def test_cross_setting_resume_and_mixed_historical_markers_fail_closed():
    from src.tasks.hammer.rl.impact_speed_contract import validate_impact_speed_metadata
    contract = api()
    metadata = [{'schema_version':'impact_speed_v1',contract.MARKER:contract.identity(s)} for s in SETTINGS]
    for i, saved in enumerate(metadata):
        for j, expected in enumerate(metadata):
            if i != j:
                with pytest.raises(ValueError): validate_impact_speed_metadata(saved,expected)
    mixed = dict(metadata[0],spline_reward037={})
    with pytest.raises(ValueError): validate_impact_speed_metadata(mixed,mixed)


@pytest.fixture(autouse=True)
def forbid_environment_or_checkpoint(monkeypatch):
    from mjlab.envs import ManagerBasedRlEnv
    def forbidden(*a, **k):
        raise AssertionError('physical environment construction/checkpoint loading forbidden in CPU038 contracts')
    monkeypatch.setattr(ManagerBasedRlEnv, '__init__', forbidden)
    monkeypatch.setattr(torch, 'load', forbidden)


def test_explicit_weight8_human_recipe_changes_only_impulse_weight():
    from src.tasks.hammer.config.z1.human_reference_cfg import human_env_cfg
    from src.tasks.hammer.config.z1.spline_exploration038_cfg import set_impulse_reward_weight
    from src.tasks.hammer.rl.exploration038_contract import identity, validate_identity

    control = human_env_cfg(play=False, reference_id='D20')
    treatment = deepcopy(control)
    set_impulse_reward_weight(treatment, 8.)
    assert treatment.rewards['delivered_impulse'].weight == 8.
    assert treatment.metrics['native_depth_owner031'].params.pop('impulse_reward_weight') == 8.
    treatment.rewards['delivered_impulse'].weight = 4.
    assert config_value(asdict(treatment)) == config_value(asdict(control))
    marker = identity('independent', impulse_reward_weight=8.)
    assert validate_identity(marker)['impulse']['weight'] == 8.
    marker['impulse']['weight'] = 4.
    with pytest.raises(ValueError, match='exact recipe'):
        validate_identity(marker)
