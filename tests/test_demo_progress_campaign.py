"""Demonstration campaign admission, historical isolation and reader geometry."""
from copy import deepcopy
from dataclasses import asdict
import importlib
from types import SimpleNamespace

import pytest
import torch


def api():
    module = 'src.tasks.hammer.rl.demo_progress_campaign'
    assert importlib.util.find_spec(module), 'explicit demonstration campaign is not implemented'
    return importlib.import_module(module)


def test_new_window_identity_preserves_historical_checkpoint_identity():
    current = api().identity('U22', 2.)
    historical = deepcopy(current)
    historical['schema'] = 'z1_demo_progress_campaign_v1'
    for key in ('episode_length_s', 'impulse_window_s', 'finalize_on_depth'):
        historical.pop(key)
    assert api().validate_identity(historical) == historical
    assert api().validate_identity(current) == current
    bad = dict(current, finalize_on_depth=True)
    with pytest.raises(ValueError, match='exact recipe'):
        api().validate_identity(bad)


def test_new_campaign_rejects_depth_cutoff_or_timeout_drift():
    from scripts.z1_reward_transform import build_config
    _, cfg = build_config(0, 'preserve_negative', reference_id='U22', demo_progress_weight=2.)
    cfg.env.metrics['first_strike'].params['finalize_on_depth'] = True
    with pytest.raises(ValueError, match='full50ms'):
        api().configured(cfg.env)
    cfg.env.metrics['first_strike'].params['finalize_on_depth'] = False
    cfg.env.episode_length_s = 20.
    with pytest.raises(ValueError, match='5s timeout'):
        api().configured(cfg.env)


@pytest.mark.parametrize('reference', ('U22', 'U20', 'U22+U20'))
@pytest.mark.parametrize('weight', (1., 2., 4.))
def test_demo_config_disables_only_three_physical_rewards_and_retains_metrics(reference, weight):
    from scripts.z1_reward_transform import build_config
    from tests.test_spline_speed_variants import config_value
    task, control = build_config(1, 'preserve_negative', reference_id=reference)
    _, cfg = build_config(1, 'preserve_negative', reference_id=reference, demo_progress_weight=weight)
    assert cfg.speed_cost == 0.
    assert cfg.env.rewards['r_tt'].weight == -1.
    assert cfg.env.rewards['delivered_impulse'].weight == 8.
    assert cfg.env.rewards['spline_progress'].weight == weight
    assert cfg.env.episode_length_s == 5.
    assert cfg.env.metrics['first_strike'].params['finalize_on_depth'] is False
    for name in ('native_depth_progress031', 'native_depth_completion031', 'speed_goal'):
        assert cfg.env.rewards[name].weight == 0.
    assert config_value(asdict(cfg.env.metrics['native_depth_collect031'])) == config_value(asdict(control.env.metrics['native_depth_collect031']))
    for name in ('delivered_impulse','spline_progress','native_depth_progress031','native_depth_completion031','speed_goal'):
        cfg.env.rewards[name].weight = control.env.rewards[name].weight
    cfg.env.metrics['native_depth_owner031'].params.pop('impulse_reward_weight')
    cfg.env.episode_length_s = control.env.episode_length_s
    cfg.env.metrics['first_strike'].params.pop('finalize_on_depth')
    assert config_value(asdict(cfg.env)) == config_value(asdict(control.env))
    assert task.endswith(reference) and cfg.agent.seed == 2026110202


def test_only_explicit_recipe_admits_zero_speed_cost_and_no_timing_or_wrong_reference():
    from scripts.z1_reward_transform import build_config
    from src.tasks.hammer.rl.impact_speed_wrapper import configure_impact_speed_experiment
    from src.tasks.hammer.mdp.impact_speed import validate_speed_goal_weight
    _, cfg = build_config(0, 'preserve_negative', reference_id='U20', demo_progress_weight=2.)
    configure_impact_speed_experiment(cfg.env, bounds=cfg.speed_bounds, cost=cfg.speed_cost, mode=cfg.speed_mode)
    with pytest.raises(ValueError): validate_speed_goal_weight(0.)
    for kwargs in ({'reference_id':'D22'}, {'reference_id':'U22', 'transform':'reference_clipped'}):
        with pytest.raises(ValueError):
            build_config(0, kwargs.get('transform','preserve_negative'), reference_id=kwargs['reference_id'], demo_progress_weight=2.)
    for value in (0., 3., True, float('nan')):
        with pytest.raises(ValueError): api().identity('U22', value)
    bad = deepcopy(getattr(cfg.env, api().MARKER))
    bad['actor_columns'] = [30,31,32,33]
    setattr(cfg.env, api().MARKER, bad)
    with pytest.raises(ValueError):
        configure_impact_speed_experiment(cfg.env, bounds=cfg.speed_bounds, cost=0., mode=cfg.speed_mode)


def demo_env(reference='U22', weight=2.):
    from tests.test_human_reference import metadata_env
    env = metadata_env(reference)
    api().configure(env.cfg, reference, weight)
    # Fixture uses separate real term configs, mirroring manager construction.
    for name, term in env.cfg.rewards.items():
        env.reward_manager.get_term_cfg(name).weight = term.weight
    env._z1_depth_credit031.impulse_reward_weight = 8.
    env.metrics_manager.cfg['native_depth_owner031'].params['impulse_reward_weight'] = 8.
    return env


@pytest.mark.parametrize('reference', ('U22','U20','U22+U20'))
@pytest.mark.parametrize('weight', (1.,2.,4.))
def test_strict_live_contract_keeps_depth_ledger_but_rejects_recipe_drift(reference, weight):
    from src.tasks.hammer.rl.exploration038_contract import metadata038
    env = demo_env(reference, weight)
    assert metadata038(env)['impulse']['weight'] == 8.
    assert env._z1_depth_credit031.ledger.progress_enabled
    assert env._z1_depth_credit031.ledger.completion_enabled
    for name in ('speed_goal','native_depth_progress031','native_depth_completion031','spline_progress','r_tt'):
        original = env.cfg.rewards[name].weight
        env.cfg.rewards[name].weight = original + .1
        with pytest.raises(ValueError): metadata038(env)
        env.cfg.rewards[name].weight = original
    env._u22_reference_clock = SimpleNamespace(mode='path')
    with pytest.raises(ValueError): metadata038(env)


def test_saved_identity_and_actor_mask_cannot_be_cross_loaded_or_omitted():
    from tests.test_exploration038_contract import models
    from src.tasks.hammer.rl.exploration038_contract import identity, validate_models, validate_metadata, MARKER
    from src.tasks.hammer.rl.impact_speed_contract import validate_impact_speed_metadata
    from src.tasks.hammer.rl.u22_lookahead import verify_actor_mask
    from tensordict import TensorDict
    campaign = api().identity('U20', 4.)
    from src.tasks.hammer.mdp.human_reference import reference_identity
    from src.tasks.hammer.rl.impact_speed_contract import _spline_reward_profile
    metadata = {'schema_version':'impact_speed_v1',MARKER:identity('independent',8.), api().MARKER:campaign,
        'human_reference':reference_identity('U20'),
        'reward_profile':_spline_reward_profile(demo_env('U20',4.))}
    actor, critic = models()
    api().install_model_mask(actor, critic, metadata)
    obs = TensorDict({'actor':torch.randn(3,43),'critic':torch.randn(3,47)}, batch_size=[3])
    verify_actor_mask(actor, critic, obs)
    validate_models(actor, critic, metadata)
    validate_impact_speed_metadata(metadata, deepcopy(metadata))
    for mutate in ('mask','weight','missing','impulse','legacy'):
        corrupt = deepcopy(metadata)
        if mutate == 'mask': corrupt[api().MARKER]['actor_columns'].append(30)
        elif mutate == 'weight': corrupt[api().MARKER]['progress_weight'] = 3.
        elif mutate == 'missing': corrupt.pop(api().MARKER)
        elif mutate == 'impulse': corrupt[MARKER] = identity('independent')
        else: corrupt['u22_lookahead_ablation'] = {}
        with pytest.raises(ValueError): validate_impact_speed_metadata(corrupt, metadata)
    actor.obs_normalizer.mask_lookahead = False
    with pytest.raises(ValueError): validate_models(actor, critic, metadata)
    historical = {MARKER:identity('independent')}
    validate_metadata(historical)
    assert historical[MARKER]['impulse']['weight'] == 4.


@pytest.mark.parametrize('reference', ('U22','U20','U22+U20'))
def test_evaluation_uses_each_actual_reader_geometry_and_declares_context_layout(reference):
    from src.tasks.hammer.mdp.human_reference import get_human_reference, reference_spec
    from scripts.z1_reward_transform_eval import reference_geometry, context_layout
    env = SimpleNamespace(num_envs=32,device='cpu')
    ref = get_human_reference(env,reference)
    paths = reference.split('+')
    nail = torch.tensor([.5,0.,.102]).expand(32,-1)
    head = torch.tensor([reference_spec(paths[i % len(paths)])['points_m'][0] for i in range(32)])
    ref.update(head,nail,torch.zeros(32,dtype=torch.long))
    distance, coverage, apex = reference_geometry(ref, head)
    assert distance.max() < 1e-6 and coverage.eq(0).all() and apex.gt(.01).all()
    # A world at its own apex must be measured against that same path.
    head = torch.tensor([reference_spec(paths[i % len(paths)])['points_m'][reference_spec(paths[i % len(paths)])['apex_index']] for i in range(32)])
    distance, _, apex = reference_geometry(ref,head)
    assert distance.max() < 1e-6 and apex.max() < 1e-6
    layout = context_layout(reference)
    assert len(layout) == 32
    assert layout.count('U22') == (16 if len(paths)==2 else 32 if reference=='U22' else 0)
    assert layout.count('U20') == (16 if len(paths)==2 else 32 if reference=='U20' else 0)


def test_disabled_rewards_cannot_pay_or_disappear_from_ledger(tmp_path):
    import json
    path = tmp_path/'reward-transform.jsonl'
    row = dict(update=0,reward_terms={name:dict(mean=0.,sum=0.,min=0.,max=0.) for name in
        ('native_depth_progress031','native_depth_completion031','speed_goal')})
    path.write_text(json.dumps(row)+'\n')
    assert api().verify_zero_ledger(path) == 1
    row['reward_terms']['speed_goal']['max'] = 1e-9
    path.write_text(json.dumps(row)+'\n')
    with pytest.raises(ValueError): api().verify_zero_ledger(path)
    row['reward_terms'].pop('speed_goal')
    path.write_text(json.dumps(row)+'\n')
    with pytest.raises(ValueError): api().verify_zero_ledger(path)


def test_archived_context_equivalence_requires_exact_physics_raw_observations_and_noise(tmp_path):
    import json
    import numpy as np
    from scripts.z1_reward_transform_eval import verify_archived_bank_equivalence
    path = tmp_path/'archived.npz'
    arrays = {'data.qpos':np.ones((32,6)), 'obs.actor':np.zeros((32,43))}
    metadata = dict(reference_id='U22',noise_seeds=[1,2,3],reset_seed=42,worlds=32,
        backend='cuda:0',source_sha256={'evaluator':'old'},context_semantics='historical description',
        observation_term_order=[('actor',['joint_pos','strike_phase','strike_ref_error'])],
        events={'reset':{'params':{'joint_names':('joint1','joint2')}}})
    np.savez(path,__metadata__=np.array(json.dumps(metadata)),**arrays)
    current = dict(metadata,source_sha256={'evaluator':'new'},context_semantics='new accurate description')
    result = verify_archived_bank_equivalence(path,arrays,current)
    assert result['exact_all_arrays'] and result['archived_bank_sha256']
    for corrupt in ('obs','physics','noise','reference','observation_order','reset'):
        new_arrays = {k:v.copy() for k,v in arrays.items()}
        new_metadata = deepcopy(current)
        if corrupt=='obs': new_arrays['obs.actor'][0,30] = .1
        elif corrupt=='physics': new_arrays['data.qpos'][0,0] = .1
        elif corrupt=='noise': new_metadata['noise_seeds'][0] = 99
        elif corrupt=='reference': new_metadata['reference_id'] = 'U20'
        elif corrupt=='observation_order': new_metadata['observation_term_order'][0][1].reverse()
        else: new_metadata['events']['reset']['params']['joint_names'] = ('joint2','joint1')
        with pytest.raises(ValueError): verify_archived_bank_equivalence(path,new_arrays,new_metadata)


def test_production_runner_admission_checks_worlds_seed_and_rollout_without_historical_weight4_gate():
    env = demo_env('U20',4.)
    actor = SimpleNamespace(obs_normalizer=SimpleNamespace(mask_lookahead=True))
    critic = SimpleNamespace(obs_normalizer=SimpleNamespace(mask_lookahead=False))
    runner = SimpleNamespace(env=SimpleNamespace(unwrapped=env),cfg=dict(seed=2026110202,num_steps_per_env=24),
        alg=SimpleNamespace(actor=actor,critic=critic))
    env.num_envs = 1024
    env.cfg.seed = 2026110202
    cell = dict(seed=2026110202,worlds=1024,rollout_steps=24)
    api().validate_runner_budget(runner,cell,smoke=False)
    for target,name,bad in ((env,'num_envs',8),(env.cfg,'seed',2026110201)):
        original = getattr(target,name)
        setattr(target,name,bad)
        with pytest.raises(ValueError): api().validate_runner_budget(runner,cell,smoke=False)
        setattr(target,name,original)
    runner.cfg['num_steps_per_env'] = 23
    with pytest.raises(ValueError): api().validate_runner_budget(runner,cell,smoke=False)


def test_native_mixed_metric_uses_each_worlds_apex_for_stage_counts_and_progress():
    from src.tasks.hammer.mdp.human_reference import MixedPolylineReference
    from src.tasks.hammer.mdp.strike_evaluation import StrikeEvaluationMetric
    ref = MixedPolylineReference('U22+U20',4,'cpu')
    head = torch.zeros(4,1,3)
    nail = torch.tensor([.5,0.,.102]).expand(4,-1)
    for world,path in enumerate(ref.path_id.tolist()):
        head[world,0] = ref.readers[path].original_points[0]
    ref.update(head[:,0],nail,torch.zeros(4,dtype=torch.long))
    tracker = SimpleNamespace(started=torch.zeros(4,dtype=torch.bool),
        _axis=torch.tensor([0.,0.,-1.]),_site_ids=[0],
        _robot=SimpleNamespace(data=SimpleNamespace(site_pos_w=head)),
        _contact_sensor=SimpleNamespace(data=SimpleNamespace(found=torch.zeros(4,1))),
        _impulse_sensor=SimpleNamespace(data=SimpleNamespace(force=torch.zeros(4,1,3))))
    env = SimpleNamespace(num_envs=4,device='cpu',physics_dt=.00025,
        cfg=SimpleNamespace(metrics={'cat_soft':SimpleNamespace(params={'imp_limit':[1.]*6})}),
        _strike_reference=ref,_hammer_first_strike=tracker,
        _hammer_substep_impulse=SimpleNamespace(impulse=torch.zeros(4,6)))
    metric = StrikeEvaluationMetric(None,env)
    first, second = (reader.apex_fraction for reader in ref.readers)
    assert 0 < first < second < 1
    # Feed a known committed approach coordinate into the actual readers. A
    # midpoint belongs to descent on U22 and windup on U20 in the same sample.
    midpoint = (first+second)/2
    for fraction in (midpoint,.9):
        for world,path in enumerate(ref.path_id.tolist()):
            reader = ref.readers[path]
            reader._distance[world] = fraction * reader._approach_length
            head[world,0] = reader.waypoint(reader._distance/reader._total_length)[world]
        metric(env)
    assert ref._forced is None and ref.path_id.tolist() == [0,1,0,1]
    stages = [row['precontact_path']['stages'] for row in metric.collector.records()]
    for world in (0,2):
        assert stages[world]['windup']['sample_count'] == 0
        assert stages[world]['descent']['sample_count'] == 2
        assert stages[world]['windup']['maximum_ordered_progress'] == 1.
        assert stages[world]['descent']['maximum_ordered_progress'] == pytest.approx((.9-first)/(1-first))
    for world in (1,3):
        assert stages[world]['windup']['sample_count'] == 1
        assert stages[world]['descent']['sample_count'] == 1
        assert stages[world]['windup']['maximum_ordered_progress'] == 1.
        assert stages[world]['descent']['maximum_ordered_progress'] == pytest.approx((.9-second)/(1-second))


def test_per_world_stage_split_matches_legacy_single_collectors_including_zero_apex():
    from src.tasks.hammer.mdp.strike_evaluation import StrikeEvaluationCollector
    mixed = StrikeEvaluationCollector(3,'cpu',.00025,[1.]*6)
    mixed.path_split_fraction = torch.tensor([0.,.25,.75])
    singles = [StrikeEvaluationCollector(1,'cpu',.00025,[1.]*6) for _ in range(3)]
    for collector,split in zip(singles,(0.,.25,.75)):
        collector.path_split_fraction = split
    for phase,error in ((0.,.003),(.5,.004),(1.,.005)):
        for collector in (mixed,*singles):
            n = collector.num_envs
            collector.sample(started=torch.zeros(n,dtype=torch.bool),
                contact=torch.zeros(n,dtype=torch.bool),force_world=torch.zeros(n,3),
                axis=torch.tensor([0.,0.,-1.]),load=torch.zeros(n,6),
                approach_height=torch.full((n,),phase),error_m=torch.full((n,),error))
    for world,collector in enumerate(singles):
        for name in ('stage_count','stage_squares','stage_max','stage_progress'):
            torch.testing.assert_close(getattr(mixed,name)[world],getattr(collector,name)[0],rtol=0,atol=0)
