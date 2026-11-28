"""Approved reward study: exact recipes, event timing and strict replay."""
from copy import deepcopy
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def api():
    name = 'src.tasks.hammer.rl.reward_grid_campaign'
    assert importlib.util.find_spec(name), 'reward grid recipe missing'
    return importlib.import_module(name)


def test_all_approved_settings_build_exact_weights_without_historical_changes():
    from scripts.z1_reward_transform import build_config
    proposal = json.loads(Path('.superpowers/sdd/2026-11-14-z1-demo-progress/analysis-rl-diagnostics/rebalance-debate/reward-focused-matrix-proposal.json').read_text())
    for cell in proposal['cells']:
        _, cfg = build_config(1, 'preserve_negative', reference_id='U22', reward_grid_setting=cell['id'])
        marker = api().configured(cfg.env)
        assert marker['impulse_event_weight'] == cell['impulse_event_weight']
        assert marker['progress_weight'] == cell['progress_weight']
        assert marker['bonus'] == cell['bonus']
        assert marker['bonus_amount'] == cell['bonus_amount']
        assert cfg.agent.max_iterations == 200 and cfg.agent.seed == 2026110202
        assert cfg.env.rewards['delivered_impulse'].weight == cell['impulse_event_weight']
        assert cfg.env.rewards['spline_progress'].weight == cell['progress_weight']
        assert cfg.env.rewards['accepted_spline_strike'].weight == 1.
        assert cfg.speed_cost == 0. and cfg.env.episode_length_s == 5.
        assert cfg.env.metrics['first_strike'].params['finalize_on_depth'] is False
    _, old = build_config(1, 'preserve_negative', reference_id='U22', demo_progress_weight=2.)
    assert old.env.rewards['delivered_impulse'].weight == 8.
    assert getattr(old.env, 'reward_grid_campaign', None) is None


def test_grid_rejects_mixed_treatments_and_recipe_drift():
    from scripts.z1_reward_transform import build_config
    for kwargs in ({'reference_id':'U20'}, {'demo_progress_weight':2.}, {'transform':'reference_clipped'}):
        args = dict(reference_id='U22', reward_grid_setting='R14', **{})
        args.update(kwargs)
        transform = args.pop('transform', 'preserve_negative')
        with pytest.raises(ValueError): build_config(0, transform, **args)
    _, cfg = build_config(0, 'preserve_negative', reference_id='U22', reward_grid_setting='R14')
    cfg.env.rewards['accepted_spline_strike'].params['bonus_amount'] = 1.
    with pytest.raises(ValueError): api().configured(cfg.env)


def event_env():
    tracker = SimpleNamespace(started=torch.tensor([True, True]),
        first_contact_time_s=torch.tensor([.00075, .00075]),
        _substep_count=torch.tensor([200, 200]),
        onset_head_w=torch.zeros(2,3),v_precontact=torch.tensor([1.,0.]),
        finalized=torch.tensor([False,False]),productive=torch.tensor([False,False]),
        delivered=torch.tensor([.1,.1]))
    ref = SimpleNamespace(_nail=torch.zeros(2,3),
        diagnose_current_height=lambda head:(None,None,torch.zeros(2)))
    return SimpleNamespace(num_envs=2,device='cpu',physics_dt=.00025,step_dt=.02,
        cfg=SimpleNamespace(episode_length_s=5.),reset_buf=torch.tensor([False,True]),
        _hammer_first_strike=tracker,_strike_reference=ref)


@pytest.mark.parametrize('mode,amount,want', [('none',0.,[0.,0.]),('physical_contact',.1,[.1,.1]),('accepted_strike',.1,[.1,0.])])
def test_binary_waits_full50ms_no_reset_flush_and_consumes_first_eligibility(mode,amount,want):
    from src.tasks.hammer.mdp.reward_grid import RewardGridEvent
    env = event_env()
    cfg = SimpleNamespace(params=dict(bonus=mode,bonus_amount=amount))
    term = RewardGridEvent(cfg,env)
    p = dict(robot_cfg=None,width_m=.01,bonus=mode,bonus_amount=amount)
    assert (term(env,**p)*env.step_dt).tolist() == [0.,0.]
    env._hammer_first_strike._substep_count[:] = 240
    assert (term(env,**p)*env.step_dt).tolist() == pytest.approx(want)
    assert term(env,**p).eq(0).all()
    term.reset(torch.tensor([1]))
    env._hammer_first_strike.started[1] = False
    assert term(env,**p).eq(0).all()


def test_impulse_uses_complete_productive_snapshot_and_compensates_manager_dt():
    from src.tasks.hammer.mdp.reward_grid import RewardGridDeliveredImpulse
    env = event_env()
    term = RewardGridDeliveredImpulse(None,env)
    assert term(env,i_ref=.05,saturate=False).eq(0).all()

    env._hammer_first_strike.finalized[:] = True
    env._hammer_first_strike.productive[:] = True
    # Snapshot can close at onset-inclusive tick 202, but no payment before elapsed200.
    env._hammer_first_strike._substep_count[:] = 202
    assert term(env,i_ref=.05,saturate=False).eq(0).all()
    env._hammer_first_strike._substep_count[:] = 240
    assert (term(env,i_ref=.05,saturate=False)*env.step_dt).tolist() == [2.,2.]
    assert term(env,i_ref=.05,saturate=False).eq(0).all()
    term.reset(torch.tensor([0]))
    env._hammer_first_strike.productive[0] = False
    assert term(env,i_ref=.05,saturate=False).eq(0).all()


def grid_env(setting='R14'):
    from tests.test_human_reference import metadata_env
    from src.tasks.hammer.mdp.reward_grid import RewardGridEvent, RewardGridDeliveredImpulse
    env = metadata_env('U22')
    api().configure(env.cfg,setting)
    terms = {name:deepcopy(term) for name,term in env.cfg.rewards.items()}
    del env._spline_split_credit
    for name, cls in [('accepted_spline_strike',RewardGridEvent),('delivered_impulse',RewardGridDeliveredImpulse)]:
        terms[name].func = cls(terms[name],env)
    terms['accepted_spline_strike'].params['robot_cfg'].site_ids = env._hammer_first_strike._site_ids
    env.reward_manager.get_term_cfg = terms.__getitem__
    env.reward_manager.active_terms = list(terms)
    env._z1_depth_credit031.impulse_reward_weight = 8.
    env.metrics_manager.cfg['native_depth_owner031'].params['impulse_reward_weight'] = 8.
    env._hammer_first_strike._finalize_on_depth = False
    env._hammer_first_strike._progress_eps = .0005
    return env


def full_metadata(setting='R14'):
    from src.tasks.hammer.rl.impact_speed_contract import _spline_reward_profile
    from src.tasks.hammer.rl.exploration038_contract import metadata038
    from src.tasks.hammer.mdp.human_reference import reference_identity
    env = grid_env(setting)
    return dict(schema_version='impact_speed_v1',reward_grid_campaign=api().identity(setting),
        spline_exploration038=metadata038(env),human_reference=reference_identity('U22'),
        reward_profile=_spline_reward_profile(env))


@pytest.mark.parametrize('setting',('R01','R14','R29'))
def test_live_metadata_and_models_keep_shared_owner_and_reject_cross_setting(setting):
    from tests.test_exploration038_contract import models
    from src.tasks.hammer.rl.exploration038_contract import validate_models
    from src.tasks.hammer.rl.impact_speed_contract import validate_impact_speed_metadata
    marker = full_metadata(setting)
    assert api().validate_metadata(marker)['setting_id'] == setting
    actor,critic = models()
    api().install_model_mask(actor,critic,marker)
    validate_models(actor,critic,marker)
    validate_impact_speed_metadata(marker,deepcopy(marker))
    other = full_metadata('R28' if setting == 'R29' else 'R29')
    with pytest.raises(ValueError):validate_impact_speed_metadata(marker,other)
    bad = deepcopy(marker)
    bad.pop(api().MARKER)
    with pytest.raises(ValueError):api().validate_metadata(bad)


def initial_record(setting):
    return dict(contract=full_metadata(setting),cell=dict(reward_grid_campaign=api().identity(setting),
        updates=1,scope='smoke',seed=2026110202,worlds=1024,rollout_steps=24),
        hashes=dict(physical='unchanged',actor='unchanged',rng='unchanged'),
        initial_observations=dict(actor_sha256='unchanged',critic_sha256='unchanged'))


def test_initialization_normalization_is_narrow_and_checked_before_production(tmp_path):
    reference = initial_record('R14')
    selected = initial_record('R01')
    assert api().normalized_initial(selected) == reference
    for key in ('physical','actor','rng'):
        changed = deepcopy(selected)
        changed['hashes'][key] = 'different'
        assert api().normalized_initial(changed) != reference
    selected['cell'].update(updates=200,scope='reward_grid')
    a,b = tmp_path/'actual.json',tmp_path/'reference.json'
    a.write_text(json.dumps(selected));b.write_text(json.dumps(reference))
    assert api().verify_initialization(a,b)
    selected['cell']['seed'] = 2026110201
    a.write_text(json.dumps(selected))
    with pytest.raises(ValueError):api().verify_initialization(a,b)


def test_premature_native_reset_clears_binary_and_partial_impulse_without_payment():
    from src.tasks.hammer.mdp.reward_grid import RewardGridEvent,RewardGridDeliveredImpulse
    env = event_env()
    p = dict(robot_cfg=None,width_m=.01,bonus='physical_contact',bonus_amount=1.)
    bonus = RewardGridEvent(SimpleNamespace(params=p),env)
    impulse = RewardGridDeliveredImpulse(None,env)
    assert bonus(env,**p).eq(0).all() and impulse(env).eq(0).all()
    bonus.reset(torch.tensor([1]));impulse.reset(torch.tensor([1]))
    env._hammer_first_strike.started[1] = False
    env._hammer_first_strike.finalized[1] = False
    env._hammer_first_strike._substep_count[:] = 240
    assert (bonus(env,**p)*env.step_dt).tolist() == [1.,0.]
    assert impulse(env).eq(0).all()


def test_every_physics_onset_phase_pays_at_first_policy_boundary_after50ms():
    from src.tasks.hammer.mdp.reward_grid import RewardGridEvent,RewardGridDeliveredImpulse,event_observation
    from src.tasks.hammer.mdp.spline_credit_deadline import CREDIT_EVENT_FIELDS
    env = event_env()
    env.num_envs = 80
    tracker = env._hammer_first_strike
    onset = torch.arange(1,81)
    tracker.started = torch.ones(80,dtype=torch.bool)
    tracker.first_contact_time_s = onset.float()*.00025
    tracker._substep_count = torch.full((80,),80)
    tracker.onset_head_w = torch.zeros(80,3)
    tracker.v_precontact = torch.ones(80)
    tracker.finalized = torch.ones(80,dtype=torch.bool)
    tracker.productive = torch.ones(80,dtype=torch.bool)
    tracker.delivered = torch.full((80,),.1)
    env._strike_reference._nail = torch.zeros(80,3)
    env._strike_reference.diagnose_current_height = lambda head:(None,None,torch.zeros(80))
    env.reset_buf = torch.ones(80,dtype=torch.bool)
    env.observation_manager = object()
    p = dict(robot_cfg=None,width_m=.01,bonus='accepted_strike',bonus_amount=.1)
    bonus = RewardGridEvent(SimpleNamespace(params=p),env)
    impulse = RewardGridDeliveredImpulse(None,env)
    due = ((onset+200+79)//80)*80
    total = torch.zeros(80)
    for boundary in (80,160,240,320,400):
        tracker._substep_count[:] = boundary
        expected = (due == boundary).float()
        torch.testing.assert_close(bonus(env,**p)*env.step_dt,expected*.1)
        paid_impulse = impulse(env,i_ref=.05,saturate=False)*env.step_dt
        torch.testing.assert_close(paid_impulse,expected*2.)
        total += paid_impulse
        before = bonus._consumed.clone()
        obs = torch.cat([event_observation(env,field=f) for f in CREDIT_EVENT_FIELDS],-1)
        assert torch.equal(before,bonus._consumed)
        torch.testing.assert_close(obs[:,2],(due > boundary).float())
        torch.testing.assert_close(obs[:,3],(due-boundary).clamp_min(0).float()/800)
    assert total.eq(2.).all()


def test_actual_tracker_arming_full_j50_and_payment_for_all_onset_phases():
    from tests.test_first_strike_event import _tracker
    from src.tasks.hammer.mdp.reward_grid import RewardGridEvent,RewardGridDeliveredImpulse
    tracker,step = _tracker(batch=80,window=200,physics_dt=.00025,
        quality_instrumentation=False,finalize_on_depth=False)
    env = tracker._env
    env.step_dt = .02
    env.cfg = SimpleNamespace(episode_length_s=5.)
    env.reset_buf = torch.zeros(80,dtype=torch.bool)
    env._strike_reference = SimpleNamespace(_nail=torch.zeros(80,3),
        diagnose_current_height=lambda head:(None,None,torch.zeros(80)))
    p = dict(robot_cfg=None,width_m=.01,bonus='accepted_strike',bonus_amount=.1)
    bonus = RewardGridEvent(SimpleNamespace(params=p),env)
    impulse = RewardGridDeliveredImpulse(None,env)
    onset = torch.arange(3,83)
    due = ((onset+200+79)//80)*80
    total = torch.zeros(80)
    for tick in range(1,401):
        contact = tick >= onset
        step(head_z=-tick*.000001,depth=contact.float()*.031,
            contact_on=contact,downward_force=10.)
        if tick%80 == 0:
            expected = (due == tick).float()
            torch.testing.assert_close(bonus(env,**p)*env.step_dt,expected*.1)
            paid = impulse(env,i_ref=.5,saturate=False)*env.step_dt
            torch.testing.assert_close(paid,expected,rtol=1e-5,atol=1e-6)
            total += paid
    torch.testing.assert_close(tracker.delivered,torch.full((80,),.5),rtol=1e-5,atol=1e-6)
    torch.testing.assert_close(total,torch.ones(80),rtol=1e-5,atol=1e-6)


@pytest.mark.parametrize('fault',('bonus','weight','clock','productive','owner','critic','impulse_units','metadata_timing','instrumentation'))
def test_grid_strict_contract_rejects_live_or_saved_recipe_drift(fault):
    from src.tasks.hammer.rl.exploration038_contract import metadata038
    env = grid_env('R14')
    if fault == 'bonus':env.reward_manager.get_term_cfg('accepted_spline_strike').params['bonus_amount'] = 1.
    elif fault == 'weight':env.reward_manager.get_term_cfg('delivered_impulse').weight = 2.
    elif fault == 'clock':env.physics_dt = .002
    elif fault == 'productive':env._hammer_first_strike._progress_eps = 0.
    elif fault == 'owner':env._reward_grid_event.bonus = 'accepted_strike'
    elif fault == 'critic':env.cfg.observations['critic'].terms['credit_unpaid'].scale = 2.
    elif fault == 'instrumentation':
        env.cfg.metrics['native_depth_owner031'].params.pop('impulse_reward_weight')
        env.metrics_manager.cfg['native_depth_owner031'].params.pop('impulse_reward_weight')
        env._z1_depth_credit031.impulse_reward_weight = 4.
    else:
        metadata = full_metadata('R14')
        if fault == 'impulse_units':metadata['spline_exploration038']['impulse']['units'] = 'legacy'
        else:metadata['reward_profile']['credit_timing']['boundary'] = 'early_reset'
        with pytest.raises(ValueError):api().validate_metadata(metadata)
        return
    with pytest.raises(ValueError):metadata038(env)


def test_grid_bank_comparison_allows_only_declared_reader_identity_change(tmp_path):
    import numpy as np
    from scripts.z1_reward_transform_eval import verify_archived_bank_equivalence
    fields = ('credit_contact_seen','credit_contact_age','credit_unpaid','credit_time_to_payout')
    old_func = 'src.tasks.hammer.mdp.spline_split_event036.split_event_observation'
    new_func = 'src.tasks.hammer.mdp.reward_grid.event_observation'
    archived = dict(reference_id='U22',noise_seeds=[1,2,3],observation_term_order=[['critic',list(fields)]],
        observation_config={'critic':{'terms':{f:dict(func=old_func,params={'field':f},noise=None) for f in fields}}})
    current = deepcopy(archived)
    for field in fields:current['observation_config']['critic']['terms'][field]['func'] = new_func
    arrays = {'obs.actor':np.zeros((32,43)),'obs.critic':np.zeros((32,47)),'data.qpos':np.ones((32,6))}
    path = tmp_path/'bank.npz'
    np.savez(path,__metadata__=np.array(json.dumps(archived)),**arrays)
    with pytest.raises(ValueError):verify_archived_bank_equivalence(path,arrays,current)
    receipt = verify_archived_bank_equivalence(path,arrays,current,reward_grid=True)
    assert receipt['exact_all_arrays']
    assert receipt['declared_event_reader_change']['fields'] == list(fields)
    assert receipt['exact_reset_observation_noise_contract'] is False
    for field in fields:
        bad = deepcopy(current)
        bad['observation_config']['critic']['terms'][field]['params']['field'] = 'wrong'
        with pytest.raises(ValueError):verify_archived_bank_equivalence(path,arrays,bad,reward_grid=True)
    for fault in ('noise','order','function'):
        bad = deepcopy(current)
        if fault == 'noise':bad['observation_config']['critic']['terms'][fields[0]]['noise'] = {'std':.01}
        elif fault == 'order':bad['observation_term_order'][0][1].reverse()
        else:bad['observation_config']['critic']['terms'][fields[0]]['func'] = 'wrong.function'
        with pytest.raises(ValueError):verify_archived_bank_equivalence(path,arrays,bad,reward_grid=True)
    changed = dict(arrays,**{'obs.critic':np.ones((32,47))})
    with pytest.raises(ValueError):verify_archived_bank_equivalence(path,changed,current,reward_grid=True)


def test_real_speed_cost_constructor_admits_only_exact_grid_zero_weight():
    from scripts.z1_reward_transform import build_config
    from src.tasks.hammer.mdp.impact_speed import ImpactSpeedCost
    for setting in ('R01','R14','R29'):
        _,cfg = build_config(0,'preserve_negative',reference_id='U22',reward_grid_setting=setting)
        env = SimpleNamespace(cfg=cfg.env,num_envs=8,device='cpu')
        term = ImpactSpeedCost(cfg.env.rewards['speed_goal'],env)
        assert term.num_envs == 8
        cfg.env.reward_grid_campaign['bonus_amount'] += .1
        with pytest.raises(ValueError):ImpactSpeedCost(cfg.env.rewards['speed_goal'],env)
    _,cfg = build_config(0,'preserve_negative',reference_id='U22')
    cfg.env.rewards['speed_goal'].weight = 0.
    with pytest.raises(ValueError):
        ImpactSpeedCost(cfg.env.rewards['speed_goal'],SimpleNamespace(cfg=cfg.env,num_envs=8,device='cpu'))


@pytest.mark.integration
@pytest.mark.parametrize('setting',('R01','R29'))
def test_native_grid_cpu_construction_runner_reset_and_step(setting):
    from dataclasses import asdict
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_runner_cls
    from scripts.z1_reward_transform import build_config
    from src.tasks.hammer.rl.impact_speed_wrapper import (configure_impact_speed_experiment,
        configure_impact_speed_controller,install_impact_speed_controller,wrap_impact_speed_env)
    from src.tasks.hammer.rl.impact_speed_contract import build_impact_speed_metadata
    task,cfg = build_config(0,'preserve_negative',reference_id='U22',reward_grid_setting=setting)
    cfg.env.scene.num_envs = 8
    configure_impact_speed_experiment(cfg.env,bounds=cfg.speed_bounds,cost=cfg.speed_cost,mode=cfg.speed_mode)
    configure_impact_speed_controller(cfg.env,sampled_pd500=True,gain_mode='variable')
    env = ManagerBasedRlEnv(cfg.env,device='cpu')
    try:
        install_impact_speed_controller(env,sampled_pd500=True,gain_mode='variable',startup_ramp_s=0.)
        wrapped = wrap_impact_speed_env(env,clip_actions=cfg.agent.clip_actions)
        runner = load_runner_cls(task)(wrapped,asdict(cfg.agent),device='cpu')
        obs,_ = wrapped.reset()
        assert obs['actor'].shape == (8,43) and obs['critic'].shape == (8,47)
        assert runner.alg.actor.obs_normalizer.mask_lookahead
        assert not runner.alg.critic.obs_normalizer.mask_lookahead
        obs,reward,done,extras = wrapped.step(torch.zeros(8,13))
        assert torch.isfinite(reward).all() and env.common_step_counter == 1
        metadata = build_impact_speed_metadata(env,wrapped.clip_actions)
        assert api().validate_metadata(metadata)['setting_id'] == setting
    finally:
        env.close()
