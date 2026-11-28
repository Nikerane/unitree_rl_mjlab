"""Conserved first-J50 split ledger, exact opt-in and native construction."""
from copy import deepcopy
import json
from types import SimpleNamespace
import pytest
import torch


def api():
    from src.tasks.hammer.rl import split_impulse_campaign
    return split_impulse_campaign


def event_env(batch=80):
    onset = torch.arange(3,3+batch)
    tracker = SimpleNamespace(started=torch.ones(batch,dtype=torch.bool),
        first_contact_time_s=onset.float()*.00025,
        _substep_count=torch.full((batch,),160),finalized=torch.zeros(batch,dtype=torch.bool),
        productive=torch.ones(batch,dtype=torch.bool),delivered=torch.full((batch,),.5))
    return SimpleNamespace(num_envs=batch,device='cpu',physics_dt=.00025,step_dt=.02,
        cfg=SimpleNamespace(episode_length_s=5.),reset_buf=torch.zeros(batch,dtype=torch.bool),
        _hammer_first_strike=tracker,observation_manager=object())


@pytest.mark.parametrize('alpha',(1.,.5,.25))
def test_every_onset_phase_conserves_one_frozen_j50_and_observes_unpaid(alpha):
    from src.tasks.hammer.mdp.split_impulse import SplitImpulseDeliveredImpulse,event_observation
    from src.tasks.hammer.mdp.spline_credit_deadline import CREDIT_EVENT_FIELDS,elapsed_contact_ticks
    env = event_env()
    term = SplitImpulseDeliveredImpulse(SimpleNamespace(params={'early_fraction':alpha}),env)
    onset = torch.arange(3,83)
    early = ((onset+200+79)//80)*80
    reserve = ((onset+800+79)//80)*80
    total = torch.zeros(80)
    for boundary in range(80,1041,80):
        env._hammer_first_strike._substep_count[:] = boundary
        env._hammer_first_strike.started = boundary >= onset
        env._hammer_first_strike.finalized = elapsed_contact_ticks(env) >= 199
        env.reset_buf = boundary >= reserve
        paid = term(env,i_ref=.5,saturate=False,early_fraction=alpha)*env.step_dt
        expected = (early == boundary).float()*alpha+(reserve == boundary).float()*(1-alpha)
        torch.testing.assert_close(paid,expected)
        total += paid
        # Changing the measurement after freeze must never create a second reward.
        if boundary >= 400:env._hammer_first_strike.delivered.fill_(99.)
        before = term.unpaid_credit.clone()
        obs = torch.cat([event_observation(env,field=f) for f in CREDIT_EVENT_FIELDS],-1)
        torch.testing.assert_close(term.unpaid_credit,before)
        expected_unpaid = ((early <= boundary)&(reserve > boundary)).float()*(1-alpha)
        torch.testing.assert_close(obs[:,2],expected_unpaid)
        torch.testing.assert_close(obs[:,3],torch.where(expected_unpaid > 0,(reserve-boundary).float()/800,0.))
        assert term(env,i_ref=.5,saturate=False,early_fraction=alpha).eq(0).all()
    torch.testing.assert_close(total,torch.ones(80))
    torch.testing.assert_close(term.earned,term.early_paid+term.reserve_paid+term.discarded+term.unpaid_credit)


@pytest.mark.parametrize('reset_tick',(160,240,320,800,880,960))
def test_early_reset_discards_without_accelerating_reserve_and_subset_reset_clears(reset_tick):
    from src.tasks.hammer.mdp.split_impulse import SplitImpulseDeliveredImpulse
    env = event_env(2)
    term = SplitImpulseDeliveredImpulse(SimpleNamespace(params={'early_fraction':.25}),env)
    total = torch.zeros(2)
    for tick in range(80,reset_tick+1,80):
        tracker = env._hammer_first_strike
        tracker._substep_count[:] = tick
        tracker.finalized[:] = tick >= 240
        env.reset_buf[0] = tick == reset_tick
        total += term(env,i_ref=.5,saturate=False,early_fraction=.25)*env.step_dt
    expected = 0. if reset_tick < 240 else .25 if reset_tick < 880 else 1.
    assert float(total[0]) == pytest.approx(expected)
    assert float(term.discarded[0]) == pytest.approx(0. if reset_tick < 240 or reset_tick >= 880 else .75)
    term.reset(torch.tensor([0]))
    tracker.started[0] = tracker.finalized[0] = False
    tracker.first_contact_time_s[0] = 0.
    tracker._substep_count[:] = 1040
    assert term(env,i_ref=.5,saturate=False,early_fraction=.25)[0] == 0
    assert all(float(getattr(term,k)[0]) == 0. for k in ('earned','early_paid','reserve_paid','discarded','unpaid_credit'))


def test_all_six_exact_recipes_and_old_grid_unchanged():
    from scripts.z1_reward_transform import build_config
    for i,setting in enumerate(api().SETTINGS):
        _,cfg = build_config(1,'preserve_negative',reference_id='U22',split_impulse_setting=setting)
        marker = api().configured(cfg.env)
        assert marker['early_fraction'] == (1.,.5,.25)[i%3]
        assert marker['progress_weight'] == (.5 if i<3 else 1.)
        assert cfg.env.rewards['delivered_impulse'].weight == 1.
        assert cfg.agent.max_iterations == 200 and cfg.agent.seed == 2026110202
        assert cfg.speed_cost == 0.
        bad = deepcopy(cfg.env)
        bad.split_impulse_campaign['early_fraction'] = .1
        with pytest.raises(ValueError):api().configured(bad)
    _,old = build_config(0,'preserve_negative',reference_id='U22',reward_grid_setting='R14')
    assert getattr(old.env,api().MARKER,None) is None
    for kwargs in ({'reference_id':'U20'},{'demo_progress_weight':1.},{'reward_grid_setting':'R14'}):
        args = dict(reference_id='U22',split_impulse_setting='S04');args.update(kwargs)
        with pytest.raises(ValueError):build_config(0,'preserve_negative',**args)


@pytest.mark.integration
@pytest.mark.parametrize('setting',('S01','S06'))
def test_native_split_cpu_env_runner_reset_step_and_strict_metadata(setting):
    from dataclasses import asdict
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_runner_cls
    from scripts.z1_reward_transform import build_config
    from src.tasks.hammer.rl.impact_speed_wrapper import (configure_impact_speed_experiment,
        configure_impact_speed_controller,install_impact_speed_controller,wrap_impact_speed_env)
    from src.tasks.hammer.rl.impact_speed_contract import build_impact_speed_metadata
    task,cfg = build_config(0,'preserve_negative',reference_id='U22',split_impulse_setting=setting)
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
        assert obs['critic'][:,-4:].eq(0).all()
        assert runner.alg.actor.obs_normalizer.mask_lookahead
        assert not runner.alg.critic.obs_normalizer.mask_lookahead
        obs,reward,done,extras = wrapped.step(torch.zeros(8,13))
        assert torch.isfinite(reward).all() and env.common_step_counter == 1
        metadata = build_impact_speed_metadata(env,wrapped.clip_actions)
        assert api().validate_metadata(metadata)['setting_id'] == setting
        bad = deepcopy(metadata);bad.pop(api().MARKER)
        with pytest.raises(ValueError):api().validate_metadata(bad)
        # Use native reward -> CaT metric -> _reset_idx ordering on the200ms
        # terminal transition. No direct reset may steal the final reserve.
        tracker=env._hammer_first_strike
        tracker._state.fill_(3);tracker.finalized.fill_(True);tracker.productive.fill_(True)
        tracker.first_contact_time_s.fill_(.00075);tracker._substep_count.fill_(240)
        i_ref=env.reward_manager.get_term_cfg('delivered_impulse').params['i_ref']
        tracker.delivered.fill_(2*i_ref)
        alpha=api().identity(setting)['early_fraction']
        owner=env._split_impulse
        owner(env,i_ref=i_ref,saturate=False,early_fraction=alpha)
        tracker._substep_count.fill_(800)
        captured=[]
        original_reset=env._reset_idx
        def capture_reset(ids):
            captured.extend(owner.records())
            return original_reset(ids)
        env._reset_idx=capture_reset
        _,_,done,_=wrapped.step(torch.zeros(8,13))
        assert done.bool().all() and len(captured)==8
        assert all(r['earned']==pytest.approx(2.) and r['paid']==pytest.approx(2.)
                   and r['reserve_paid']==pytest.approx(2*(1-alpha)) and r['unpaid']==0.
                   and r['discarded']==0. for r in captured)
        assert owner.unpaid_credit.eq(0).all()
    finally:env.close()


@pytest.mark.parametrize('alpha',(1.,.5,.25))
def test_real_substep_tracker_full_j50_all80_phases_and_native_terminal(alpha):
    from tests.test_first_strike_event import _tracker
    from src.tasks.hammer.mdp.split_impulse import SplitImpulseDeliveredImpulse
    from src.tasks.hammer.mdp.spline_horizon import horizon_window_complete
    tracker,step = _tracker(batch=80,window=200,physics_dt=.00025,
        quality_instrumentation=False,finalize_on_depth=False)
    env = tracker._env
    env.step_dt=.02;env.cfg=SimpleNamespace(episode_length_s=5.)
    env.reset_buf=torch.zeros(80,dtype=torch.bool)
    term=SplitImpulseDeliveredImpulse(SimpleNamespace(params={'early_fraction':alpha}),env)
    onset=torch.arange(3,83)
    early=((onset+200+79)//80)*80;reserve=((onset+800+79)//80)*80
    total=torch.zeros(80)
    for tick in range(1,1041):
        contact=(tick>=onset)&((tick<onset+250)|(tick>onset+400))
        step(head_z=-tick*.000001,depth=(tick>=onset).float()*.031,
             contact_on=contact,downward_force=10.)
        if tick%80==0:
            env.reset_buf=horizon_window_complete(env,window_s=.2)
            paid=term(env,i_ref=.5,saturate=False,early_fraction=alpha)*env.step_dt
            expected=(early==tick).float()*alpha+(reserve==tick).float()*(1-alpha)
            torch.testing.assert_close(paid,expected,rtol=1e-5,atol=1e-6)
            total+=paid
    torch.testing.assert_close(tracker.delivered,torch.full((80,),.5),rtol=1e-5,atol=1e-6)
    torch.testing.assert_close(total,torch.ones(80),rtol=1e-5,atol=1e-6)


def split_env(setting='S04'):
    from tests.test_human_reference import metadata_env
    from src.tasks.hammer.mdp.split_impulse import SplitImpulseDeliveredImpulse,SplitImpulseZeroBonus
    env=metadata_env('U22')
    api().configure(env.cfg,setting)
    terms={n:deepcopy(v) for n,v in env.cfg.rewards.items()}
    del env._spline_split_credit
    for name,cls in [('delivered_impulse',SplitImpulseDeliveredImpulse),('accepted_spline_strike',SplitImpulseZeroBonus)]:
        terms[name].func=cls(terms[name],env)
    terms['accepted_spline_strike'].params['robot_cfg'].site_ids=env._hammer_first_strike._site_ids
    env.reward_manager.get_term_cfg=terms.__getitem__;env.reward_manager.active_terms=list(terms)
    env._z1_depth_credit031.impulse_reward_weight=8.
    env.metrics_manager.cfg['native_depth_owner031'].params['impulse_reward_weight']=8.
    env.metrics_manager.cfg['split_impulse_accounting']=deepcopy(env.cfg.metrics['split_impulse_accounting'])
    env._hammer_first_strike._finalize_on_depth=False;env._hammer_first_strike._progress_eps=.0005
    return env


def full_metadata(setting='S04'):
    from src.tasks.hammer.rl.impact_speed_contract import _spline_reward_profile
    from src.tasks.hammer.rl.exploration038_contract import metadata038
    from src.tasks.hammer.mdp.human_reference import reference_identity
    env=split_env(setting)
    return dict(schema_version='impact_speed_v1',split_impulse_campaign=api().identity(setting),
        spline_exploration038=metadata038(env),human_reference=reference_identity('U22'),
        reward_profile=_spline_reward_profile(env))


@pytest.mark.parametrize('setting',('S01','S02','S03','S04','S05','S06'))
def test_strict_metadata_models_and_only_declared_initialization_differences(setting,tmp_path):
    from tests.test_exploration038_contract import models
    from src.tasks.hammer.rl.exploration038_contract import validate_models
    from src.tasks.hammer.rl.impact_speed_contract import validate_impact_speed_metadata
    def initial(s):
        return dict(contract=full_metadata(s),cell=dict(split_impulse_campaign=api().identity(s),
            updates=1,scope='smoke',seed=2026110202,worlds=1024,rollout_steps=24),
            hashes=dict(actor='same',critic='same',physical='same',rng='same'))
    metadata=full_metadata(setting);actor,critic=models()
    api().install_model_mask(actor,critic,metadata);validate_models(actor,critic,metadata)
    validate_impact_speed_metadata(metadata,deepcopy(metadata))
    other=full_metadata('S06' if setting!='S06' else 'S04')
    with pytest.raises(ValueError):validate_impact_speed_metadata(metadata,other)
    selected,reference=initial(setting),initial('S04')
    assert api().normalized_initial(selected)==reference
    selected['cell'].update(updates=200,scope='split_impulse')
    a,b=tmp_path/'actual.json',tmp_path/'reference.json'
    a.write_text(json.dumps(selected));b.write_text(json.dumps(reference))
    assert api().verify_initialization(a,b)
    selected['hashes']['critic']='drift';a.write_text(json.dumps(selected))
    with pytest.raises(ValueError):api().verify_initialization(a,b)


@pytest.mark.parametrize('fault',('marker','alpha','weight','clock','depth','horizon','critic','owner','accounting','i_ref','saturate','mixed'))
def test_live_contract_rejects_split_drift(fault):
    from src.tasks.hammer.rl.exploration038_contract import metadata038
    env=split_env('S06')
    if fault=='marker':env.cfg.split_impulse_campaign['binary_bonus']=1.
    elif fault=='alpha':env.reward_manager.get_term_cfg('delivered_impulse').params['early_fraction']=.5
    elif fault=='weight':env.reward_manager.get_term_cfg('accepted_spline_strike').weight=.1
    elif fault=='clock':env.physics_dt=.002
    elif fault=='depth':env._hammer_first_strike._finalize_on_depth=True
    elif fault=='horizon':env.termination_manager.get_term_cfg('nail_driven').params['window_s']=.05
    elif fault=='critic':env.cfg.observations['critic'].terms['credit_unpaid'].clip=(-1,1)
    elif fault=='owner':env._split_impulse.early_fraction=.5
    elif fault=='accounting':env.metrics_manager.cfg['split_impulse_accounting'].func=lambda env:None
    elif fault=='i_ref':env.reward_manager.get_term_cfg('delivered_impulse').params['i_ref']=1.
    elif fault=='saturate':env.reward_manager.get_term_cfg('delivered_impulse').params['saturate']=True
    elif fault=='mixed':env.cfg.reward_grid_campaign={}
    with pytest.raises(ValueError):metadata038(env)


def test_bank_reader_change_is_declared_only_and_reset_bytes_stay_exact(tmp_path):
    import numpy as np
    from scripts.z1_reward_transform_eval import verify_archived_bank_equivalence
    from src.tasks.hammer.mdp.spline_credit_deadline import CREDIT_EVENT_FIELDS
    old='src.tasks.hammer.mdp.spline_split_event036.split_event_observation'
    new='src.tasks.hammer.mdp.split_impulse.event_observation'
    archived=dict(reference_id='U22',observation_config={'critic':{'terms':{
        f:dict(func=old,params={'field':f},noise=None) for f in CREDIT_EVENT_FIELDS}}})
    current=deepcopy(archived)
    for f in CREDIT_EVENT_FIELDS:current['observation_config']['critic']['terms'][f]['func']=new
    arrays={'obs.actor':np.zeros((32,43)),'obs.critic':np.zeros((32,47)),'data.qpos':np.ones((32,6))}
    path=tmp_path/'bank.npz';np.savez(path,__metadata__=np.array(json.dumps(archived)),**arrays)
    receipt=verify_archived_bank_equivalence(path,arrays,current,split_impulse=True)
    assert receipt['exact_all_arrays'] and receipt['declared_event_reader_change']['current']==new
    for mutate in ('function','params','noise','bytes'):
        bad=deepcopy(current);changed=dict(arrays)
        term=bad['observation_config']['critic']['terms'][CREDIT_EVENT_FIELDS[0]]
        if mutate=='function':term['func']='wrong'
        elif mutate=='params':term['params']['field']='wrong'
        elif mutate=='noise':term['noise']={'std':.1}
        else:changed['obs.critic']=np.ones((32,47))
        with pytest.raises(ValueError):verify_archived_bank_equivalence(path,changed,bad,split_impulse=True)


def test_linear_ledger_above_one_unproductive_gate_and_single_cat_diagnostic():
    from src.tasks.hammer.mdp.split_impulse import SplitImpulseDeliveredImpulse,accounting_metric,event_observation
    from src.tasks.hammer.cat.keys import CAT_DELTA_KEY
    env=event_env(2);tracker=env._hammer_first_strike
    tracker._substep_count.fill_(240);tracker.finalized.fill_(True)
    tracker.delivered.fill_(2.);tracker.productive[1]=False
    env.extras={CAT_DELTA_KEY:torch.tensor([.2,.5])}
    term=SplitImpulseDeliveredImpulse(SimpleNamespace(params={'early_fraction':.25}),env)
    torch.testing.assert_close(term(env,i_ref=.5,saturate=False,early_fraction=.25)*env.step_dt,torch.tensor([1.,0.]))
    accounting_metric(env)
    torch.testing.assert_close(event_observation(env,field='credit_unpaid').flatten(),torch.tensor([3.,0.]))
    tracker._substep_count.fill_(880);env.reset_buf.fill_(True)
    torch.testing.assert_close(term(env,i_ref=.5,saturate=False,early_fraction=.25)*env.step_dt,torch.tensor([3.,0.]))
    accounting_metric(env)
    record=term.records()[0]
    assert record['earned']==record['paid']==4. and record['unpaid']==record['discarded']==0.
    assert record['post_cat_impulse_payout']==pytest.approx(3.2)


@pytest.mark.parametrize('fault',('i_ref','saturate','alpha','mixed','timing','marker','bonus','horizon'))
def test_saved_contract_rejects_recipe_tampering(fault):
    value=full_metadata('S06')
    if fault in ('i_ref','saturate','alpha'):
        key={'i_ref':'i_ref','saturate':'saturate','alpha':'early_fraction'}[fault]
        value['reward_profile']['terms']['delivered_impulse']['params'][key]={'i_ref':1.,'saturate':True,'alpha':.5}[fault]
    elif fault=='mixed':value['reward_grid_campaign']={}
    elif fault=='timing':value['reward_profile']['credit_timing']['boundary']='early_reset'
    elif fault=='marker':value.pop(api().MARKER)
    elif fault=='bonus':value['reward_profile']['terms']['accepted_spline_strike']['params']['width_m']=.02
    else:value['reward_profile']['termination']['params']['window_s']=.05
    with pytest.raises(ValueError):api().validate_metadata(value)
