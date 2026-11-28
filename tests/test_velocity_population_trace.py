"""Pure observer regression tests: no physics, models or training."""
import importlib
import json
from types import SimpleNamespace as NS

import pytest
import torch


def module():
    return importlib.import_module('src.tasks.hammer.rl.velocity_population_trace')


def fixture(n=4):
    margin=torch.zeros(n,6)
    cat=NS(raw_constraints={'joint_velocity_excess':margin},
           probs={'joint_velocity_excess':torch.zeros(n,6), 'joint_impulse_excess':torch.zeros(n,6)},
           running_maxes={'joint_velocity_excess':torch.ones(1,6)})
    hook=NS(_cat=cat,_limit=3.1415,_vel_detection='substep',_use_vel=True,
            _robot_cfg=NS(joint_names=tuple(f'joint{i}' for i in range(1,7))))
    tr=NS(started=torch.zeros(n,dtype=torch.bool),productive=torch.zeros(n,dtype=torch.bool),elapsed_since_contact_s=torch.zeros(n))
    env=NS(num_envs=n,device='cpu',physics_dt=.00025,common_step_counter=0,_hammer_first_strike=tr,
           reset_buf=torch.zeros(n,dtype=torch.bool),reset_time_outs=torch.zeros(n,dtype=torch.bool))
    manager=NS(cfg={'cat_soft':NS(func=hook)},compute=lambda: 'METRICS')
    env.metrics_manager=manager; resets=[]
    def reset(ids=None):
        ids=slice(None) if ids is None else ids
        resets.append(ids);tr.started[ids]=False;tr.productive[ids]=False;tr.elapsed_since_contact_s[ids]=0
    manager.reset=reset
    env._reset_idx=lambda ids=None: manager.reset(ids)
    alg=NS(storage=NS(num_transitions_per_env=24,step=0),compute_returns=lambda *a,**k:'RETURNS')
    return NS(env=NS(unwrapped=env),alg=alg),hook,resets


def step(runner, *, reset_ids=()):
    e=runner.env.unwrapped
    e.common_step_counter+=1;e.reset_buf.zero_();e.reset_buf[list(reset_ids)]=True
    assert e.metrics_manager.compute()=='METRICS'
    if reset_ids:e._reset_idx(torch.tensor(reset_ids))
    runner.alg.storage.step+=1


def rollout(runner):
    for _ in range(24):step(runner)
    assert runner.alg.compute_returns(None)=='RETURNS'
    runner.alg.storage.step=0


def rows(path):return [json.loads(x) for x in path.read_text().splitlines()]


def test_all_worlds_raw_velocity_separate_from_probability(tmp_path):
    m=module();r,h,_=fixture(1024);p=tmp_path/'trace.jsonl'
    h._cat.raw_constraints['joint_velocity_excess'].fill_(-1.)
    h._cat.raw_constraints['joint_velocity_excess'][1023,5]=2.
    h._cat.probs['joint_velocity_excess'][1023,5]=.01
    with m.attach_velocity_population_trace(r,p,max_updates=1):rollout(r)
    data=rows(p);u=data[0]
    assert u['scope']=='ALL_WORLDS_POLICY_STEP_ENVELOPE'
    assert u['world_transitions']==1024*24
    assert u['velocity']['exceedance_policy_steps_per_joint']==[0,0,0,0,0,24]
    assert u['velocity']['peak_rad_s_max_per_joint'][5]==pytest.approx(5.1415)
    assert u['velocity']['probability_max_per_joint'][5]==pytest.approx(.01)
    assert u['exact_200ms_contact_window_safety'] is None
    assert data[-1]['all_episode_starts']==1024
    assert data[-1]['active_at_stop_right_censored']==1024


def test_update_straddle_auto_reset_and_unknown_miss(tmp_path):
    m=module();r,h,_=fixture();e=r.env.unwrapped;p=tmp_path/'x'
    with m.attach_velocity_population_trace(r,p,max_updates=2):
        e._hammer_first_strike.started[3]=True
        rollout(r)
        e._hammer_first_strike.productive[3]=True
        e._hammer_first_strike.elapsed_since_contact_s[3]=.12
        e.reset_time_outs[0]=True
        step(r,reset_ids=(0,3))
        for _ in range(23):step(r)
        r.alg.compute_returns(None);r.alg.storage.step=0
    end=rows(p)[-1]
    assert end['native_contact_episodes']==1
    assert end['native_no_contact_episodes']==1
    assert end['native_completed_productive_episodes']==1
    assert end['contact_resets_before_200ms']==1
    assert end['native_timeout_episodes']==1
    assert end['external_reset_episodes']==0
    assert end['all_episode_starts']==6
    assert end['exact_200ms_contact_window_safety'] is None


def test_external_subset_reset_is_explicit_and_does_not_leak(tmp_path):
    m=module();r,_,_=fixture();e=r.env.unwrapped;p=tmp_path/'x'
    with m.attach_velocity_population_trace(r,p,max_updates=1):
        e._hammer_first_strike.started[2]=True
        step(r)
        e._reset_idx(torch.tensor([2]))
        for _ in range(23):step(r)
        r.alg.compute_returns(None);r.alg.storage.step=0
    end=rows(p)[-1]
    assert end['external_reset_episodes']==1
    assert end['external_contact_censored_episodes']==1
    assert end['native_contact_episodes']==0
    assert end['observed_contact_onsets']==1
    assert end['all_episode_starts']==5


def test_restores_exact_methods_and_does_not_mutate_rng_or_tensors(tmp_path):
    m=module();r,h,_=fixture();e=r.env.unwrapped
    methods=(e.metrics_manager.compute,r.alg.compute_returns,e._reset_idx)
    state=torch.random.get_rng_state().clone();raw=h._cat.raw_constraints['joint_velocity_excess'].clone()
    with m.attach_velocity_population_trace(r,tmp_path/'x',max_updates=1):rollout(r)
    assert methods==(e.metrics_manager.compute,r.alg.compute_returns,e._reset_idx)
    assert torch.equal(state,torch.random.get_rng_state())
    assert torch.equal(raw,h._cat.raw_constraints['joint_velocity_excess'])
    assert r.alg.storage.step==0


@pytest.mark.parametrize('name,value',[('max_updates',True),('max_updates',0),('max_updates',501),('max_bytes',True),('max_bytes',0),('max_bytes',17*1024**2)])
def test_bounds_refuse_before_output(tmp_path,name,value):
    m=module();r,_,_=fixture();p=tmp_path/'x'
    with pytest.raises(ValueError):
        with m.attach_velocity_population_trace(r,p,**{name:value}):pass
    assert not p.exists()


def test_update_cap_byte_cap_partial_and_restoration(tmp_path):
    m=module();r,_,_=fixture();e=r.env.unwrapped;original=e.metrics_manager.compute
    with pytest.raises(ValueError,match='byte'):
        with m.attach_velocity_population_trace(r,tmp_path/'tiny',max_bytes=10):rollout(r)
    assert e.metrics_manager.compute==original
    r,_,_=fixture()
    with pytest.raises(ValueError,match='partial'):
        with m.attach_velocity_population_trace(r,tmp_path/'partial'):step(r)
    r,_,_=fixture()
    with pytest.raises(ValueError,match='update'):
        with m.attach_velocity_population_trace(r,tmp_path/'over',max_updates=1):
            rollout(r);step(r)


def test_existing_output_and_bad_joint_shape_refused(tmp_path):
    m=module();r,h,_=fixture();p=tmp_path/'x';p.write_text('PRESERVE')
    with pytest.raises(FileExistsError):
        with m.attach_velocity_population_trace(r,p):pass
    assert p.read_text()=='PRESERVE'
    h._cat.raw_constraints['joint_velocity_excess']=torch.zeros(4,5)
    with pytest.raises(ValueError,match='shape'):
        with m.attach_velocity_population_trace(r,tmp_path/'bad'):step(r)


def test_wrong_joint_identity_refused(tmp_path):
    m=module();r,h,_=fixture();h._robot_cfg=NS(joint_names=('joint2','joint1','joint3','joint4','joint5','joint6'))
    with pytest.raises(ValueError,match='joint identity'):
        with m.attach_velocity_population_trace(r,tmp_path/'x'):pass


def test_changed_ema_changes_pressure_not_raw_risk(tmp_path):
    m=module();result=[]
    for i,(ema,prob) in enumerate(((1.,.5),(10.,.05))):
        r,h,_=fixture(2);h._cat.raw_constraints['joint_velocity_excess'].fill_(.5)
        h._cat.running_maxes['joint_velocity_excess'].fill_(ema)
        h._cat.probs['joint_velocity_excess'].fill_(prob)
        p=tmp_path/str(i)
        with m.attach_velocity_population_trace(r,p,max_updates=1):rollout(r)
        result.append(rows(p)[0]['velocity'])
    assert result[0]['peak_rad_s_max_per_joint']==result[1]['peak_rad_s_max_per_joint']
    assert result[0]['exceedance_policy_steps_per_joint']==result[1]['exceedance_policy_steps_per_joint']
    assert result[0]['probability_max_per_joint']!=result[1]['probability_max_per_joint']
    assert result[0]['ema_max_per_joint']!=result[1]['ema_max_per_joint']


@pytest.mark.parametrize('fault',['nan','negative_ema','probability','threshold_change','unobserved_reset'])
def test_corrupt_or_untracked_live_state_fails_and_restores(tmp_path,fault):
    m=module();r,h,_=fixture();e=r.env.unwrapped;original=e.metrics_manager.compute
    with pytest.raises(ValueError):
        with m.attach_velocity_population_trace(r,tmp_path/'x'):
            if fault=='nan':h._cat.raw_constraints['joint_velocity_excess'][0,0]=float('nan')
            elif fault=='negative_ema':h._cat.running_maxes['joint_velocity_excess'].fill_(-1.)
            elif fault=='probability':h._cat.probs['joint_velocity_excess'].fill_(2.)
            elif fault=='threshold_change':h._limit=4.
            else:
                e._hammer_first_strike.started[0]=True;step(r)
                e._hammer_first_strike.started[0]=False
            step(r)
    assert e.metrics_manager.compute==original


def test_native_reset_must_be_consumed_and_producer_error_restores(tmp_path):
    m=module();r,_,_=fixture();e=r.env.unwrapped;original=e._reset_idx
    with pytest.raises(ValueError,match='reset'):
        with m.attach_velocity_population_trace(r,tmp_path/'x'):
            e.common_step_counter=1;e.reset_buf[0]=True;e.metrics_manager.compute()
            r.alg.storage.step=1;e.common_step_counter=2;e.metrics_manager.compute()
    assert e._reset_idx==original
    r,_,_=fixture();e=r.env.unwrapped
    def broken():raise RuntimeError('producer failed')
    e.metrics_manager.compute=broken
    with pytest.raises(RuntimeError,match='producer failed'):
        with m.attach_velocity_population_trace(r,tmp_path/'error'):step(r)
    assert e.metrics_manager.compute is broken


def test_exceedance_fraction_and_combined_pressure_attribution(tmp_path):
    m=module();r,h,_=fixture();p=tmp_path/'x'
    h._cat.raw_constraints['joint_velocity_excess'].fill_(-1.)
    h._cat.raw_constraints['joint_velocity_excess'][3,0]=1.
    h._cat.probs['joint_velocity_excess'][1]=.2
    h._cat.probs['joint_impulse_excess'][2]=.1
    h._cat.probs['joint_velocity_excess'][3]=.1
    h._cat.probs['joint_impulse_excess'][3]=.1
    with m.attach_velocity_population_trace(r,p,max_updates=1):rollout(r)
    u=rows(p)[0]
    assert u['velocity']['exceedance_policy_step_fraction_per_joint'][0]==.25
    assert u['velocity']['joint_names']==[f'joint{i}' for i in range(1,7)]
    assert u['pressure_winner_policy_steps']==dict(none=24,velocity=24,impulse=24,tie=24)


def test_last_step_reset_does_not_invent_observed_new_episode(tmp_path):
    m=module();r,_,_=fixture();p=tmp_path/'x'
    with m.attach_velocity_population_trace(r,p,max_updates=1):
        for _ in range(23):step(r)
        step(r,reset_ids=(0,));r.alg.compute_returns(None);r.alg.storage.step=0
    end=rows(p)[-1]
    assert end['all_episode_starts']==5
    assert end['observed_episode_starts']==4
    assert end['active_at_stop_right_censored']==3
    assert end['unobserved_episode_starts_at_stop']==1


def test_python_numpy_rng_and_arbitrary_storage_are_unchanged(tmp_path):
    import random
    import numpy as np
    m=module();r,_,_=fixture();r.alg.storage.sentinel=torch.arange(19.)
    def forbidden(*args,**kwargs):raise AssertionError('observer called model/reward')
    r.alg.actor=forbidden;r.alg.critic=forbidden;r.env.unwrapped.reward_manager=NS(compute=forbidden)
    before=(random.getstate(),np.random.get_state(),r.alg.storage.sentinel.clone())
    with m.attach_velocity_population_trace(r,tmp_path/'x',max_updates=1):rollout(r)
    assert random.getstate()==before[0]
    now=np.random.get_state();assert now[0]==before[1][0] and np.array_equal(now[1],before[1][1]) and now[2:]==before[1][2:]
    assert torch.equal(r.alg.storage.sentinel,before[2])


def test_policy_envelope_boundary_uses_rounded_physics_ticks(tmp_path):
    m=module();r,_,_=fixture();e=r.env.unwrapped;e.physics_dt=.00025;p=tmp_path/'x'
    with m.attach_velocity_population_trace(r,p,max_updates=1):
        e._hammer_first_strike.started[0]=True
        e._hammer_first_strike.elapsed_since_contact_s[0]=.1999999
        step(r,reset_ids=(0,))
        for _ in range(23):step(r)
        r.alg.compute_returns(None);r.alg.storage.step=0
    assert rows(p)[-1]['contact_policy_envelopes_reached_200ms']==1
    assert rows(p)[-1]['contact_resets_before_200ms']==0


@pytest.mark.integration
def test_real_two_world_two_update_training_with_existing_trace_and_save(tmp_path, monkeypatch):
    """96 CPU world transitions: software smoke, never policy evaluation."""
    import os
    import shutil
    from scripts import z1_credit_critic_training as adapter
    from scripts.train import run_train
    from scripts.z1_credit_critic_campaign import validate_trace
    from src.tasks.hammer.rl.runner import HammerOnPolicyRunner
    m=module()
    assert os.environ.get('CUDA_VISIBLE_DEVICES','')==''
    output=__import__('pathlib').Path(os.environ.get('Z1_VELOCITY_SMOKE_OUTPUT',str(tmp_path/'real'))).resolve()
    assert shutil.disk_usage(output.parent).free>=600*1024**2
    output.mkdir(exist_ok=False)
    monkeypatch.setattr(adapter,'UPDATES',2);monkeypatch.setattr(adapter,'WORLDS',2)
    monkeypatch.setattr(adapter,'SAVE_INDICES',(0,1))
    task,cfg=adapter.build_train_config(0);cfg.agent.upload_model=False
    original=HammerOnPolicyRunner.learn
    entered=[]
    def population_learn(runner,*args,**kwargs):
        # The outer matched gate already initialized the actor and collection RNG.
        assert (output/'initial-state.json').is_file()
        with m.attach_velocity_population_trace(runner,output/'population.jsonl',max_updates=2) as trace:
            entered.append(trace)
            return original(runner,*args,**kwargs)
    monkeypatch.setattr(HammerOnPolicyRunner,'learn',population_learn)
    with adapter.selected_checkpoint_saves(0,output):
        with adapter.matched_initial_state_gate(0,output,enable_trace=True):
            run_train(task,cfg,output/'train')
    assert len(entered)==1
    data=rows(output/'population.jsonl')
    assert [x['kind'] for x in data]==['update','update','final']
    assert [x['world_transitions'] for x in data[:2]]==[48,48]
    assert [x['common_step_counter'] for x in data[:2]]==[24,48]
    assert all(x['velocity']['joint_names']==[f'joint{i}' for i in range(1,7)] for x in data[:2])
    assert all(x['velocity']['threshold_rad_s']==3.1415 for x in data[:2])
    assert all(sum(x['pressure_winner_policy_steps'].values())==48 for x in data[:2])
    assert data[-1]['observed_episode_starts']>=2
    assert data[-1]['exact_200ms_contact_window_safety'] is None
    for update,row in enumerate(rows(output/'training-trace.jsonl')):
        validate_trace(row,update)
    assert sorted(x.name for x in (output/'train').glob('model_*.pt'))==['model_0.pt','model_1.pt']


def test_controller_owned_reset_method_is_never_replaced(tmp_path):
    m=module();r,_,_=fixture();e=r.env.unwrapped;original=e._reset_idx
    original_metrics_reset=e.metrics_manager.reset
    with m.attach_velocity_population_trace(r,tmp_path/'x',max_updates=1):
        assert e._reset_idx is original
        rollout(r)
    assert e.metrics_manager.reset is original_metrics_reset


def test_observed_productivity_survives_active_stop_and_counts_once(tmp_path):
    m=module();r,_,_=fixture();e=r.env.unwrapped;p=tmp_path/'x'
    with m.attach_velocity_population_trace(r,p,max_updates=2):
        e._hammer_first_strike.started[1]=True
        e._hammer_first_strike.productive[1]=True
        rollout(r);rollout(r)
    end=rows(p)[-1]
    assert end['observed_productive_contact_episodes']==1
    assert end['native_completed_productive_episodes']==0
    assert end['active_observed_productive_at_stop']==1
    assert end['active_at_stop_right_censored']==4
    assert end['exact_200ms_contact_window_safety'] is None


def test_observed_productivity_survives_external_reset_and_new_episode(tmp_path):
    m=module();r,_,_=fixture();e=r.env.unwrapped;p=tmp_path/'x'
    with m.attach_velocity_population_trace(r,p,max_updates=1):
        e._hammer_first_strike.started[2]=True;e._hammer_first_strike.productive[2]=True
        step(r);e._reset_idx(torch.tensor([2]))
        e._hammer_first_strike.started[2]=True;e._hammer_first_strike.productive[2]=True
        step(r,reset_ids=(2,))
        for _ in range(22):step(r)
        r.alg.compute_returns(None);r.alg.storage.step=0
    end=rows(p)[-1]
    assert end['observed_productive_contact_episodes']==2
    assert end['native_completed_productive_episodes']==1
    assert end['external_reset_observed_productive_episodes']==1
    assert end['active_observed_productive_at_stop']==0
    assert end['all_episode_starts']==6


def test_zero_exposure_does_not_invent_productive_observations(tmp_path):
    m=module();r,_,_=fixture();p=tmp_path/'x'
    with m.attach_velocity_population_trace(r,p):pass
    end=rows(p)[-1]
    assert end['observed_productive_contact_episodes']==0
    assert end['native_completed_productive_episodes']==0
    assert end['active_observed_productive_at_stop']==0
    assert end['observed_episode_starts']==0
