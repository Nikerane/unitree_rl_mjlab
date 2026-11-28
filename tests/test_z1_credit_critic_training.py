"""Pure finite-adapter behavior; no environment, physics or checkpoint loads."""
from copy import deepcopy
import importlib
import json
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tensordict import TensorDict

from tests.test_spline_credit_critic_contract import environment, models
from tests.test_cat_soft_hook import _ihook
from src.tasks.hammer.rl.runner import HammerOnPolicyRunner


def adapter():
    name='scripts.z1_credit_critic_training'
    assert importlib.util.find_spec(name) is not None, 'finite credit training adapter is missing'
    return importlib.import_module(name)


def runner(index=0):
    ms=[50,100,150,200][index//2];mode='event' if index%2 else 'current'
    env=environment(ms,mode);env.num_envs=1024;env.common_step_counter=0
    env.cfg.scene.num_envs=1024;env.cfg.seed=2026102901
    initial=torch.zeros(1024,43);initial[:,0]=torch.arange(1024,dtype=torch.float32)/1024
    env.obs_buf={'actor':initial,'critic':torch.cat((initial,torch.zeros(1024,4)),-1)if mode=='event'else initial.clone()}
    env.metrics_manager.cfg={'cat_soft':SimpleNamespace(func=_ihook(imp_max_p=.2,use_vel=True))}
    actor,critic=models(mode=='event')
    alg=SimpleNamespace(actor=actor,critic=critic,optimizer=SimpleNamespace(state={}))
    cfg={'actor':{'hidden_dims':[8],'activation':'elu','obs_normalization':True,'distribution_cfg':{'class_name':'src.tasks.hammer.rl.impact_speed_policy:ImpactSpeedGaussian','init_std':1.,'std_type':'scalar'}},'critic':{'hidden_dims':[8],'activation':'elu','obs_normalization':True,'distribution_cfg':None},'num_steps_per_env':24,'seed':2026102901}
    return SimpleNamespace(env=SimpleNamespace(unwrapped=env,clip_actions=1.),alg=alg,cfg=cfg,device='cpu',current_learning_iteration=0)


def test_exact_finite_mapping_builds_all_eight_independent_configs():
    module=adapter();seen=[]
    for i,(ms,mode) in enumerate([(m,c) for m in [50,100,150,200]for c in ['current','event']]):
        cell=module.cell_for_index(i);task,cfg=module.build_train_config(i)
        assert cell=={'index':i,'credit_deadline_ms':ms,'critic_mode':mode,'seed':2026102901,'updates':100,'worlds':1024,'rollout_steps':24}
        assert f'Credit{ms}-Critic{mode.title()}'in task
        assert cfg.env.scene.num_envs==1024 and cfg.agent.max_iterations==100
        assert cfg.agent.seed==2026102901 and cfg.agent.resume is False
        assert cfg.agent.num_steps_per_env==24 and cfg.agent.save_interval==1
        assert cfg.sampled_pd500 is True and cfg.sampled_pd500_gain_mode=='variable'
        assert cfg.speed_bounds==(1.,1.5)and cfg.speed_cost==.8493676 and cfg.speed_mode=='policy'
        assert cfg.qualification_checkpoint is None and cfg.enable_nan_guard is True
        assert cfg.env.terminations['nail_driven'].params=={'window_s':.2}
        assert cfg.env.rewards['accepted_spline_strike'].params['credit_deadline_ms']==ms
        assert cfg.env.metrics['cat_soft'].params['max_p']==.5
        assert cfg.env.metrics['cat_soft'].params['imp_max_p']==.2
        seen.append(cfg)
    assert len({id(cfg)for cfg in seen})==8
    module.cell_for_index(0)['updates']=999
    assert module.cell_for_index(0)['updates']==100


@pytest.mark.parametrize('bad',[True,False,-1,8,0.,'0',None])
def test_indices_refuse_bool_coercion_and_out_of_allocation(bad):
    with pytest.raises(ValueError):adapter().cell_for_index(bad)
    with pytest.raises(ValueError):adapter().build_train_config(bad)


def test_gate_matches_all_eight_models_common_function_and_rollout_rng(monkeypatch,tmp_path):
    module=adapter();draws=[];records=[];predictions=[]
    def learn(r,num_learning_iterations,init_at_random_ep_len=False):
        assert num_learning_iterations==100 and init_at_random_ep_len is True
        draws.append((torch.rand(4).tolist(),np.random.random(4).tolist(),random.random()))
        x=torch.zeros(3,43);x[:,0]=torch.tensor([1.,2.,3.]);x[:,-1]=torch.tensor([1.,0.,1.])
        critic=torch.cat((x,torch.ones(3,4)),-1)if r.alg.critic.obs_dim==47 else x.clone()
        obs=TensorDict({'actor':x,'critic':critic},batch_size=[3])
        predictions.append((r.alg.actor(obs).detach(),r.alg.critic(obs).detach()))
        return 'learned'
    monkeypatch.setattr(HammerOnPolicyRunner,'learn',learn)
    for index in range(8):
        torch.manual_seed(index+99);torch.rand(index+1)
        r=runner(index);out=tmp_path/str(index);out.mkdir()
        with module.matched_initial_state_gate(index,out) as evidence:
            assert HammerOnPolicyRunner.learn(r,100,True)=='learned'
        assert HammerOnPolicyRunner.learn is learn
        assert len(evidence)==1 and evidence[0]['actual_counter']==0
        assert evidence[0]['phase']=='BEFORE_UPDATE_0_AND_FIRST_ROLLOUT'
        assert evidence[0]['cell']['index']==index
        assert evidence[0]['critic_width']==(47 if index%2 else 43)
        assert json.loads((out/'initial-state.json').read_text())==evidence[0]
        records.append(evidence[0])
    assert all(x==draws[0]for x in draws)
    for item in records:
        assert item['hashes']['actor']==records[0]['hashes']['actor']
        assert item['hashes']['shared_critic43']==records[0]['hashes']['shared_critic43']
        assert item['hashes']['actor_normalizer']==records[0]['hashes']['actor_normalizer']
        assert item['initial_observations']['actor_sha256']==records[0]['initial_observations']['actor_sha256']
        assert item['initial_observations']['critic_shared43_sha256']==records[0]['initial_observations']['critic_shared43_sha256']
        assert item['initial_observations']['source']=='existing_env_obs_buf_no_recompute'
        assert item['hashes']['collection_python_rng']==records[0]['hashes']['collection_python_rng']
        assert item['hashes']['collection_numpy_rng']==records[0]['hashes']['collection_numpy_rng']
        assert item['hashes']['collection_cuda_rng']is None
    for a,c in predictions:
        torch.testing.assert_close(a,predictions[0][0],rtol=0,atol=0)
        torch.testing.assert_close(c,predictions[0][1],rtol=1e-6,atol=1e-7)


@pytest.mark.parametrize('bad',['updates','boolean_updates','iteration','counter','optimizer','worlds','steps','velocity','impulse','disabled_impulse','deadline','horizon'])
def test_gate_refuses_drift_before_any_training_or_model_mutation(monkeypatch,bad):
    module=adapter();r=runner();calls=[]
    monkeypatch.setattr(HammerOnPolicyRunner,'learn',lambda *a,**k:calls.append(True))
    n=100
    if bad=='updates':n=99
    elif bad=='boolean_updates':n=True
    elif bad=='iteration':r.current_learning_iteration=1
    elif bad=='counter':r.env.unwrapped.common_step_counter=1
    elif bad=='optimizer':r.alg.optimizer.state[0]={'step':1}
    elif bad=='worlds':r.env.unwrapped.num_envs=1023
    elif bad=='steps':r.cfg['num_steps_per_env']=23
    elif bad=='velocity':r.env.unwrapped.metrics_manager.cfg['cat_soft'].func._max_p=.4
    elif bad=='impulse':r.env.unwrapped.metrics_manager.cfg['cat_soft'].func._imp_max_p=.1
    elif bad=='disabled_impulse':r.env.unwrapped.metrics_manager.cfg['cat_soft'].func._use_impulse=False
    elif bad=='deadline':r.env.unwrapped._spline_deadline_credit.credit_deadline_ms=100
    else:r.env.unwrapped.cfg.terminations['nail_driven'].params['window_s']=.1
    before=deepcopy(r.alg.actor.state_dict())
    with pytest.raises(ValueError):
        with module.matched_initial_state_gate(0):HammerOnPolicyRunner.learn(r,n)
    assert not calls
    for k,v in before.items():torch.testing.assert_close(r.alg.actor.state_dict()[k],v,rtol=0,atol=0)


def test_gate_is_once_only_and_restores_original_after_training_error(monkeypatch):
    module=adapter();r=runner();calls=[]
    def learn(*a,**k):calls.append(True);raise RuntimeError('actual training failed')
    monkeypatch.setattr(HammerOnPolicyRunner,'learn',learn)
    with pytest.raises(RuntimeError,match='actual training failed'):
        with module.matched_initial_state_gate(0):HammerOnPolicyRunner.learn(r,100)
    assert HammerOnPolicyRunner.learn is learn and len(calls)==1
    monkeypatch.setattr(HammerOnPolicyRunner,'learn',lambda *a,**k:None)
    with pytest.raises(ValueError,match='once'):
        with module.matched_initial_state_gate(0):
            HammerOnPolicyRunner.learn(r,100)
            HammerOnPolicyRunner.learn(r,100)


def test_gate_requires_one_call_and_never_overwrites_evidence(tmp_path):
    module=adapter()
    with pytest.raises(ValueError,match='once'):
        with module.matched_initial_state_gate(0):pass
    (tmp_path/'initial-state.json').write_text('retained')
    with pytest.raises(FileExistsError):
        with module.matched_initial_state_gate(0,tmp_path):pass
    assert (tmp_path/'initial-state.json').read_text()=='retained'


def fake_save(monkeypatch,calls):
    def save(r,path,infos=None):
        calls.append(Path(path).name);Path(path).write_bytes(f'checkpoint-{r.current_learning_iteration}'.encode());return 'saved'
    monkeypatch.setattr(HammerOnPolicyRunner,'save',save)
    return save


def test_retained_saves_match_update_clock_and_deduplicate_only_final99(monkeypatch,tmp_path):
    module=adapter();r=runner();calls=[];original=fake_save(monkeypatch,calls);train=tmp_path/'train';train.mkdir()
    with module.selected_checkpoint_saves(0,tmp_path)as evidence:
        for label in [0,1,24,49,99,99]:
            r.current_learning_iteration=label;r.env.unwrapped.common_step_counter=(label+1)*24
            HammerOnPolicyRunner.save(r,str(train/f'model_{label}.pt'))
    assert calls==['model_0.pt','model_24.pt','model_49.pt','model_99.pt']
    assert len(evidence)==5 and evidence[-1]['deduplicated_final_save']is True
    assert (tmp_path/'checkpoint-99-final-save-deduplicated.json').exists()
    assert not(train/'model_1.pt').exists()
    assert HammerOnPolicyRunner.save is original


@pytest.mark.parametrize('bad',['repeat_nonfinal','changed_final','tampered_file','wrong_clock','out_of_budget','old_output'])
def test_save_filter_rejects_ambiguous_or_reused_outputs(monkeypatch,tmp_path,bad):
    module=adapter();r=runner();calls=[];original=fake_save(monkeypatch,calls);train=tmp_path/'train';train.mkdir()
    label=0 if bad=='repeat_nonfinal'else 99
    r.current_learning_iteration=label;r.env.unwrapped.common_step_counter=(label+1)*24
    path=train/f'model_{label}.pt'
    with pytest.raises((ValueError,FileExistsError)):
        with module.selected_checkpoint_saves(0,tmp_path):
            if bad=='old_output':path.write_bytes(b'old')
            elif bad=='wrong_clock':r.env.unwrapped.common_step_counter-=1
            elif bad=='out_of_budget':path=train/'model_100.pt';r.current_learning_iteration=100;r.env.unwrapped.common_step_counter=2424
            HammerOnPolicyRunner.save(r,str(path))
            if bad=='changed_final':
                with torch.no_grad():next(r.alg.actor.parameters()).add_(1)
            elif bad=='tampered_file':path.write_bytes(b'tampered')
            HammerOnPolicyRunner.save(r,str(path))
    assert HammerOnPolicyRunner.save is original


def test_reference_init_handles_rsl_popped_distribution_class_without_mutating_cfg(monkeypatch):
    module=adapter();r=runner();r.cfg['actor']['distribution_cfg'].pop('class_name')
    before=deepcopy(r.cfg)
    monkeypatch.setattr(HammerOnPolicyRunner,'learn',lambda *a,**k:None)
    with module.matched_initial_state_gate(0):HammerOnPolicyRunner.learn(r,100)
    assert r.cfg==before


def test_save_context_is_bound_to_declared_cell_not_another_valid_treatment(monkeypatch,tmp_path):
    module=adapter();r=runner(2);calls=[];fake_save(monkeypatch,calls)
    train=tmp_path/'train';train.mkdir();r.env.unwrapped.common_step_counter=24
    with pytest.raises(ValueError,match='treatment'):
        with module.selected_checkpoint_saves(0,tmp_path):
            HammerOnPolicyRunner.save(r,str(train/'model_0.pt'))
    assert not calls and not list(train.iterdir())


@pytest.mark.parametrize('fault',['actor','critic','extra_columns'])
def test_gate_checks_actual_transferred_state_not_only_reference_hashes(monkeypatch,fault):
    module=adapter();r=runner(1);calls=[]
    from src.tasks.hammer.rl import spline_credit_critic as transfer
    actual=transfer.initialize_matched_credit_models
    def corrupt(actor,critic,reference_actor,reference_critic):
        actual(actor,critic,reference_actor,reference_critic)
        with torch.no_grad():
            if fault=='actor':next(actor.parameters()).add_(.01)
            elif fault=='critic':next(critic.parameters()).add_(.01)
            else:next(critic.parameters())[:,43:].fill_(.01)
    monkeypatch.setattr(transfer,'initialize_matched_credit_models',corrupt)
    monkeypatch.setattr(HammerOnPolicyRunner,'learn',lambda *a,**k:calls.append(True))
    with pytest.raises(ValueError,match='reference|initial'):
        with module.matched_initial_state_gate(1):HammerOnPolicyRunner.learn(r,100)
    assert not calls


def test_explicit_trace_wraps_exact_original_learn_after_initial_record(monkeypatch,tmp_path):
    from contextlib import contextmanager
    from src.tasks.hammer.rl import credit_training_trace
    module=adapter();r=runner();events=[]
    @contextmanager
    def attach(actual_runner,path,*,max_updates):
        assert actual_runner is r and path==tmp_path/'training-trace.jsonl'and max_updates==100
        assert (tmp_path/'initial-state.json').exists()
        events.append('trace_enter')
        try:yield
        finally:events.append('trace_exit')
    def learn(actual_runner,num_learning_iterations,init_at_random_ep_len=False):
        assert actual_runner is r and num_learning_iterations==100 and init_at_random_ep_len is True
        events.append('learn');return 42
    monkeypatch.setattr(credit_training_trace,'attach_credit_training_trace',attach)
    monkeypatch.setattr(HammerOnPolicyRunner,'learn',learn)
    with module.matched_initial_state_gate(0,tmp_path,enable_trace=True):
        assert HammerOnPolicyRunner.learn(r,100,True)==42
    assert events==['trace_enter','learn','trace_exit']


def test_trace_is_not_attached_implicitly(monkeypatch):
    from src.tasks.hammer.rl import credit_training_trace
    module=adapter();r=runner()
    def forbidden(*a,**k):raise AssertionError('implicit tracing')
    monkeypatch.setattr(credit_training_trace,'attach_credit_training_trace',forbidden)
    monkeypatch.setattr(HammerOnPolicyRunner,'learn',lambda *a,**k:'ok')
    with module.matched_initial_state_gate(0):assert HammerOnPolicyRunner.learn(r,100)=='ok'


@pytest.mark.parametrize('value',[True,1,'yes',None])
def test_trace_requires_explicit_boolean_and_output_directory(value):
    module=adapter()
    with pytest.raises(ValueError,match='trace|output'):
        with module.matched_initial_state_gate(0,enable_trace=value):pass


@pytest.mark.parametrize('fault',['missing','actor_width','critic_width','actor_nonfinite','critic_nonfinite'])
def test_initial_observation_attestation_refuses_missing_or_invalid_existing_buffer(monkeypatch,fault):
    module=adapter();r=runner(1);calls=[]
    if fault=='missing':del r.env.unwrapped.obs_buf
    elif fault=='actor_width':r.env.unwrapped.obs_buf['actor']=torch.zeros(1024,42)
    elif fault=='critic_width':r.env.unwrapped.obs_buf['critic']=torch.zeros(1024,43)
    elif fault=='actor_nonfinite':r.env.unwrapped.obs_buf['actor'][0,0]=float('nan')
    else:r.env.unwrapped.obs_buf['critic'][0,46]=float('inf')
    before=deepcopy(r.alg.actor.state_dict())
    monkeypatch.setattr(HammerOnPolicyRunner,'learn',lambda *a,**k:calls.append(True))
    with pytest.raises(ValueError,match='observation'):
        with module.matched_initial_state_gate(1):HammerOnPolicyRunner.learn(r,100)
    assert not calls
    for k,v in before.items():torch.testing.assert_close(r.alg.actor.state_dict()[k],v,rtol=0,atol=0)


@pytest.mark.parametrize('mutation',[None,'actor','collection_numpy_rng','collection_cuda_rng','observation'])
def test_cross_cell_reference_is_checked_before_original_learn(monkeypatch,mutation):
    import inspect
    module=adapter()
    assert 'reference_initial_state' in inspect.signature(module.matched_initial_state_gate).parameters
    calls=[]
    monkeypatch.setattr(HammerOnPolicyRunner,'learn',lambda *a,**k:calls.append(True))
    with module.matched_initial_state_gate(0)as evidence:HammerOnPolicyRunner.learn(runner(0),100)
    reference=deepcopy(evidence[0]);calls.clear();target=runner(1)
    if mutation in ('actor','collection_numpy_rng','collection_cuda_rng'):reference['hashes'][mutation]='0'*64
    elif mutation=='observation':target.env.unwrapped.obs_buf['actor'][0,0]=.123
    if mutation is None:
        with module.matched_initial_state_gate(1,reference_initial_state=reference):HammerOnPolicyRunner.learn(target,100)
        assert calls==[True]
    else:
        with pytest.raises(ValueError,match='initial'):
            with module.matched_initial_state_gate(1,reference_initial_state=reference):HammerOnPolicyRunner.learn(target,100)
        assert not calls


@pytest.mark.parametrize('fault',['hash','observation','identity'])
def test_cross_cell_mismatch_preserves_actual_fingerprints_in_exclusive_failure_record(monkeypatch,tmp_path,fault):
    module=adapter();calls=[]
    monkeypatch.setattr(HammerOnPolicyRunner,'learn',lambda *a,**k:calls.append(True))
    with module.matched_initial_state_gate(0)as passed:
        HammerOnPolicyRunner.learn(runner(0),100)
    reference=deepcopy(passed[0]);calls.clear();target=runner(1)
    if fault=='hash':reference['hashes']['actor']='0'*64
    elif fault=='observation':target.env.unwrapped.obs_buf['actor'][0,0]=.123
    else:reference['phase']='WRONG'
    original=HammerOnPolicyRunner.learn
    with pytest.raises(ValueError,match='initial'):
        with module.matched_initial_state_gate(1,tmp_path,reference_initial_state=reference):
            HammerOnPolicyRunner.learn(target,100)
    assert not calls and HammerOnPolicyRunner.learn is original
    assert not(tmp_path/'initial-state.json').exists()
    record=json.loads((tmp_path/'initial-state-mismatch.json').read_text())
    assert record['status']=='INITIAL_STATE_REFERENCE_MISMATCH_NO_TRAINING'
    assert record['actual_initial_state']['cell']==module.cell_for_index(1)
    assert record['actual_initial_state']['hashes']['actor']==module.tensor_state_digest(target.alg.actor.state_dict())
    assert record['expected_hashes']['actor']==reference['hashes']['actor']
    assert record['expected_initial_observations']['actor_sha256']==reference['initial_observations']['actor_sha256']
    assert 'initial' in record['reason']


def test_existing_initial_mismatch_record_is_never_overwritten_or_reentered(tmp_path):
    module=adapter();p=tmp_path/'initial-state-mismatch.json';p.write_text('preserve failed fingerprints')
    with pytest.raises(FileExistsError):
        with module.matched_initial_state_gate(1,tmp_path):pass
    assert p.read_text()=='preserve failed fingerprints'


def test_two_update_smoke_deduplicates_its_actual_final_checkpoint_without_changing_production_labels(monkeypatch,tmp_path):
    module=adapter();assert module.UPDATES==100 and module.SAVE_INDICES==(0,24,49,99)
    monkeypatch.setattr(module,'UPDATES',2);monkeypatch.setattr(module,'SAVE_INDICES',(0,1))
    r=runner();calls=[];original=fake_save(monkeypatch,calls);train=tmp_path/'train';train.mkdir()
    with module.selected_checkpoint_saves(0,tmp_path)as evidence:
        for label in (0,1,1):
            r.current_learning_iteration=label;r.env.unwrapped.common_step_counter=(label+1)*24
            HammerOnPolicyRunner.save(r,str(train/f'model_{label}.pt'))
    assert calls==['model_0.pt','model_1.pt']
    assert evidence[-1]['iteration']==1 and evidence[-1]['deduplicated_final_save']is True
    assert (tmp_path/'checkpoint-1-final-save-deduplicated.json').exists()
    assert not(tmp_path/'checkpoint-99-final-save-deduplicated.json').exists()
    assert HammerOnPolicyRunner.save is original


def test_reference_init_accepts_real_rsl_omitted_optional_critic_distribution(monkeypatch):
    module=adapter();r=runner();r.cfg['critic'].pop('distribution_cfg');before=deepcopy(r.cfg)
    monkeypatch.setattr(HammerOnPolicyRunner,'learn',lambda *a,**k:'learned')
    with module.matched_initial_state_gate(0)as evidence:
        assert HammerOnPolicyRunner.learn(r,100)=='learned'
    assert r.cfg==before and len(evidence)==1
