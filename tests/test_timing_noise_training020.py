"""Pure CPU admission/clock/trace tests: no simulator, checkpoint load or rollout."""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
import importlib
import json
from pathlib import Path
import random

import numpy as np
import pytest
import torch

from src.tasks.hammer.rl.runner import HammerOnPolicyRunner
from tests.test_z1_exploration_pilot_training import runner as old_runner, live_metadata
from tests.test_credit_training_trace import setup as trace_setup, collect, restored, Algorithm


def api():
    name = 'scripts.z1_timing_noise_training020'
    assert importlib.util.find_spec(name), 'fresh500 timing/noise training adapter missing'
    return importlib.import_module(name)


def trace_api():
    name = 'scripts.z1_timing_noise020.long_credit_trace'
    assert importlib.util.find_spec(name), 'fresh500 long credit trace missing'
    return importlib.import_module(name)


def runner(index=0):
    # Only preexisting pure tensor/SimpleNamespace fixtures; no simulator factory.
    r = old_runner(index % 2)
    seed = (2026103101, 2026103102, 2026103103)[index // 4]
    deadline = (50, 50, 200, 200)[index % 4]
    r.cfg.update(seed=seed, resume=False, max_iterations=500)
    env = r.env.unwrapped
    env.cfg.seed = seed
    env.cfg.rewards['accepted_spline_strike'].params['credit_deadline_ms'] = deadline
    env.reward_manager.get_term_cfg('accepted_spline_strike').params['credit_deadline_ms'] = deadline
    env._spline_deadline_credit.credit_deadline_ms = deadline
    return r


@pytest.fixture(autouse=True)
def forbid_external_execution(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('environment factory/checkpoint deserialization forbidden')
    monkeypatch.setattr(torch, 'load', forbidden)
    from mjlab.envs import ManagerBasedRlEnv
    monkeypatch.setattr(ManagerBasedRlEnv, '__init__', forbidden)


def test_all_twelve_cells_map_to_the_fresh_seed_major_two_by_two_design():
    m = api()
    for index, (seed, deadline, setting) in enumerate([
        (2026103101, 50, 'vic_baseline'), (2026103101, 50, 'vic_position_low'),
        (2026103101, 200, 'vic_baseline'), (2026103101, 200, 'vic_position_low'),
        (2026103102, 50, 'vic_baseline'), (2026103102, 50, 'vic_position_low'),
        (2026103102, 200, 'vic_baseline'), (2026103102, 200, 'vic_position_low'),
        (2026103103, 50, 'vic_baseline'), (2026103103, 50, 'vic_position_low'),
        (2026103103, 200, 'vic_baseline'), (2026103103, 200, 'vic_position_low'),
    ]):
        assert m.cell_for_index(index) == dict(index=index, setting=setting, seed=seed,
            credit_deadline_ms=deadline, critic_mode='current', updates=500, worlds=1024, rollout_steps=24)


@pytest.mark.parametrize('index', [True, False, -1, 12, '0', 0., None])
def test_closed_index_rejects_noninteger_and_outside_allocation(index):
    with pytest.raises(ValueError):
        api().cell_for_index(index)


def test_factory_keeps_the_strict_pilot_science_and_changes_only_fresh_budget_and_seed():
    m = api()
    from scripts import z1_exploration_pilot_training as old
    old_globals = old.UPDATES, old.PILOT_SEEDS, old.SAVE_INDICES
    configs = []
    for index in range(12):
        cell = m.cell_for_index(index)
        task, cfg = m.build_train_config(index)
        old_task, reference = old.build_pilot_train_config(index % 2,
            credit_deadline_ms=(50,50,200,200)[index % 4], critic_mode='current')
        expected = asdict(reference)
        expected['env']['seed'] = expected['agent']['seed'] = cell['seed']
        expected['agent']['max_iterations'] = 500
        assert task == old_task and asdict(cfg) == expected
        assert cfg.agent.resume is False and cfg.agent.num_steps_per_env == 24
        assert cfg.agent.max_iterations == 500 and cfg.agent.logger == 'tensorboard'
        assert cfg.env.scene.num_envs == 1024 and cfg.sampled_pd500_gain_mode == 'variable'
        assert cfg.env.terminations['nail_driven'].params == {'window_s': .2}
        assert cfg.env.rewards['accepted_spline_strike'].params['credit_deadline_ms'] == cell['credit_deadline_ms']
        configs.append(cfg)
    assert len({id(cfg.env) for cfg in configs}) == 12
    assert (old.UPDATES, old.PILOT_SEEDS, old.SAVE_INDICES) == old_globals


def test_all_four_cells_share_initial_nonstd_critic_rng_and_existing_observations_per_seed(monkeypatch, live_metadata):
    m = api(); rows = []; draws = []
    def learn(r, n, init_at_random_ep_len=False):
        draws.append((torch.rand(3).tolist(), np.random.random(3).tolist(), random.random()))
        return 'trained'
    monkeypatch.setattr(HammerOnPolicyRunner, 'learn', learn)
    def forbidden(*args, **kwargs):
        raise AssertionError('extra policy/critic forward or observation getter')
    for index in range(12):
        r = runner(index)
        r.env.get_observations = r.env.unwrapped.get_observations = forbidden
        monkeypatch.setattr(r.alg.actor, 'forward', forbidden)
        monkeypatch.setattr(r.alg.critic, 'forward', forbidden)
        before_cfg = deepcopy(r.cfg)
        baseline = rows[index // 4 * 4] if index % 4 else None
        with m.matched_initial_state_gate(index, None, enable_trace=False,
                reference_initial_state=baseline) as evidence:
            assert HammerOnPolicyRunner.learn(r, 500) == 'trained'
        row = evidence[0]; rows.append(row)
        assert r.cfg == before_cfg and row['actual_counter'] == 0 and row['critic_width'] == 43
        assert row['initial_observations']['source'] == 'existing_env_obs_buf_no_recompute'
        assert row['initial_std'] == pytest.approx([.1]*6+[.3]*6+[1.] if index % 2 else [.3]*12+[1.])
        assert r.alg.actor.distribution.std_param.requires_grad
        if baseline is not None:
            for key in m.COMMON_INITIAL_HASHES:
                assert row['hashes'][key] == baseline['hashes'][key]
            assert row['initial_observations'] == baseline['initial_observations']
            assert draws[-1] == draws[index // 4 * 4]
            assert (row['hashes']['actor'] != baseline['hashes']['actor']) == bool(index % 2)
        elif index:
            assert row['hashes']['actor_shared_non_std'] != rows[0]['hashes']['actor_shared_non_std']
    from scripts.z1_exploration_pilot_training import COMMON_INITIAL_HASHES
    assert m.COMMON_INITIAL_HASHES == COMMON_INITIAL_HASHES


@pytest.mark.parametrize('fault', ['updates100','resume','iteration','counter','optimizer','seed','envseed',
    'worlds','steps','velocity','impulse','scheduler','disabled','wrong_actor','deadline','obs'])
def test_fresh500_gate_rejects_live_recipe_or_freshness_drift_before_learning(monkeypatch, live_metadata, fault):
    m = api(); r = runner(); calls = []; n = 500
    hook = r.env.unwrapped.metrics_manager.cfg['cat_soft'].func
    if fault == 'updates100': n = 100
    elif fault == 'resume': r.cfg['resume'] = True
    elif fault == 'iteration': r.current_learning_iteration = 1
    elif fault == 'counter': r.env.unwrapped.common_step_counter = 1
    elif fault == 'optimizer': r.alg.optimizer.state[0] = {}
    elif fault == 'seed': r.cfg['seed'] += 1
    elif fault == 'envseed': r.env.unwrapped.cfg.seed += 1
    elif fault == 'worlds': r.env.unwrapped.num_envs = 1023
    elif fault == 'steps': r.cfg['num_steps_per_env'] = 23
    elif fault == 'velocity': hook._max_p = .4
    elif fault == 'impulse': hook._imp_max_p = .1
    elif fault == 'scheduler': hook._velocity_pressure = object()
    elif fault == 'disabled': hook._use_impulse = False
    elif fault == 'wrong_actor': r.alg.actor = old_runner(3).alg.actor
    elif fault == 'deadline':
        r.env.unwrapped.reward_manager.get_term_cfg('accepted_spline_strike').params['credit_deadline_ms'] = 200
        r.env.unwrapped._spline_deadline_credit.credit_deadline_ms = 200
    elif fault == 'obs': r.env.unwrapped.obs_buf['actor'] = torch.zeros(1024,42)
    original = lambda *args, **kwargs: calls.append(True)
    monkeypatch.setattr(HammerOnPolicyRunner, 'learn', original)
    with pytest.raises(ValueError):
        with m.matched_initial_state_gate(0, None, enable_trace=False):
            HammerOnPolicyRunner.learn(r,n)
    assert not calls and HammerOnPolicyRunner.learn is original


def test_gate_is_once_only_and_restores_on_missing_duplicate_and_raised_learning(monkeypatch, live_metadata):
    m = api(); original = lambda *args, **kwargs: None
    monkeypatch.setattr(HammerOnPolicyRunner, 'learn', original)
    with pytest.raises(ValueError, match='once'):
        with m.matched_initial_state_gate(0, None, enable_trace=False): pass
    with pytest.raises(ValueError, match='once'):
        with m.matched_initial_state_gate(0, None, enable_trace=False):
            HammerOnPolicyRunner.learn(runner(),500)
            HammerOnPolicyRunner.learn(runner(),500)
    assert HammerOnPolicyRunner.learn is original


@pytest.mark.parametrize('fault', ['hash','rng','observation','seed','setting','wrong_deadline_reference','malformed'])
def test_reference_mismatch_is_preserved_before_learning_and_consumes_directory(monkeypatch,tmp_path,live_metadata,fault):
    m=api(); calls=[]
    original=lambda *args,**kwargs:calls.append(True)
    monkeypatch.setattr(HammerOnPolicyRunner,'learn',original)
    with m.matched_initial_state_gate(0,None,enable_trace=False) as rows:
        HammerOnPolicyRunner.learn(runner(),500)
    reference=deepcopy(rows[0]);calls.clear();target=runner(3)
    if fault=='hash':reference['hashes']['actor_shared_non_std']='0'*64
    elif fault=='rng':reference['hashes']['collection_python_rng']='0'*64
    elif fault=='observation':target.env.unwrapped.obs_buf['critic'][0,0]=.1
    elif fault=='seed':reference['cell']['seed']+=1
    elif fault=='setting':reference['cell']['setting']='vic_position_low'
    elif fault=='wrong_deadline_reference':reference['cell']['credit_deadline_ms']=200
    else:reference['hashes']=[]
    with pytest.raises(ValueError):
        with m.matched_initial_state_gate(3,tmp_path,enable_trace=False,reference_initial_state=reference):
            HammerOnPolicyRunner.learn(target,500)
    assert not calls and not (tmp_path/'initial-state.json').exists()
    row=json.loads((tmp_path/'initial-state-mismatch.json').read_text())
    assert row['status']=='INITIAL_STATE_REFERENCE_MISMATCH_NO_TRAINING'
    assert row['actual_initial_state']['cell']['credit_deadline_ms']==200
    with pytest.raises(FileExistsError):
        with m.matched_initial_state_gate(3,tmp_path,enable_trace=False):pass
    assert HammerOnPolicyRunner.learn is original


def test_both_500_observers_attach_after_initial_evidence_and_restore_on_failure(monkeypatch,tmp_path,live_metadata):
    m=api();events=[]
    trace=trace_api()
    from src.tasks.hammer.rl import velocity_population_trace
    def context(name,cap):
        @contextmanager
        def attach(r,path,*,max_updates,max_bytes):
            assert (tmp_path/'initial-state.json').exists() and max_updates==500 and max_bytes==cap
            events.append(name+' enter')
            try:yield
            finally:events.append(name+' exit')
        return attach
    monkeypatch.setattr(trace,'attach_credit_training_trace',context('credit',96*1024**2))
    monkeypatch.setattr(velocity_population_trace,'attach_velocity_population_trace',context('population',16*1024**2))
    def learn(*args,**kwargs):events.append('learn');raise RuntimeError('native failure')
    monkeypatch.setattr(HammerOnPolicyRunner,'learn',learn)
    with pytest.raises(RuntimeError):
        with m.matched_initial_state_gate(0,tmp_path):HammerOnPolicyRunner.learn(runner(),500)
    assert events==['credit enter','population enter','learn','population exit','credit exit']
    assert HammerOnPolicyRunner.learn is learn


def test_six_checkpoint_labels_enforce_after_update_clock_and_final12000_dedup(monkeypatch,tmp_path,live_metadata):
    m=api();r=runner(3);calls=[];(tmp_path/'train').mkdir()
    def save(r,path,infos=None):
        assert infos['impact_speed_contract']['spline_exploration_pilot']['setting']=='vic_position_low'
        calls.append(Path(path).name);Path(path).write_bytes(b'checkpoint'+str(r.current_learning_iteration).encode())
    monkeypatch.setattr(HammerOnPolicyRunner,'save',save)
    with m.selected_checkpoint_saves(3,tmp_path) as rows:
        for label in (0,1,24,49,99,100,249,498,499,499):
            r.current_learning_iteration=label;r.env.unwrapped.common_step_counter=(label+1)*24
            HammerOnPolicyRunner.save(r,str(tmp_path/'train'/f'model_{label}.pt'))
    assert calls==['model_0.pt','model_24.pt','model_49.pt','model_99.pt','model_249.pt','model_499.pt']
    assert [row['common_step_counter'] for row in rows]==[24,600,1200,2400,6000,12000,12000]
    assert rows[-1]['deduplicated_final_save'] and len(rows)==7
    assert json.loads((tmp_path/'checkpoint-499-live.json').read_text())['common_step_counter']==12000
    assert (tmp_path/'checkpoint-499-final-save-deduplicated.json').exists()


@pytest.mark.parametrize('fault',['counter','iteration','old_output','path','wrong_marker','different_owner',
    'changed_final','changed_file','third_final','label500','early_duplicate'])
def test_checkpoints_reject_drift_path_consumption_and_duplicate_abuse(monkeypatch,tmp_path,live_metadata,fault):
    m=api();r=runner();(tmp_path/'train').mkdir()
    def save(r,path,infos=None):Path(path).write_bytes(b'saved')
    monkeypatch.setattr(HammerOnPolicyRunner,'save',save)
    label=0 if fault=='early_duplicate' else 499
    if fault=='label500':label=500
    path=tmp_path/'train'/f'model_{label}.pt'
    r.current_learning_iteration=label;r.env.unwrapped.common_step_counter=(label+1)*24
    if fault=='counter':r.env.unwrapped.common_step_counter-=1
    elif fault=='iteration':r.current_learning_iteration-=1
    elif fault=='old_output':path.write_bytes(b'old')
    elif fault=='path':path=tmp_path/f'model_{label}.pt'
    infos={'impact_speed_contract':{'wrong':True}} if fault=='wrong_marker' else None
    with pytest.raises((ValueError,FileExistsError)):
        with m.selected_checkpoint_saves(0,tmp_path):
            HammerOnPolicyRunner.save(r,str(path),infos)
            if fault=='different_owner':
                r=runner();r.current_learning_iteration=499;r.env.unwrapped.common_step_counter=12000
            elif fault=='changed_final':next(r.alg.actor.parameters()).data.add_(.1)
            elif fault=='changed_file':path.write_bytes(b'changed')
            HammerOnPolicyRunner.save(r,str(path))
            if fault=='third_final':HammerOnPolicyRunner.save(r,str(path))
    assert HammerOnPolicyRunner.save is save


def test_long_trace_collects_500_bounded_rows_and_preserves_existing_returns_rng_and_schema(tmp_path):
    m=trace_api();r,raw,pos=trace_setup();path=tmp_path/'trace.jsonl'
    control=deepcopy(r.alg.storage);control.step=24;Algorithm(control).compute_returns(None)
    rng=torch.random.get_rng_state().clone()
    with m.attach_credit_training_trace(r,path) as trace:
        for update in range(500):
            collect(r,raw,pos);r.alg.compute_returns(None)
            assert trace.buffer==[] and trace.updates==update+1
        assert trace.written<=160*1024**2
        with pytest.raises(ValueError,match='cap'):
            collect(r,raw,pos,count=1)
    restored(r)
    assert r.alg.critic.calls==500 and r.env.unwrapped.metrics_manager.calls==12001
    torch.testing.assert_close(torch.random.get_rng_state(),rng,rtol=0,atol=0)
    torch.testing.assert_close(r.alg.storage.returns,control.returns,rtol=0,atol=0)
    rows=path.read_text().splitlines()
    assert len(rows)==500
    assert [json.loads(row)['update'] for row in rows]==list(range(500))
    last=json.loads(rows[-1]);assert last['schema']=='z1_credit_training_trace_v1'
    assert last['world_ids']==[0,1] and len(last['steps'])==24
    assert last['steps'][-1]['pre_reset']['accepted_credit_paid']==[1.,1.]
    assert last['steps'][-1]['stored']['raw_advantage']==(control.returns[-1]-control.values[-1])[:2,0].tolist()


def test_long_trace_first_row_is_byte_identical_to_historical_collector(tmp_path):
    from src.tasks.hammer.rl.credit_training_trace import attach_credit_training_trace
    for attach,name in ((attach_credit_training_trace,'old'),(trace_api().attach_credit_training_trace,'long')):
        r,raw,pos=trace_setup()
        with attach(r,tmp_path/name):collect(r,raw,pos);r.alg.compute_returns(None)
    assert (tmp_path/'old').read_bytes()==(tmp_path/'long').read_bytes()


@pytest.mark.parametrize('bad',[{'max_updates':100},{'max_updates':499},{'max_updates':501},{'max_updates':True},
    {'max_bytes':0},{'max_bytes':True},{'max_bytes':160*1024**2+1},{'world_ids':(False,1)}])
def test_long_trace_invalid_limits_fail_before_attachment_or_output(tmp_path,bad):
    r,_,_=trace_setup();path=tmp_path/'trace'
    with pytest.raises(ValueError):
        with trace_api().attach_credit_training_trace(r,path,**bad):pass
    assert not path.exists();restored(r)


@pytest.mark.parametrize('fault',['cap','partial','native_metrics','native_returns'])
def test_long_trace_failures_restore_and_keep_only_complete_bounded_rows(tmp_path,fault):
    r,raw,pos=trace_setup();path=tmp_path/'trace'
    with pytest.raises((ValueError,RuntimeError)):
        with trace_api().attach_credit_training_trace(r,path,max_bytes=64 if fault=='cap' else 160*1024**2) as trace:
            if fault=='native_metrics':r.env.unwrapped.metrics_manager.fail=True
            collect(r,raw,pos,count=1 if fault=='partial' else 24)
            if fault!='partial':
                if fault=='native_returns':r.alg.fail=True
                r.alg.compute_returns(None)
    restored(r)
    assert path.read_bytes()==b''


def test_historical_trace_bounds_are_unchanged_after_long_trace_use(tmp_path):
    from src.tasks.hammer.rl.credit_training_trace import attach_credit_training_trace
    r,_,_=trace_setup()
    with trace_api().attach_credit_training_trace(r,tmp_path/'long'):pass
    for kwargs in ({'max_updates':500},{'max_bytes':160*1024**2}):
        with pytest.raises(ValueError):
            with attach_credit_training_trace(r,tmp_path/'old',**kwargs):pass
    restored(r)
