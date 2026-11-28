"""Pure factories and runner interception: never construct environments or run training."""
from copy import deepcopy
from dataclasses import asdict
from tests.test_spline_speed_variants import config_value
import importlib
from pathlib import Path
import pytest
import torch
from tests.test_z1_exploration_pilot_training import runner as pilot_runner,live_metadata
from src.tasks.hammer.rl.runner import HammerOnPolicyRunner
from scripts.z1_timing_noise020.admission import expected_cells


def api(family):
    name='scripts.z1_'+family+'_training021'
    assert importlib.util.find_spec(name),family+' adapter missing'
    return importlib.import_module(name)


@pytest.fixture(autouse=True)
def forbid_execution(monkeypatch):
    def forbidden(*a,**k):raise AssertionError('real environment/load forbidden')
    monkeypatch.setattr(torch,'load',forbidden)
    from mjlab.envs import ManagerBasedRlEnv
    monkeypatch.setattr(ManagerBasedRlEnv,'__init__',forbidden)


@pytest.mark.parametrize('family,start,n',[('critic_noise',12,12),('split_credit',24,6)])
def test_exact_cells_factories_and_unchanged_algorithm_and_plant(family,start,n):
    m=api(family)
    from scripts import z1_exploration_pilot_training as old
    for i in range(n):
        cell=m.cell_for_index(i);assert cell==expected_cells()[start+i]['training_cell']
        task,cfg=m.build_train_config(i)
        oldtask,reference=old.build_pilot_train_config(i%2,credit_deadline_ms=100 if family=='critic_noise' else 50,critic_mode=cell['critic_mode'])
        want=asdict(reference);want['env']['seed']=want['agent']['seed']=cell['seed'];want['agent']['max_iterations']=500
        got=asdict(cfg)
        if family=='split_credit':
            from src.tasks.hammer.mdp.spline_split_credit import SplitSplineStrikeReward
            term=got['env']['rewards']['accepted_spline_strike'];assert term['func'] is SplitSplineStrikeReward
            assert term['params']['early_fraction']==.5
            got['env']['rewards']['accepted_spline_strike']=want['env']['rewards']['accepted_spline_strike']
            assert task!=oldtask
        else:assert task==oldtask
        assert config_value(got)==config_value(want)
    for bad in (True,-1,n,'0',0.,None):
        with pytest.raises(ValueError):m.cell_for_index(bad)


def critic_runner(index):
    cell=api('critic_noise').cell_for_index(index)
    r=pilot_runner(index%2,cell['critic_mode']);r.cfg.update(seed=cell['seed'],resume=False)
    e=r.env.unwrapped;e.cfg.seed=cell['seed']
    e.cfg.rewards['accepted_spline_strike'].params['credit_deadline_ms']=100
    e.reward_manager.get_term_cfg('accepted_spline_strike').params['credit_deadline_ms']=100
    e._spline_deadline_credit.credit_deadline_ms=100
    if cell["critic_mode"]=="event":
        from src.tasks.hammer.mdp.spline_credit_deadline import CREDIT_EVENT_FIELDS
        for field in CREDIT_EVENT_FIELDS:e.cfg.observations["critic"].terms[field].params["credit_deadline_ms"]=100
    return r


def test_critic_gate_current_event_shared43_and_zero_extra_columns(monkeypatch,live_metadata):
    m=api('critic_noise');rows=[]
    monkeypatch.setattr(HammerOnPolicyRunner,'learn',lambda *a:None)
    def forbidden(*a,**k):raise AssertionError('extra forward/getter')
    for i in range(12):
        r=critic_runner(i);r.env.get_observations=forbidden
        monkeypatch.setattr(r.alg.actor,'forward',forbidden);monkeypatch.setattr(r.alg.critic,'forward',forbidden)
        with m.matched_initial_state_gate(i,None,enable_trace=False,reference_initial_state=rows[i//4*4] if i%4 else None) as evidence:
            HammerOnPolicyRunner.learn(r,500)
        rows.append(evidence[0]);assert evidence[0]['critic_width']==(47 if i%4>=2 else 43)
        if i%4:
            assert all(rows[-1]['hashes'][k]==rows[i//4*4]['hashes'][k] for k in m.COMMON_INITIAL_HASHES)
        if i%4>=2:
            first=next(x for x in r.alg.critic.mlp if isinstance(x,torch.nn.Linear))
            assert torch.count_nonzero(first.weight[:,43:])==0


@pytest.mark.parametrize('family',['critic_noise','split_credit'])
def test_checkpoint_six_clocks_and_once_duplicate_and_restoration(monkeypatch,tmp_path,family):
    m=api(family)
    if family=='critic_noise':r=critic_runner(0)
    else:r=split_runner(0)
    monkeypatch.setattr(m,'_live_recipe',lambda r,c:{'test':'strict recipe tested separately'})
    def save(r,path,infos):Path(path).write_bytes(str(r.current_learning_iteration).encode())
    monkeypatch.setattr(HammerOnPolicyRunner,'save',save);(tmp_path/'train').mkdir()
    with m.selected_checkpoint_saves(0,tmp_path) as rows:
        for label in (0,1,24,49,99,249,499,499):
            r.current_learning_iteration=label;r.env.unwrapped.common_step_counter=(label+1)*24
            HammerOnPolicyRunner.save(r,tmp_path/'train'/f'model_{label}.pt')
    assert len(rows)==7 and rows[-1]['deduplicated_final_save']
    assert [x['common_step_counter'] for x in rows]==[24,600,1200,2400,6000,12000,12000]
    assert HammerOnPolicyRunner.save is save


def split_runner(index):
    from tests.test_split_credit_contract021 import convert_env
    cell=api('split_credit').cell_for_index(index);r=pilot_runner(index%2)
    r.cfg.update(seed=cell['seed'],resume=False);r.env.unwrapped.cfg.seed=cell['seed']
    convert_env(r.env.unwrapped,cell['setting'])
    return r


def test_split_initial_matches_same_setting_A50_full_model_rng_observations(monkeypatch):
    from tests.test_timing_noise_training020 import runner as timing_runner
    from scripts import z1_timing_noise_training020 as timing
    from src.tasks.hammer.rl import impact_speed_contract as contract
    from src.tasks.hammer.rl.spline_exploration_pilot_contract import pilot_metadata
    from src.tasks.hammer.rl.spline_split_credit_contract import split_metadata
    def metadata(env,clip):
        marker=split_metadata(env)
        return {'spline_split_credit':marker} if marker else {'spline_exploration_pilot':pilot_metadata(env)}
    monkeypatch.setattr(contract,'build_impact_speed_metadata',metadata)
    monkeypatch.setattr(HammerOnPolicyRunner,'learn',lambda *a:None)
    m=api('split_credit')
    for i in range(6):
        ai=i//2*4+i%2
        with timing.matched_initial_state_gate(ai,None,enable_trace=False) as arows:
            HammerOnPolicyRunner.learn(timing_runner(ai),500)
        r=split_runner(i)
        def forbidden(*a,**k):raise AssertionError('extra forward/getter')
        r.env.get_observations=r.env.unwrapped.get_observations=forbidden
        monkeypatch.setattr(r.alg.actor,'forward',forbidden);monkeypatch.setattr(r.alg.critic,'forward',forbidden)
        with m.matched_initial_state_gate(i,None,enable_trace=False,reference_initial_state=arows[0]) as brows:
            HammerOnPolicyRunner.learn(r,500)
        assert brows[0]['hashes']==arows[0]['hashes']
        assert brows[0]['initial_std']==arows[0]['initial_std']
        assert brows[0]['initial_observations']==arows[0]['initial_observations']
        wrong=deepcopy(arows[0]);wrong['cell']['setting']='vic_position_low' if i%2==0 else 'vic_baseline'
        with pytest.raises(ValueError):
            with m.matched_initial_state_gate(i,None,enable_trace=False,reference_initial_state=wrong):
                HammerOnPolicyRunner.learn(split_runner(i),500)
