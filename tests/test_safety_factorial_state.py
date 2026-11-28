"""Ordinary CaT learning state must survive checkpoints without a schedule."""
from copy import deepcopy
import importlib
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from src.tasks.hammer.cat.constraint_manager import CaT


def api():
    path=Path(__file__).parents[1]/'src/tasks/hammer/rl/safety_factorial_state.py'
    assert path.is_file(), 'ordinary factorial CaT state is not implemented'
    return importlib.import_module('src.tasks.hammer.rl.safety_factorial_state')


def hook():
    c=CaT(tau=.95,min_p=0.)
    c.running_maxes['joint_velocity_excess']=torch.arange(1.,7.).reshape(1,6)
    return SimpleNamespace(_cat=c,_imp_cmax=torch.full((1,6),.0002),
        _imp_seeded=torch.ones(1,6,dtype=torch.bool),_imp_seed=.001,
        _imp_limit=torch.tensor([.369,.246,.738,.369,.246,.0164]),
        _max_p=.5,_imp_max_p=.5,_limit=3.1415,_use_vel=True,_use_impulse=True,
        _vel_detection='substep',_velocity_pressure=None,device='cpu')


JOINTS=['joint'+str(i) for i in range(1,7)]


def test_raw_subfloor_impulse_ema_and_next_velocity_delta_roundtrip():
    from src.tasks.hammer.rl.safety_factorial_campaign import identity
    m=api();a=hook();state=m.export_state(a,identity('B'),JOINTS,24)
    b=hook();b._cat.running_maxes['joint_velocity_excess'].fill_(100.)
    b._imp_cmax.fill_(1.)
    m.restore_state(b,state,identity('B'),JOINTS,24)
    assert torch.equal(a._imp_cmax,b._imp_cmax)
    assert bool((b._imp_cmax<.001).all()) and b._velocity_pressure is None
    c=torch.tensor([[.3,.7,.1,.5,.9,.2]])
    a._cat.add('joint_velocity_excess',c,.5);b._cat.add('joint_velocity_excess',c,.5)
    assert torch.equal(a._cat.get_probs(),b._cat.get_probs())
    b._imp_cmax[0,0]=8.
    assert float(state['impulse_cmax'][0,0])==pytest.approx(.0002)


@pytest.mark.parametrize('mutation',('missing','profile','joints','dtype','shape','seed_dtype','seed_value','counter','counter_type','nan'))
def test_invalid_state_rejected_before_any_live_mutation(mutation):
    from src.tasks.hammer.rl.safety_factorial_campaign import identity
    m=api();h=hook();state=m.export_state(h,identity('B'),JOINTS,24)
    if mutation=='missing':state=None
    elif mutation=='profile':state['profile']['cell_id']='A'
    elif mutation=='joints':state['joint_names'].reverse()
    elif mutation=='dtype':state['impulse_cmax']=state['impulse_cmax'].double()
    elif mutation=='shape':state['impulse_cmax']=torch.ones(6)
    elif mutation=='seed_dtype':state['impulse_seeded']=state['impulse_seeded'].float()
    elif mutation=='seed_value':state['impulse_seeded'][0,0]=False
    elif mutation=='counter':state['common_step_counter']=25
    elif mutation=='counter_type':state['common_step_counter']=24.
    else:state['impulse_cmax'][0,0]=float('nan')
    before=deepcopy(h.__dict__)
    with pytest.raises(ValueError):m.restore_state(h,state,identity('B'),JOINTS,24)
    assert torch.equal(h._imp_cmax,before['_imp_cmax'])
    assert torch.equal(h._cat.running_maxes['joint_velocity_excess'],before['_cat'].running_maxes['joint_velocity_excess'])


def test_checkpoint_state_rejects_pressure_schedule_and_accepts_pristine_initial():
    from src.tasks.hammer.rl.safety_factorial_campaign import identity
    m=api();h=hook();h._velocity_pressure=object()
    with pytest.raises(ValueError):m.export_state(h,identity('B'),JOINTS,24)
    h._velocity_pressure=None;h._cat.running_maxes.clear();h._imp_cmax.fill_(.001);h._imp_seeded.zero_()
    state=m.export_state(h,identity('B'),JOINTS,0)
    m.restore_state(h,state,identity('B'),JOINTS,0)
    assert h._cat.running_maxes=={}


def test_state_binds_actual_normalizer_implementation_source():
    from src.tasks.hammer.rl.safety_factorial_campaign import identity
    m=api();h=hook();state=m.export_state(h,identity('B'),JOINTS,24)
    assert set(state['source_sha256'])=={'hook.py','constraint_manager.py','safety_factorial_state.py'}
    state['source_sha256']['hook.py']='0'*64
    with pytest.raises(ValueError):m.restore_state(h,state,identity('B'),JOINTS,24)


def test_actual_impulse_hook_next_update_matches_seeded_and_unseeded_columns():
    from src.tasks.hammer.rl.safety_factorial_campaign import identity,CAPS
    from tests.test_cat_soft_hook import _ihook,_env,ACTIVE
    m=api();env=_env(torch.zeros(2,6),torch.zeros(2,len(ACTIVE)),
        impulse=torch.tensor(CAPS)[None,:]+torch.tensor([[.0001,.002,0.,0.,.005,.1]]))
    env.device='cpu'
    a=_ihook(imp_max_p=.5,imp_seed=.001,imp_limit=torch.tensor(CAPS),use_vel=True,vel_detection='substep')
    b=_ihook(imp_max_p=.5,imp_seed=.001,imp_limit=torch.tensor(CAPS),use_vel=True,vel_detection='substep')
    for h in (a,b):h._env=env;h._cat.running_maxes['joint_velocity_excess']=torch.ones(1,6)
    a._imp_seeded[0,0]=True;a._imp_cmax[0,0]=.0002
    state=m.export_state(a,identity('B'),JOINTS,24)
    m.restore_state(b,state,identity('B'),JOINTS,24)
    a._add_impulse_constraint(env);b._add_impulse_constraint(env)
    assert torch.equal(a._imp_cmax,b._imp_cmax)
    assert torch.equal(a._imp_seeded,b._imp_seeded)
    assert torch.equal(a._cat.probs['joint_impulse_excess'],b._cat.probs['joint_impulse_excess'])
    assert a._imp_cmax[0,0]<.001 and a._imp_seeded[0,1]


@pytest.mark.parametrize('mode',('restored','fresh'))
def test_load_validates_before_models_and_declares_fresh_or_restored(mode,tmp_path):
    from src.tasks.hammer.rl.safety_factorial_campaign import identity
    m=api();source=hook();saved=m.export_state(source,identity('B'),JOINTS,24)
    path=tmp_path/'model_0.pt'
    payload=dict(iter=0,infos=dict(env_state={'common_step_counter':24},ordinary_cat_state=saved,
        safety_factorial=identity('B'),impact_speed_contract={'safety_factorial':identity('B')}))
    torch.save(payload,path)
    live=hook();live._cat.running_maxes.clear();live._imp_cmax.fill_(.001);live._imp_seeded.zero_()
    live._robot_cfg=SimpleNamespace(joint_ids=list(range(6)))
    env=SimpleNamespace(common_step_counter=0,metrics_manager=SimpleNamespace(cfg={'cat_soft':SimpleNamespace(func=live)}),scene={'robot':SimpleNamespace(joint_names=JOINTS)})
    mutations=[]
    def load(*args):mutations.append('models');env.common_step_counter=24;return payload['infos']
    runner=SimpleNamespace(env=SimpleNamespace(unwrapped=env),load=load,save=lambda *args:None)
    with m.checkpoint_state(runner,'B',evaluation_mode=mode):
        runner.load(path,{'actor':True})
    assert mutations==['models']
    assert runner.safety_factorial_state_evidence['restored_exact']==(mode=='restored')
    assert bool(live._imp_seeded.any())==(mode=='restored')
    env.common_step_counter=0;mutations.clear();payload['infos']['ordinary_cat_state']=None;torch.save(payload,path)
    with m.checkpoint_state(runner,'B',evaluation_mode=mode):
        with pytest.raises(ValueError):runner.load(path,{'actor':True})
    assert mutations==[]
