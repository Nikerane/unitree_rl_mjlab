"""The new factorial is explicit and cannot weaken historical profile guards."""
from copy import deepcopy
import importlib
from pathlib import Path
import pytest


def api():
    path=Path(__file__).parents[1]/'src/tasks/hammer/rl/safety_factorial_campaign.py'
    assert path.is_file(), 'safety factorial profile is not implemented'
    return importlib.import_module('src.tasks.hammer.rl.safety_factorial_campaign')


def test_exact_six_cells_and_eighteen_fresh_seed_bindings():
    m=api()
    expected={'A':(.5,.2,1.,'variable'),'B':(.5,.5,1.,'variable'),
              'C':(.25,.2,1.,'variable'),'D':(.25,.5,1.,'variable'),
              'E':(.5,.5,1.,'fixed'),'F':(.5,.5,0.,'variable')}
    for cell,values in expected.items():
        marker=m.identity(cell)
        assert tuple(marker[key] for key in ('early_fraction','load_max_p','progress_weight','gain_mode'))==values
        assert marker['velocity_max_p']==.5 and marker['actor_columns']==[31,32,33]
        assert marker['critic_width']==47 and marker['updates']==200
        assert marker['load_caps_nms']==[.369,.246,.738,.369,.246,.0164]
    rows=[m.cell_for_index(i) for i in range(18)]
    assert [(r['cell_id'],r['seed']) for r in rows]==[(c,s) for c in expected for s in (2026110201,2026110202,2026110203)]
    for bad in ('G',None,False):
        with pytest.raises(ValueError):m.identity(bad)
    changed=m.identity('B');changed['load_max_p']=.75
    with pytest.raises(ValueError):m.validate_identity(changed)
    changed=m.identity('B');changed['progress_weight']=True
    with pytest.raises(ValueError):m.validate_identity(changed)


@pytest.mark.parametrize('cell',tuple('ABCDEF'))
def test_new_config_has_exact_scoped_reward_pressure_and_gain_changes(cell):
    from scripts.z1_reward_transform import build_config
    m=api();_,cfg=build_config(1,'preserve_negative',reference_id='U22',split_impulse_setting='S05')
    # configure accepts a pristine independent U22 recipe, never a preclaimed split.
    from scripts.z1_exploration038 import build_train_config
    _,cfg=build_train_config(1,reference_id='U22')
    m.configure(cfg.env,cell)
    marker=m.configured(cfg.env)
    assert marker==m.identity(cell)
    assert getattr(cfg.env,'split_impulse_campaign',None) is None
    assert cfg.env.metrics['cat_soft'].params['imp_max_p']==marker['load_max_p']
    assert 'velocity_pressure' not in cfg.env.metrics['cat_soft'].params
    assert cfg.env.rewards['spline_progress'].weight==marker['progress_weight']
    assert cfg.env.rewards['delivered_impulse'].weight==1.
    assert cfg.env.rewards['delivered_impulse'].params['early_fraction']==marker['early_fraction']
    # Unused gain outputs must not enter reward/history even in fixed mode.
    assert cfg.env.rewards['action_rate'].params['action_name']=='joint_position'
    for group in ('actor','critic'):
        assert cfg.env.observations[group].terms['actions'].params['action_name']=='joint_position'
    changed=deepcopy(cfg.env);changed.metrics['cat_soft'].params['imp_limit'][1]+=.001
    with pytest.raises(ValueError):m.configured(changed)
    changed=deepcopy(cfg.env);changed.rewards['spline_progress'].weight=.5
    with pytest.raises(ValueError):m.configured(changed)


def test_historical_split_identity_and_configuration_remain_unchanged():
    from scripts.z1_reward_transform import build_config
    from src.tasks.hammer.rl import split_impulse_campaign as old
    m=api();_,cfg=build_config(1,'preserve_negative',reference_id='U22',split_impulse_setting='S05')
    assert m.configured(cfg.env) is None
    assert old.configured(cfg.env)==old.identity('S05')
    assert cfg.env.metrics['cat_soft'].params['imp_max_p']==.2
    with pytest.raises(ValueError):m.configure(cfg.env,'B')


def test_initialization_only_normalizes_declared_treatments_and_preserves_hashes(tmp_path):
    import json
    from tests.test_split_impulse_campaign import full_metadata
    m=api()
    def initial(cell):
        marker=m.identity(cell);contract=full_metadata('S05' if marker['early_fraction']==.5 else 'S06')
        contract.pop('split_impulse_campaign');contract[m.MARKER]=marker
        contract['spline_exploration038']=m.exploration_identity(cell)
        contract['reward_profile']['terms']['speed_goal']['impl']='src.tasks.hammer.rl.safety_factorial_campaign.FactorialSpeedCost'
        for n,w in m.weights(marker).items():contract['reward_profile']['terms'][n]['weight']=w
        contract['safety']={'cat_soft':dict(use_vel=True,use_impulse=True,imp_limit=m.CAPS,
            imp_max_p=marker['load_max_p'],imp_seed=.001,limit=3.1415,max_p=.5,min_p=0.,tau=.95,vel_detection='substep')}
        return dict(contract=contract,cell=dict(m.cell_for_index(m.CELLS.index(cell)*3+1),updates=1,scope='smoke'),
                    hashes=dict(actor='same',critic='same',physical='same',rng='same'),
                    exploration_diagnostics=dict(fixed_nominal=cell=='E',mode='independent'))
    expected=initial('B')
    for cell in m.CELLS:
        value=initial(cell)
        assert m.normalized_initial(value)==expected
        value['cell'].update(updates=200,scope='safety_factorial')
        a,b=tmp_path/'actual.json',tmp_path/'reference.json'
        a.write_text(json.dumps(value));b.write_text(json.dumps(expected))
        assert m.verify_initialization(a,b)
        value['hashes']['actor']='drift';a.write_text(json.dumps(value))
        with pytest.raises(ValueError):m.verify_initialization(a,b)


def test_historical_live_guard_still_rejects_new_pressure_without_marker():
    from tests.test_split_impulse_campaign import split_env
    from src.tasks.hammer.rl.spline_split_event036_contract import validate_native_constraints
    env=split_env('S05')
    env.cfg.metrics['cat_soft'].params['imp_max_p']=.5
    env.metrics_manager.cfg['cat_soft'].params['imp_max_p']=.5
    env.metrics_manager.cfg['cat_soft'].func._imp_max_p=.5
    with pytest.raises(ValueError):validate_native_constraints(env)
