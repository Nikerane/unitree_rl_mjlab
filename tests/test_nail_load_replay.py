"""Replay admission fails closed on ANY change to frozen physics or context."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture
def replay():
    path = Path(__file__).parents[1] / 'scripts/z1_nail_load_replay.py'
    spec = importlib.util.spec_from_file_location('nail_load_replay_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def context(tmp_path):
    arrays = {'data.qpos': np.zeros((2, 3), dtype=np.float32),
              'obs.actor': np.zeros((2, 43), dtype=np.float32),
              'model.jnt_solref': np.full((1, 3, 2), .02, dtype=np.float32),
              'model.jnt_solimp': np.full((1, 3, 5), .9, dtype=np.float32)}
    metadata = {'backend': 'cuda:0', 'noise_seeds': [1, 2], 'source_sha256': {'evaluator': 'frozen'}}
    path = tmp_path / 'bank.npz'
    np.savez(path, __metadata__=np.array(json.dumps(metadata)), **arrays)
    return path, arrays, metadata


def test_legacy_requires_exact_arrays_and_preserves_bank(replay, context):
    path, arrays, metadata = context
    before = path.read_bytes()
    result = replay.compare_bank(path, arrays, metadata, profile='legacy')
    assert result['exact_reset_observations_noise']
    arrays['data.qpos'][0, 1] = .001
    with pytest.raises(ValueError, match='unchanged-physics context differs'):
        replay.compare_bank(path, arrays, metadata, profile='legacy')
    assert path.read_bytes() == before


@pytest.mark.parametrize('field', ['model.jnt_solref', 'model.jnt_solimp', 'obs.actor', 'data.qpos'])
def test_unchanged_physics_rejects_every_changed_field(replay, context, field):
    path, arrays, metadata = context
    arrays[field].flat[0] += .001
    with pytest.raises(ValueError, match='unchanged-physics context differs'):
        replay.compare_bank(path, arrays, metadata)


def test_candidate_profile_is_rejected_even_when_arrays_are_identical(replay, context):
    path, arrays, metadata = context
    with pytest.raises(ValueError, match='requires legacy profile'):
        replay.compare_bank(path, arrays, metadata, profile='candidate')


def test_metadata_contract_cannot_drift(replay, context):
    path, arrays, metadata = context
    with pytest.raises(ValueError, match='metadata/reset/noise/source'):
        replay.compare_bank(path, arrays, {**metadata, 'noise_seeds': [2, 3]})


def test_depth_budget_retains_poststop_force_and_contact_gaps(replay):
    trace = {'contact': np.array([True, True, False, True, True, True]),
             'started': np.array([False, True, True, True, True, True]),
             'force_world': np.tile([0., 0., 10.], (6, 1)),
             'axis': np.tile([0., 0., 1.], (6, 1)),
             'raw_depth': np.array([0., .02, .04, .04, .04, .04])}
    result = replay.depth_budget(trace, .01)
    assert result['j50_complete']
    assert result['j50_ns'] == pytest.approx(.4)
    assert result['j50_above_stop_ns'] == pytest.approx(.3)
    assert result['full_observed_ns'] == pytest.approx(.5)
    assert result['raw_peak_depth_m'] == .04
    trace['started'][:] = False
    assert not replay.depth_budget(trace, .01)['j50_complete']


def test_flattened_tensors_are_detached_copies(replay):
    source = torch.ones(2, 6, requires_grad=True)
    result = replay.flatten_tensors({'signed': {'contact': source}}, 'diag')
    with torch.no_grad():
        source.zero_()
    assert result['diag.signed.contact'].sum() == 12


def test_output_records_are_write_once(replay, tmp_path):
    path = tmp_path / 'receipt.json'
    replay.write_json(path, {'status': 'started'})
    with pytest.raises(FileExistsError):
        replay.write_json(path, {'status': 'overwrite'})


def test_archived_trajectory_parity_accepts_only_additional_diagnostics(replay, tmp_path):
    before, after = tmp_path/'before.npz', tmp_path/'after.npz'
    np.savez(before, qvel=np.zeros((2, 6)), depth=np.zeros(2))
    np.savez(after, qvel=np.zeros((2, 6)), depth=np.zeros(2), diagnostic=np.ones((2, 6)))
    result = replay.compare_archived_trace(before, after)
    assert result['exact_all_archived_fields']
    assert result['compared_fields'] == 2 and result['additional_diagnostic_fields'] == 1
    np.savez(after, qvel=np.zeros((2, 6)), depth=np.array([0., .001]))
    result = replay.compare_archived_trace(before, after)
    assert not result['exact_all_archived_fields']
    assert result['differences'][0]['field'] == 'depth'


def test_archived_trajectory_parity_rejects_missing_or_shortened_trace(replay, tmp_path):
    before, after = tmp_path/'before.npz', tmp_path/'after.npz'
    np.savez(before, qvel=np.zeros((2, 6)), depth=np.zeros(2))
    np.savez(after, depth=np.zeros(1))
    result = replay.compare_archived_trace(before, after)
    assert not result['exact_all_archived_fields']
    assert {x['reason'] for x in result['differences']} == {'missing', 'shape_or_dtype'}


def test_payment_exposure_keeps_terminal_tranche_and_prior_survival(replay):
    def sample(delta, early, reserve, *, active=True, done=False, tick=80):
        return {key:np.array([value]) for key,value in {
            'delta':delta, 'active':active, 'true_done':done, 'tick':tick,
            'ledger.early_paid':early, 'ledger.reserve_paid':reserve,
            'ledger.raw_impulse_payout':early+reserve,
            'ledger.post_cat_impulse_payout':(early+reserve)*(1-delta)}.items()}
    samples=[sample(.2,0,0), sample(.1,2,0,tick=160), sample(0,0,2,done=True,tick=240),
             sample(.5,99,99,active=False,tick=80)]
    result=replay.payment_exposure(samples,.99)['contexts'][0]
    assert result['first_episode_policy_steps']==3
    early,reserve=result['payments']
    assert early['prior_survival']==pytest.approx(.8)
    assert early['early_immediate']==pytest.approx(1.8)
    assert reserve['prior_survival']==pytest.approx(.72)
    assert reserve['true_done']
    assert reserve['impulse_discounted_to_episode_start']==pytest.approx(.99**2*.72*2)
    samples[1]['ledger.post_cat_impulse_payout'][0]=999
    with pytest.raises(ValueError,match='accounting mismatch'):
        replay.payment_exposure(samples,.99)


def test_failure_packet_retains_solver_rows_without_changing_them(replay, tmp_path):
    from types import SimpleNamespace
    import warp as wp
    from tests.test_constraint_load_diagnostic import _warp_row_env
    env = _warp_row_env()
    env.physics_dt, env.step_dt, env.common_step_counter = .00025, .02, 4800
    env._hammer_substep_impulse = SimpleNamespace(_buf=torch.zeros(2, 2, 200),
        _last_off_qfrc=torch.zeros(2, 2), _rolling=torch.zeros(2, 2), _pulse=torch.zeros(2, 2), _i=1)
    env._hammer_first_strike = SimpleNamespace(_substep_count=torch.ones(2, dtype=torch.long))
    before = wp.to_torch(env.sim.wp_data.efc.J).clone()
    replay.preserve_failure_packet(env, tmp_path, AssertionError('strict mismatch'))
    torch.testing.assert_close(wp.to_torch(env.sim.wp_data.efc.J),before,rtol=0,atol=0)
    with np.load(tmp_path/'constraint-failure.npz') as saved:
        assert {'efc_J','efc_force','efc_type','nefc','native_qfrc_constraint',
                'diagnostic_grouped_qfrc','target_hammer_geom_ids'} <= set(saved.files)
    assert json.loads((tmp_path/'constraint-failure.json').read_text())['native_substep_index']==1


def test_new_realization_preserves_failed_archival_parity_and_strict_default(replay):
    import copy
    reference={key:'frozen' for key in replay.REALIZATION_INVARIANTS}
    reference.update(summary={'attempts':32,'native_terminals':32,'unknown_contact_safety':0},
        contexts=[{'context':i,'native_terminal':True,'productive':True,
                   'phases':{'whole':{'load':{'exceeded_per_joint':[False,True]}}}} for i in range(32)])
    current=copy.deepcopy(reference)
    parity={'exact_all_archived_fields':False,'differences':[{'field':'context_00.force_world','reason':'values'}]}
    with pytest.raises(ValueError,match='archived physical trajectory'):
        replay.admit_trajectory(reference,current,parity)
    result=replay.admit_trajectory(reference,current,parity,mode='new_realization')
    assert result['status']=='collected_new_realization'
    assert result['archived_waveform_reproduced'] is False
    assert result['numerical_tolerance_applied'] is False
    assert parity['exact_all_archived_fields'] is False
    current['contexts'][0]['phases']['whole']['load']['exceeded_per_joint'][0]=True
    with pytest.raises(ValueError,match='category'):
        replay.admit_trajectory(reference,current,parity,mode='new_realization')


@pytest.mark.parametrize('mutation',['metadata','completion','shape'])
def test_new_realization_still_rejects_invariant_or_structure_changes(replay,mutation):
    import copy
    reference={key:'frozen' for key in replay.REALIZATION_INVARIANTS}
    reference.update(summary={'attempts':32,'native_terminals':32,'unknown_contact_safety':0},
                     contexts=[{'context':i,'native_terminal':True} for i in range(32)])
    current=copy.deepcopy(reference)
    parity={'exact_all_archived_fields':False,'differences':[{'field':'qvel','reason':'values'}]}
    if mutation=='metadata':current['physical_context_sha256']='changed'
    elif mutation=='completion':current['summary']['native_terminals']=31
    else:parity['differences'][0]['reason']='shape_or_dtype'
    with pytest.raises(ValueError):
        replay.admit_trajectory(reference,current,parity,mode='new_realization')


def test_pair_inventory_uses_live_constraint_contacts_not_sensor_or_padding(replay):
    geom=np.array([[20,10],[10,20],[30,10],[999,999]])
    worlds=np.array([0,0,1,999]);types=np.array([1,2,3,1])
    addresses=np.array([[0,1,-1],[99,-1,-1],[0,0,-1],[999,-1,-1]])
    rows=np.array([[7,7,999],[5,999,999]])
    pairs=replay.active_contact_pairs(nacon=3,geom=geom,world=worlds,
        contact_type=types,addresses=addresses,nefc=np.array([2,1]),row_type=rows)
    assert pairs==[(0,10,20,2),(1,10,30,1)]
    inventory={}
    replay.accumulate_contact_pairs(inventory,pairs,np.array([5,9]),np.array([True,False]),
        {10:'hammer',20:'nail',30:'block'})
    replay.accumulate_contact_pairs(inventory,pairs[:1]*2,np.array([6,10]),np.array([True,False]),
        {10:'hammer',20:'nail',30:'block'})
    pair=inventory[(10,20)]
    assert pair['geom_names']==['hammer','nail']
    assert pair['worlds'][0]==dict(first_tick=5,last_tick=6,active_samples=2,contact_records=3,constraint_rows=6)
    assert (10,30) not in inventory
    with pytest.raises(ValueError,match='count'):
        replay.active_contact_pairs(nacon=5,geom=geom,world=worlds,contact_type=types,
            addresses=addresses,nefc=np.array([2,1]),row_type=rows)
    rows[0,1]=1
    with pytest.raises(ValueError,match='non-contact'):
        replay.active_contact_pairs(nacon=3,geom=geom,world=worlds,contact_type=types,
            addresses=addresses,nefc=np.array([2,1]),row_type=rows)
