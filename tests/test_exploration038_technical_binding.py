"""A technical receipt cannot stand in for actual optimizer-update evidence."""
from copy import deepcopy
import json

import pytest


@pytest.mark.parametrize('fault', [
    'missing_proof', 'unchanged_actor', 'unchanged_critic', 'wrong_initial',
    'stale_saved', 'wrong_steps', 'empty_steps', 'boolean_steps',
])
def test_technical_checkpoint_binding_rejects_incomplete_update_evidence(tmp_path, fault):
    from tests.test_exploration038_entry_eval import evaluator, entry, policy
    m = evaluator()
    row = policy(0, 0, technical=True)
    before = dict(actor='a'*64, critic='b'*64)
    after = dict(actor='c'*64, critic='d'*64)
    initial = dict(schema='z1_exploration038_initial_v1', cell=row['training_cell'],
        phase='BEFORE_UPDATE_0_AND_FIRST_ROLLOUT', actual_counter=0, critic_width=47,
        model_initialization_seed=2026110201, collection_seed=2026110201,
        hashes={name:'e'*64 for name in ('actor','critic',*entry().COMMON_INITIAL_HASHES)},
        initial_observations=dict(actor_shape=[1024,43], critic_shape=[1024,47],
            actor_sha256='f'*64, critic_sha256='0'*64, critic_shared43_sha256='1'*64),
        initial_std=[.3]*12+[1.], exploration_diagnostics=dict(mode='independent',fixed_nominal=False),
        initial_trainable_parameter_hashes=before, contract=row['impact_speed_contract'])
    initial_path = tmp_path/'initial-state.json'
    initial_path.write_text(json.dumps(initial))
    checkpoint = tmp_path/'train/model_0.pt'
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b'CPU receipt fixture; not a physical-policy evaluation')
    proof = dict(schema='z1_exploration038_optimizer_update_proof_v1',
        initial_trainable_parameter_hashes=before, post_trainable_parameter_hashes=after,
        saved_trainable_parameter_hashes=after, trainable_parameters_changed=dict(actor=True,critic=True),
        expected_optimizer_steps=20, live_optimizer_steps=[20,20], saved_optimizer_steps=[20,20])
    receipt = dict(schema='z1_exploration038_technical_result_v1', status='PASS_UPDATE_SAVE_FULL_RELOAD_ONLY',
        cell=row['training_cell'], completed_updates=1, checkpoint_label=0,
        common_step_counter=24, checkpoint_sha256=m._sha(checkpoint), optimizer_update_proof=proof)
    receipt_path = tmp_path/'technical-result.json'
    receipt_path.write_text(json.dumps(receipt))
    record = lambda: m.record_for_checkpoint(0,checkpoint,initial_path,technical=True,study='exploration038')
    assert record()['checkpoint_label'] == 0
    bad = deepcopy(receipt)
    if fault == 'missing_proof':
        bad.pop('optimizer_update_proof')
    else:
        p = bad['optimizer_update_proof']
        if fault.startswith('unchanged_'):
            name = fault.split('_')[1]
            p['trainable_parameters_changed'][name] = False
            p['post_trainable_parameter_hashes'][name] = before[name]
            p['saved_trainable_parameter_hashes'][name] = before[name]
        elif fault == 'wrong_initial':
            p['initial_trainable_parameter_hashes']['actor'] = '2'*64
        elif fault == 'stale_saved':
            p['saved_trainable_parameter_hashes']['critic'] = before['critic']
        elif fault == 'wrong_steps':
            p.update(expected_optimizer_steps=1,live_optimizer_steps=[1,1],saved_optimizer_steps=[1,1])
        elif fault == 'empty_steps':
            p.update(live_optimizer_steps=[],saved_optimizer_steps=[])
        else:
            p.update(live_optimizer_steps=[True,True],saved_optimizer_steps=[True,True])
    receipt_path.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match='optimizer|trainable|update'):
        record()
