from pathlib import Path
import json
from types import SimpleNamespace
import pytest

from scripts.z1_b_sampled_recovery import diagnostic_identity, validate_inputs


def test_identity_only_three_full_sampled_b200_seeds():
    for i in range(3):
        value = diagnostic_identity(i)
        assert value['setting'] == 'B'
        assert value['action_mode'] == 'full'
        assert value['horizon_s'] == .5
        assert value['reward_deadlines_s'] == [.05, .2]
        assert value['model_changes'] == []
        assert value['cat_normalizers'] == 'restored'
        assert value['training_seed'] == 2026110201 + i
    for invalid in (-1, 3, True, .0):
        with pytest.raises(ValueError):
            diagnostic_identity(invalid)


def test_mean500_identity_preserves_horizon_reward_physics_and_full_default():
    for i in range(3):
        full=diagnostic_identity(i)
        mean=diagnostic_identity(i,'mean')
        assert full==diagnostic_identity(i,'full')
        assert mean['action_mode']=='mean'
        assert mean['protocol']=='B_mean500_restored_v1'
        changed={k for k in full if full[k]!=mean[k]}
        assert changed=={'schema','protocol','action_mode','horizon_implementation'}
    with pytest.raises(ValueError):diagnostic_identity(0,'half_position')


def test_input_gate_requires_exact_b_checkpoint_and_bank(tmp_path):
    from scripts.z1_nail_load_replay import digest
    from src.tasks.hammer.rl.safety_factorial_campaign import identity
    checkpoint, bank, physics = [tmp_path / name for name in ('model_199.pt', 'bank.npz', 'physics.npz')]
    for path in (checkpoint, bank, physics): path.write_bytes(path.name.encode())
    reference = dict(checkpoint_sha256=digest(checkpoint),bank_sha256=digest(bank),
        completed_updates=200,safety_factorial=identity('B'),physics_trace=str(physics),
        physics_trace_sha256=digest(physics),ordinary_cat_state={'mode':'restored','restored_exact':True})
    args = SimpleNamespace(checkpoint_sha256=digest(checkpoint),bank_sha256=digest(bank))
    validate_inputs(args, checkpoint, bank, reference)
    reference['ordinary_cat_state']['mode'] = 'fresh'
    with pytest.raises(ValueError): validate_inputs(args, checkpoint, bank, reference)
    reference['ordinary_cat_state']['mode'] = 'restored'
    reference['ordinary_cat_state']['restored_exact'] = False
    with pytest.raises(ValueError): validate_inputs(args, checkpoint, bank, reference)
    reference['ordinary_cat_state']['restored_exact'] = True
    reference['safety_factorial'] = identity('D')
    with pytest.raises(ValueError): validate_inputs(args, checkpoint, bank, reference)
    reference['safety_factorial'] = identity('B')
    physics.write_bytes(b'changed')
    with pytest.raises(ValueError): validate_inputs(args, checkpoint, bank, reference)
