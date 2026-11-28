"""Behavior checks for matched noise, immutable banks and physical summaries."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch

@pytest.fixture
def e():
    path = Path(__file__).parents[1] / 'scripts/z1_reward_transform_eval.py'
    assert path.is_file(), 'controlled evaluator has not been implemented'
    spec = importlib.util.spec_from_file_location('paired_eval_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_noise_schedule_is_independent_of_unrelated_reset_draws_and_restores_rng(e):
    def rollout(extra):
        env = SimpleNamespace(device='cpu', common_step_counter=2400)
        def compute(update_history=False): return torch.randn(32, 43)
        schedule = e.ScheduledObservations(env, compute, [100, 200, 300])
        rows = []
        for i in range(3):
            env.common_step_counter = 2400 + i
            torch.randn(extra)
            before = torch.get_rng_state().clone()
            rows.append(schedule(update_history=True))
            assert torch.equal(before, torch.get_rng_state())
        return torch.stack(rows)
    assert torch.equal(rollout(1), rollout(183))


def test_noise_schedule_rejects_duplicate_or_skipped_advancing_calls(e):
    env = SimpleNamespace(device='cpu', common_step_counter=0)
    schedule = e.ScheduledObservations(env, lambda **kw: torch.randn(2), [1, 2, 3])
    schedule(update_history=True)
    with pytest.raises(ValueError): schedule(update_history=True)
    env.common_step_counter = 2
    with pytest.raises(ValueError): schedule(update_history=True)


def test_bank_is_immutable_and_checks_all_saved_arrays(e, tmp_path):
    path = tmp_path/'bank.npz'
    arrays = {'qpos':np.zeros((32,7)), 'obs.actor':np.ones((32,43))}
    metadata = {'backend':'cpu', 'noise_seeds':[1,2]}
    e.bind_bank(path, arrays, metadata, create=True)
    original = path.read_bytes()
    e.bind_bank(path, arrays, metadata, create=False)
    with pytest.raises(FileExistsError): e.bind_bank(path, arrays, metadata, create=True)
    changed = {**arrays, 'qpos':arrays['qpos'].copy()}
    changed['qpos'][0,0] = 0.1
    with pytest.raises(ValueError): e.bind_bank(path, changed, metadata, create=False)
    with pytest.raises(ValueError): e.bind_bank(path, arrays, {**metadata,'backend':'cuda'}, create=False)
    assert path.read_bytes() == original


def test_perjoint_excess_uses_strict_limits_and_contiguous_events(e):
    values = np.zeros((6,6)); values[:,0] = [1,2,3,1,4,4]
    result = e.violation_summary(values, np.ones(6), .25)
    assert result['samples_per_joint'] == [4,0,0,0,0,0]
    assert result['events_per_joint'] == [2,0,0,0,0,0]
    assert result['duration_s_per_joint'][0] == 1
    assert result['integrated_excess_per_joint'][0] == 2.25
    assert result['peak_excess_per_joint'][0] == 3
    assert result['sample_fraction_per_joint'][0] == pytest.approx(4/6)


def test_no_contact_has_unknown_contact_windows(e):
    count = 10
    trace = dict(qvel=np.zeros((count,6)),load=np.zeros((count,6)),started=np.zeros(count,dtype=bool),
        force_world=np.ones((count,3)),axis=np.tile([0.,0.,1.],(count,1)),contact=np.ones(count,dtype=bool))
    result = e.summarize_trace(trace,.00025,3.1415,np.ones(6))
    assert result['contact_safety_status'] == 'UNKNOWN_NO_CONTACT'
    assert result['force_windows']['50ms']['complete'] is False
    assert result['force_windows']['50ms']['axial_positive_ns'] is None


def test_force_windows_include_gaps_and_recontact_and_censor_200ms(e):
    count = 204
    trace = dict(qvel=np.zeros((count,6)),load=np.zeros((count,6)),started=np.arange(count)>=4,
        force_world=np.tile([0.,0.,4.],(count,1)),axis=np.tile([0.,0.,1.],(count,1)),contact=np.ones(count,dtype=bool))
    trace['contact'][10:20] = False
    result = e.summarize_trace(trace,.00025,3.1415,np.ones(6))
    w = result['force_windows']['50ms']
    assert w['complete'] and w['axial_positive_ns'] == pytest.approx(.19)
    assert result['force_windows']['200ms']['complete'] is False
    assert result['contact_safety_status'] == 'UNKNOWN_INCOMPLETE_200MS'
    assert result['phases']['precontact']['observed_samples'] == 4
    assert result['phases']['contact_0_50ms']['observed_samples'] == 200


def test_bank_accepts_native_mjlab_tensor_proxy(e):
    import warp as wp
    from mjlab.sim.sim_data import TorchArray
    native = TorchArray(wp.array([[1., 2.]], dtype=float, device='cpu'))
    result = e.cpu_array(native)
    np.testing.assert_array_equal(result,np.array([[1.,2.]],dtype=np.float32))
    native[0,0] = 7.
    assert result[0,0] == 1.


def test_context_aggregation_uses_attempt_and_sample_denominators(e):
    a = e.violation_summary(np.array([[2.]*6,[0.]*6]),np.ones(6),.25)
    b = e.violation_summary(np.zeros((4,6)),np.ones(6),.25)
    rows = [{'phases':{'whole':{'velocity':v,'load':v}}} for v in (a,b)]
    result = e.aggregate_violations(rows)['whole']['velocity']
    assert result['attempts_with_exceedance_per_joint'] == [1]*6
    assert result['attempt_fraction_per_joint'] == [.5]*6
    assert result['sample_fraction_per_joint'] == pytest.approx([1/6]*6)
    assert result['total_integrated_excess_per_joint'] == [.25]*6
