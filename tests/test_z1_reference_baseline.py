"""The reference comparator must execute a declared schedule, never edit state."""
import importlib.util
import hashlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def baseline():
    path = Path(__file__).parents[1] / 'scripts/z1_reference_baseline.py'
    assert path.is_file(), 'reference baseline implementation is missing'
    spec = importlib.util.spec_from_file_location('reference_baseline_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def geometry():
    points = np.array([[0., 0., .2], [.05, 0., .25], [.1, 0., .1]])
    joints = np.arange(18).reshape(3, 6) * .01
    return points, joints


def test_slow_is_exact_time_scaling_of_same_path_and_qdot(baseline, geometry):
    points, joints = geometry
    nominal = baseline.ReferenceTape(points, joints, time_scale=1.)
    slow = baseline.ReferenceTape(points, joints, time_scale=2.)
    times = np.linspace(0, .54, 1001)
    a, b = nominal.sample(times), slow.sample(2 * times)
    for field in ('distance_m', 'head_m', 'q_rad'):
        np.testing.assert_array_equal(a[field], b[field])
    np.testing.assert_array_equal(a['qdot_rad_s'], 2 * b['qdot_rad_s'])
    np.testing.assert_array_equal(a['arc_speed_m_s'], 2 * b['arc_speed_m_s'])
    assert np.all(np.diff(a['distance_m']) >= 0)
    assert nominal.duration_s == .54 and slow.duration_s == 1.08


def test_initial_target_endpoint_and_declared_derivative_jump(baseline, geometry):
    points, joints = geometry
    tape = baseline.ReferenceTape(points, joints)
    sample = tape.sample(np.array([0., .02, .54 - 1e-8, .54, 3.]))
    np.testing.assert_array_equal(sample['q_rad'][0], joints[0])
    np.testing.assert_array_equal(sample['q_rad'][3:], np.repeat(joints[-1:], 2, axis=0))
    np.testing.assert_array_equal(sample['endpoint_hold'], [False, False, False, True, True])
    assert sample['arc_speed_m_s'][2] == pytest.approx(1.1, abs=1e-6)
    np.testing.assert_array_equal(sample['qdot_rad_s'][[0, 3, 4]], 0.)
    assert sample['distance_m'][1] > 0


def test_qdot_is_timed_joint_derivative_away_from_knots(baseline, geometry):
    tape = baseline.ReferenceTape(*geometry)
    times, eps = np.array([.1, .3, .4]), 1e-7
    delta = (tape.sample(times + eps)['q_rad'] - tape.sample(times - eps)['q_rad']) / (2 * eps)
    np.testing.assert_allclose(tape.sample(times)['qdot_rad_s'], delta, rtol=1e-6)


def test_inverse_map_preserves_requested_q_and_nominal_gain_channels(baseline):
    q = np.arange(12).reshape(2, 6) * .02
    offset, scale = np.arange(6) * .01, np.ones(6) * .5
    raw = baseline.inverse_position_action(q, offset, scale, np.tile([-1., 1.], (6, 1)))
    np.testing.assert_allclose(raw[:, :6] * scale + offset, q)
    np.testing.assert_array_equal(raw[:, 6:], 0.)
    assert raw.shape == (2, 13)


@pytest.mark.parametrize('q,clip', [(np.ones((1, 6)) * 1.01, (-2., 2.)),
                                   (np.ones((1, 6)) * .6, (-.5, .5))])
def test_inverse_map_refuses_clipping(baseline, q, clip):
    with pytest.raises(ValueError, match='clip|bound'):
        baseline.inverse_position_action(q, np.zeros(6), np.ones(6), np.tile(clip, (6, 1)))


def test_witness_binding_rejects_geometry_reset_and_hash_drift(baseline, geometry, tmp_path):
    points, joints = geometry
    path = tmp_path / 'witness.npz'
    np.savez(path, demo22_points=points, demo22_current_commands_q=joints,
             demo22_source_frames=np.arange(3), demo22_current_commands_error_m=np.zeros(3),
             demo22_current_commands_dense_segment_error_m=np.zeros(2))
    spec = dict(points_m=points.tolist(), start_q_rad=joints[0].tolist(), source_frames=[0, 1, 2])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    tape, identity = baseline.load_witness(path, digest, spec)
    assert identity['witness_sha256'] == digest
    np.testing.assert_array_equal(tape.points, points)
    for bad_spec in ({**spec, 'start_q_rad': [2.] * 6},
                     {**spec, 'points_m': (points + .001).tolist()},
                     {**spec, 'source_frames': [1, 2, 3]}):
        with pytest.raises(ValueError, match='witness'):
            baseline.load_witness(path, digest, bad_spec)
    with pytest.raises(ValueError, match='SHA'):
        baseline.load_witness(path, '0' * 64, spec)


def test_nonmonotone_clock_and_degenerate_geometry_rejected(baseline, geometry):
    points, joints = geometry
    with pytest.raises(ValueError, match='monotone'):
        baseline.ReferenceTape(points * .01, joints)
    with pytest.raises(ValueError, match='distinct'):
        baseline.ReferenceTape(np.zeros_like(points), joints)
    with pytest.raises(ValueError, match='time_scale'):
        baseline.ReferenceTape(points, joints, time_scale=1.5)


def test_hold_summary_does_not_invent_completed_endpoint_or_contact(baseline):
    n = 3
    trace = dict(reference_endpoint_hold=np.zeros(n, dtype=bool),
                 contact=np.zeros(n, dtype=bool), force_world=np.zeros((n, 3)),
                 axis=np.tile([0, 0, -1], (n, 1)), qvel=np.zeros((n, 6)), load=np.zeros((n, 6)))
    result = baseline.hold_summary(trace, .00025, .54, 3.1415, np.ones(6))
    assert not result['commanded_endpoint_applied']
    assert not result['continuous_schedule_endpoint_observed']
    assert result['endpoint_hold_samples'] == 0
    assert result['endpoint_hold_axial_impulse_ns'] == 0
    assert result['contact_force_safety_status'] == 'UNSPECIFIED_THRESHOLD'


def test_scripted_runner_never_calls_actor_and_restores_factory_on_failure(baseline):
    from types import SimpleNamespace
    seen = []

    class Base:
        def get_inference_policy(self, **kwargs):
            seen.append('eval_mode')
            return lambda obs: (_ for _ in ()).throw(AssertionError('actor was called'))

    original = lambda task: Base
    registry = SimpleNamespace(load_runner_cls=original)
    scripted = lambda obs: 'scripted_command'
    with pytest.raises(RuntimeError, match='deliberate'):
        with baseline.scripted_runner(registry, scripted):
            runner = registry.load_runner_cls('frozen-task')()
            assert runner.get_inference_policy(device='cpu')({}) == 'scripted_command'
            with pytest.raises(RuntimeError, match='training'):
                runner.learn(1)
            raise RuntimeError('deliberate')
    assert registry.load_runner_cls is original
    assert seen == ['eval_mode']


def test_fk_preflight_uses_private_data_and_rejects_wrong_geometry(baseline):
    import mujoco
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body>
      <joint type="slide" axis="1 0 0"/><geom type="sphere" size=".01" mass="1"/>
      <site name="head"/>
    </body></worldbody></mujoco>''')
    live = mujoco.MjData(model)
    live.qpos[:] = .123
    before = live.qpos.copy()
    fk = baseline.scratch_fk(model, live.qpos, [0], 0, np.array([[0.], [.2]]))
    np.testing.assert_array_equal(live.qpos, before)
    np.testing.assert_allclose(fk, [[0., 0., 0.], [.2, 0., 0.]])
    with pytest.raises(ValueError, match='realization'):
        baseline.check_realization(fk, np.zeros_like(fk), tolerance_m=.001)


def test_hold_metrics_include_all_recorded_hold_force_and_joint_excess(baseline):
    n = 4
    trace = dict(reference_endpoint_hold=np.array([False, False, True, True]),
                 contact=np.ones(n, dtype=bool), force_world=np.tile([0, 0, -10.], (n, 1)),
                 axis=np.tile([0, 0, -1], (n, 1)), qvel=np.ones((n, 6)) * 4.,
                 load=np.ones((n, 6)) * 2.)
    result = baseline.hold_summary(trace, .01, .03, 3., np.ones(6))
    assert result['commanded_endpoint_applied']
    assert result['continuous_schedule_endpoint_observed']
    assert result['endpoint_hold_axial_impulse_ns'] == pytest.approx(.2)
    assert result['endpoint_hold_load']['duration_s_per_joint'] == [.02] * 6


def test_native_seam_uses_previous_site_time_current_q_time_and_held_command(baseline):
    import torch
    time = torch.arange(162) * .00025
    q = time[:, None].repeat(1, 6)
    table = dict(physics_times_s=time, planned_head_m=q[:, :3], planned_q_rad=q,
        planned_qdot_rad_s=q * 0 + 1, planned_distance_m=time,
        command_q_rad=q[[0, 80, 160]], command_ideal_head_m=q[[0, 80, 160], :3],
        command_fk_head_m=q[[0, 80, 160], :3], raw_action=torch.zeros(3, 13),
        command_difference_velocity_rad_s=torch.zeros(3, 6),
        command_endpoint_hold=torch.tensor([False, True, True]))
    actual_q = torch.ones(2, 6) * .3
    values = baseline.reference_values(table, torch.tensor([0, 1]), torch.tensor([80, 81]), actual_q)
    torch.testing.assert_close(values['reference_site_time_s'], time[[79, 80]])
    torch.testing.assert_close(values['reference_planned_time_s'], time[[80, 81]])
    torch.testing.assert_close(values['reference_held_q_rad'], q[[0, 80]])
    torch.testing.assert_close(values['reference_endpoint_hold'], torch.tensor([False, True]))
    torch.testing.assert_close(values['executed_qpos'], actual_q)


def test_recorder_reset_accepts_native_env_ids_keyword_and_only_resets_observer(baseline, tmp_path):
    from types import SimpleNamespace
    import torch
    seen = []

    class Base:
        def __init__(self, cfg, env):
            self.samples = []

        def reset(self, env_ids):
            seen.append(('base', env_ids))

    observer = SimpleNamespace(reset=lambda env_ids: seen.append(('observer', env_ids)))
    state = dict(observer=None, collector=None)
    recorder = baseline.make_reference_recorder(Base, state, tmp_path)(None, None)
    recorder.reset(env_ids=None)  # managers call with this keyword during initial reset
    state['observer'] = observer
    state['finished'] = torch.zeros(8, dtype=torch.bool)
    recorder.reset(env_ids=[2, 7])
    assert seen == [('base', None), ('base', [2, 7]), ('observer', [2, 7])]
    assert state['collector'] is recorder
    assert state['finished'].tolist() == [False, False, True, False, False, False, False, True]
