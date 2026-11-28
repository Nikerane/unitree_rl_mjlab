"""Public measurement oracles: signed rows and matched production load readings."""
from types import SimpleNamespace

import pytest
import torch


def test_signed_row_classes_preserve_cancellation_and_ignore_inactive_rows():
    from src.tasks.hammer.mdp.constraint_load_diagnostic import decompose_constraint_rows

    # Two worlds, seven active row types and one stale row. Contact cancels friction
    # on joint 1; rectifying classes before summing would wrongly report 5, not 1.
    jacobian = torch.tensor([[[1., 0.], [1., 0.], [0., 1.], [0., 1.],
                              [1., 1.], [0., 1.], [1., 0.], [99., 99.]]]).repeat(2, 1, 1)
    force = torch.tensor([[3., -2., 4., -1., 2., -3., 5., 999.],
                          [3., -2., 4., -1., 2., -3., 5., 999.]])
    kinds = torch.tensor([[7, 1, 3, 0, 5, 2, 6, 7]]).repeat(2, 1)
    selected = torch.zeros(2, 8, dtype=torch.bool)
    selected[0, 0] = True
    selected[1, 6] = True
    actual = decompose_constraint_rows(jacobian, force, kinds, torch.tensor([7, 2]), selected)
    expected = {
        "target_contact": [[3., 0.], [0., 0.]],
        "other_contact": [[7., 2.], [3., 0.]],
        "friction_dof": [[-2., 0.], [-2., 0.]],
        "joint_limit": [[0., 4.], [0., 0.]],
        "equality": [[0., -1.], [0., 0.]],
        "other_constraint": [[0., -3.], [0., 0.]],
    }
    for name, value in expected.items():
        torch.testing.assert_close(actual[name], torch.tensor(value))
    torch.testing.assert_close(sum(actual.values()), torch.tensor([[8., 2.], [1., 0.]]))


def test_target_pair_mapping_respects_world_sensor_flags_and_padding():
    from src.tasks.hammer.mdp.constraint_load_diagnostic import target_contact_row_mask

    mask = target_contact_row_mask(
        nefc=torch.tensor([4, 2]), row_capacity=5,
        geom=torch.tensor([[10, 20], [20, 10], [10, 30], [10, 20]]),
        world=torch.tensor([0, 1, 0, 0]),
        contact_type=torch.tensor([1, 1, 1, 2]),
        addresses=torch.tensor([[1, 2, -1], [0, 1, -1], [3, -1, -1], [3, -1, -1]]),
        hammer_ids={10}, nail_ids={20},
    )
    assert mask.tolist() == [[False, True, True, False, False],
                             [True, True, False, False, False]]


@pytest.mark.parametrize("nefc,world,address", [([1], 0, 1), ([1], 1, 0), ([6], 0, 0)])
def test_target_pair_rejects_inactive_rows_bad_worlds_and_overflow(nefc, world, address):
    from src.tasks.hammer.mdp.constraint_load_diagnostic import target_contact_row_mask

    with pytest.raises(ValueError):
        target_contact_row_mask(
            nefc=torch.tensor(nefc), row_capacity=5,
            geom=torch.tensor([[10, 20]]), world=torch.tensor([world]),
            contact_type=torch.tensor([1]), addresses=torch.tensor([[address, -1]]),
            hammer_ids={10}, nail_ids={20},
        )


def test_four_khz_reader_preserves_pulse_until_ring_and_policy_latch_expire():
    from src.tasks.hammer.mdp.constraint_load_diagnostic import RollingImpulseReader

    reader = RollingImpulseReader(torch.zeros(1, 1), physics_dt=.00025,
                                  window_substeps=200, decimation=80)
    readings = {}
    for step in range(321):
        reader.push(torch.tensor([[4. if step == 79 else 0.]]), torch.tensor([step == 79]))
        if step in (78, 79, 278, 279, 319, 320):
            readings[step] = (reader.rolling.item(), reader.impulse.item())
    assert readings[78] == (0., 0.)
    assert readings[79] == pytest.approx((.001, .001))
    assert readings[278] == pytest.approx((.001, .001))
    assert readings[279] == pytest.approx((0., .001))
    assert readings[319] == pytest.approx((0., .001))
    assert readings[320] == (0., 0.)


@pytest.mark.parametrize("dt,window,decimation", [(.00025, 200, 80), (.002, 25, 10)])
def test_matched_reader_equals_native_on_sustained_contact_flicker_and_partial_reset(dt, window, decimation):
    from src.tasks.hammer.mdp.constraint_load_diagnostic import RollingImpulseReader
    from tests.test_impulse_bound import _acc

    native, _ = _acc(B=2, n_joints=2, window=window)
    native._dec = decimation
    reader = RollingImpulseReader(torch.zeros(2, 2), physics_dt=dt,
                                  window_substeps=window, decimation=decimation)
    for step in range(4 * window):
        if step == window + 7:
            reader.reset(torch.tensor([0]))
            native.reset(torch.tensor([0]))
        force = torch.tensor([[2., -2.], [4. if step < decimation else -4., 1.]])
        contact = torch.tensor([step < 2 * window, step in (decimation - 1, decimation + 1)])
        native._robot.data._joint_dof_field = lambda name: force
        native._sensor.data.found = contact[:, None]
        native(SimpleNamespace(physics_dt=dt))
        reader.push(force, contact)
        torch.testing.assert_close(reader.impulse, native.impulse, rtol=0, atol=0)
        if step == window - 1:
            torch.testing.assert_close(reader.impulse[0], torch.tensor([.1, .1]))
        if step == decimation + 1:
            torch.testing.assert_close(reader.impulse[1], torch.tensor([8. * dt, 2. * dt]))
    assert reader.impulse.count_nonzero().item() == 0


def _warp_row_env():
    import warp as wp
    wp.init()

    def array(value, *, integer=False):
        return wp.from_torch(torch.tensor(value, dtype=torch.int32 if integer else torch.float32))

    data = SimpleNamespace(
        nefc=array([2, 1], integer=True), njmax=3,
        nacon=array([3], integer=True), naconmax=4,
        efc=SimpleNamespace(
            J=array([[[1., 0.], [1., 0.], [99., 99.]],
                     [[0., 1.], [99., 99.], [99., 99.]]]),
            force=array([[3., -2., 999.], [4., 999., 999.]]),
            type=array([[7, 1, 7], [7, 1, 7]], integer=True),
        ),
        contact=SimpleNamespace(
            geom=array([[10, 20], [20, 10], [10, 20], [10, 20]], integer=True),
            worldid=array([0, 1, 0, 99], integer=True),
            type=array([1, 1, 2, 1], integer=True),
            efc_address=array([[0, -1], [0, -1], [1, -1], [99, -1]], integer=True),
        ),
        qfrc_constraint=array([[1., 0.], [0., 4.]]),
    )
    model = SimpleNamespace(geom=lambda name: SimpleNamespace(
        id={"robot/hammer_head_0": 10, "nail_block/nail_shaft": 21, "nail_block/nail_head": 20}[name]))
    return SimpleNamespace(sim=SimpleNamespace(wp_data=data, wp_model=SimpleNamespace(nv=2), mj_model=model))


def test_live_warp_adapter_uses_only_active_contacts_and_reconstructs_native_force():
    from src.tasks.hammer.mdp.constraint_load_diagnostic import constraint_row_forces

    env = _warp_row_env()
    actual = constraint_row_forces(env)
    torch.testing.assert_close(actual["target_contact"], torch.tensor([[3., 0.], [0., 4.]]))
    torch.testing.assert_close(actual["friction_dof"], torch.tensor([[-2., 0.], [0., 0.]]))
    torch.testing.assert_close(sum(actual.values()), torch.tensor([[1., 0.], [0., 4.]]))


def test_live_warp_adapter_rejects_contact_overflow():
    import warp as wp
    from src.tasks.hammer.mdp.constraint_load_diagnostic import constraint_row_forces

    env = _warp_row_env()
    wp.to_torch(env.sim.wp_data.nacon)[0] = 5
    with pytest.raises(ValueError, match="contact.*capacity"):
        constraint_row_forces(env)


def test_live_warp_adapter_rejects_sparse_jacobian_layout():
    import warp as wp
    from src.tasks.hammer.mdp.constraint_load_diagnostic import constraint_row_forces

    env = _warp_row_env()
    env.sim.wp_data.efc.J_rownnz = wp.from_torch(torch.ones(2, 3, dtype=torch.int32))
    with pytest.raises(ValueError, match="dense"):
        constraint_row_forces(env)


@pytest.mark.parametrize("corruption", ["shape", "noncontact_target", "active_nan"])
def test_signed_decomposition_rejects_unsupported_or_invalid_active_rows(corruption):
    from src.tasks.hammer.mdp.constraint_load_diagnostic import decompose_constraint_rows

    jacobian = torch.ones(1, 2, 1)
    force = torch.ones(1, 2)
    kinds = torch.tensor([[7, 1]])
    target = torch.tensor([[True, False]])
    if corruption == "shape": jacobian = jacobian[0]
    if corruption == "noncontact_target": target[0, 1] = True
    if corruption == "active_nan": force[0, 0] = float('nan')
    with pytest.raises(ValueError):
        decompose_constraint_rows(jacobian, force, kinds, torch.tensor([2]), target)


def _observer_env(monkeypatch):
    import warp as wp
    import src.tasks.hammer.mdp.constraint_load_diagnostic as diagnostic
    from tests.test_impulse_bound import _acc

    wp.init()
    native, _ = _acc(B=2, n_joints=6, window=200, subtract_baseline=True)
    native._dec = 80
    total = torch.zeros(2, 6)
    parts = {k: torch.zeros_like(total) for k in (
        'target_contact', 'other_contact', 'friction_dof', 'joint_limit', 'equality', 'other_constraint')}
    row_force = torch.zeros(2, 12)
    jacobian = torch.cat((torch.eye(6), torch.eye(6))).unsqueeze(0).repeat(2, 1, 1)
    data = SimpleNamespace(qfrc_constraint=wp.from_torch(total),
                           nefc=wp.from_torch(torch.full((2,), 12, dtype=torch.int32)), njmax=12,
                           efc=SimpleNamespace(J=wp.from_torch(jacobian), force=wp.from_torch(row_force)))
    env = SimpleNamespace(_hammer_substep_impulse=native, physics_dt=.00025,
                          cfg=SimpleNamespace(decimation=80), num_envs=2,
                          sim=SimpleNamespace(wp_data=data))
    monkeypatch.setattr(diagnostic, 'arm_dof_cols', lambda env: torch.arange(6))
    monkeypatch.setattr(diagnostic, 'constraint_row_forces', lambda env, dtype=None: {
        k: v.clone().to(dtype=dtype or v.dtype) for k, v in parts.items()})

    def step(contact, target, friction):
        parts['target_contact'].fill_(target)
        parts['friction_dof'].fill_(friction)
        row_force[:, :6] = target
        row_force[:, 6:] = friction
        total.copy_(sum(parts.values()))
        native._robot.data._joint_dof_field = lambda name: total
        native._sensor.data.found = torch.full((2, 1), contact, dtype=torch.bool)
        native(env)

    return env, step, total


def test_observer_separates_friction_residual_and_matches_native_across_flicker(monkeypatch):
    from src.tasks.hammer.mdp.constraint_load_diagnostic import ConstraintLoadDiagnostic

    env, step, total = _observer_env(monkeypatch)
    observer = ConstraintLoadDiagnostic(env)
    # Off contact establishes +1 baseline; subsequent contact changes friction to -1.
    step(False, 0., 1.); first = observer.sample(env)
    step(True, 3., -1.); second = observer.sample(env)
    torch.testing.assert_close(second['production_baseline'], torch.ones(2, 6))
    torch.testing.assert_close(second['load_impulse']['production'], torch.full((2, 6), .00025))
    torch.testing.assert_close(second['load_impulse']['target_contact'], torch.full((2, 6), .00075))
    assert second['production_mirror_error'].abs().max().item() == 0.
    # Flicker updates baseline, but does not erase either channel's existing ring history.
    step(False, 0., -1.); observer.sample(env)
    step(True, 3., -1.); fourth = observer.sample(env)
    torch.testing.assert_close(fourth['load_impulse']['production'], torch.full((2, 6), .001))
    torch.testing.assert_close(fourth['load_impulse']['target_contact'], torch.full((2, 6), .0015))
    assert first['qfrc_constraint'][0, 0].item() == 1.  # snapshots must not alias the live buffer
    assert observer.metadata['window_s'] == .05
    assert observer.metadata['policy_step_s'] == .02
    observer.reset(torch.tensor([0])); env._hammer_substep_impulse.reset(torch.tensor([0]))
    step(False, 0., 1.); reset = observer.sample(env)
    assert reset['load_impulse']['production'][0].count_nonzero().item() == 0
    torch.testing.assert_close(reset['load_impulse']['production'][1], torch.full((6,), .001))


def test_observer_rejects_wrong_sampling_seam_and_failed_signed_reconstruction(monkeypatch):
    from src.tasks.hammer.mdp.constraint_load_diagnostic import ConstraintLoadDiagnostic

    env, step, total = _observer_env(monkeypatch)
    observer = ConstraintLoadDiagnostic(env)
    with pytest.raises(RuntimeError, match='substep'):
        observer.sample(env)
    step(True, 3., -1.)
    total[0, 0] = 100.
    with pytest.raises(AssertionError):
        observer.sample(env)


def test_inactive_poisoned_rows_do_not_contaminate_signed_decomposition():
    from src.tasks.hammer.mdp.constraint_load_diagnostic import decompose_constraint_rows

    result = decompose_constraint_rows(
        torch.tensor([[[2.], [float('nan')], [float('inf')]]]),
        torch.tensor([[3., 0., float('nan')]]), torch.tensor([[7, 7, 1]]),
        torch.tensor([1]), torch.tensor([[True, False, False]]),
    )
    torch.testing.assert_close(sum(result.values()), torch.tensor([[6.]]))


def test_observer_rejects_attachment_with_unobserved_history(monkeypatch):
    from src.tasks.hammer.mdp.constraint_load_diagnostic import ConstraintLoadDiagnostic

    env, step, total = _observer_env(monkeypatch)
    step(True, 3., -1.)
    with pytest.raises(ValueError, match='empty'):
        ConstraintLoadDiagnostic(env)


def test_native_scratch_projection_preserves_cancellation_order_and_does_not_write_native():
    import warp as wp
    from src.tasks.hammer.mdp.constraint_load_diagnostic import native_constraint_projection

    wp.init()
    native = torch.tensor([[7.62939453125e-6]])
    data = SimpleNamespace(nefc=wp.from_torch(torch.tensor([3], dtype=torch.int32)), njmax=3,
        efc=SimpleNamespace(J=wp.from_torch(torch.ones(1, 3, 1)),
                            force=wp.from_torch(torch.tensor([[100., 1e-5, -100.]]))),
        qfrc_constraint=wp.from_torch(native))
    scratch = torch.empty_like(native)
    done = torch.zeros(1, dtype=torch.bool)
    native_constraint_projection(data, scratch, done)
    assert torch.equal(scratch, native)
    assert native.item() == 7.62939453125e-6


def test_structural_gate_rejects_an_omitted_class_even_when_native_projection_matches(monkeypatch):
    import src.tasks.hammer.mdp.constraint_load_diagnostic as diagnostic

    env, step, total = _observer_env(monkeypatch)
    observer = diagnostic.ConstraintLoadDiagnostic(env)
    correct = diagnostic.constraint_row_forces
    def omit(env, dtype=None):
        parts = correct(env, dtype=dtype)
        parts['friction_dof'].zero_()
        return parts
    monkeypatch.setattr(diagnostic, 'constraint_row_forces', omit)
    step(True, 3., -1.)
    with pytest.raises(AssertionError, match='partition'):
        observer.sample(env)
