"""The startup comparison must isolate physical targets, not raw-action zeroes."""
import importlib
from types import SimpleNamespace

import pytest
import torch


def diagnostic():
    name = "scripts.spline_startup_diagnostic"
    assert importlib.util.find_spec(name) is not None, "startup diagnostic is missing"
    return importlib.import_module(name)


def test_missing_route_cannot_produce_a_passing_three_route_diagnostic():
    module = diagnostic()
    assert module.select_route_worlds([-1, 1, -1, 0, 1]) == {-1: 0, 0: 3, 1: 1}
    with pytest.raises(ValueError, match="route"):
        module.select_route_worlds([-1, -1, 0])


def startup_snapshot():
    q = torch.tensor([[.1, .2, .3, .4, .5, .6]])
    return dict(reset_joint_position_rad=q.clone(), reset_joint_velocity_rad_s=torch.zeros_like(q),
        first_preintegration_joint_position_rad=q.clone(), first_preintegration_joint_velocity_rad_s=torch.zeros_like(q),
        first_delivered_joint_target_rad=q.clone(), first_applied_kp=torch.ones_like(q) * 200,
        first_applied_kd=torch.ones_like(q) * 6.4,
        reset_controller_count=torch.tensor([0]), reset_controller_updates=torch.tensor([0]),
        first_controller_count=torch.tensor([0]), first_controller_updates=torch.tensor([1]))


def test_actual_hold_requires_physical_reset_target_before_first_integration():
    module = diagnostic()
    snap = startup_snapshot()
    module.validate_startup(snap, "reset_hold")
    snap["first_delivered_joint_target_rad"] = torch.zeros((1, 6))
    with pytest.raises(ValueError, match="reset pose"):
        module.validate_startup(snap, "reset_hold")
    module.validate_startup(snap, "learned_target")


def test_residual_controller_clock_or_changed_reset_is_rejected():
    module = diagnostic()
    snap = startup_snapshot()
    snap["first_controller_count"][:] = 8
    with pytest.raises(ValueError, match="clock"):
        module.validate_startup(snap, "learned_target")
    snap = startup_snapshot()
    snap["first_preintegration_joint_position_rad"][0, 2] += .02
    with pytest.raises(ValueError, match="reset"):
        module.validate_startup(snap, "reset_hold")


def test_hold_overrides_joint_target_without_changing_raw_action_or_gripper():
    module = diagnostic()
    delivered = torch.zeros(1, 7)
    def set_target(target, joint_ids):
        delivered[:, joint_ids] = target
    term = SimpleNamespace(_target_ids=[0, 1, 2, 3, 4, 5],
        _entity=SimpleNamespace(set_joint_position_target=set_target))
    def apply():
        delivered[:] = 9
    term.apply_actions = apply
    q = torch.tensor([[.1, .2, .3, .4, .5, .6]])
    with module.actual_pose_hold(term, q):
        term.apply_actions()
        torch.testing.assert_close(delivered, torch.tensor([[.1, .2, .3, .4, .5, .6, 9.]]))
    assert term.apply_actions is apply
    term.apply_actions()
    assert torch.equal(delivered, torch.full((1, 7), 9.))


def trace(overspeed=False):
    qvel = torch.zeros(160, 1, 6)
    if overspeed:
        qvel[33, 0, 3] = 4.
    return dict(valid=torch.ones(160, 1, dtype=torch.bool), joint_velocity_rad_s=qvel,
        joint_load_nms=torch.zeros(160, 1, 6), raw_contact=torch.zeros(160, 1, dtype=torch.bool),
        contact_started=torch.zeros(160, 1, dtype=torch.bool),
        saturated=torch.zeros(160, 1, 6, dtype=torch.bool))


def test_only_hold_overspeed_blocks_training_and_every_joint_is_reported():
    module = diagnostic()
    report = module.summarize_trace(trace(True), {0: 0}, velocity_limit=3.1415, caps=[.9] * 6)
    assert report[0]["velocity_violations"] == [False, False, False, True, False, False]
    assert report[0]["first_velocity_crossing_s"][3] == pytest.approx(.0085)
    assert module.startup_gate(module.summarize_trace(trace(), {0: 0}, velocity_limit=3.1415, caps=[.9] * 6), report) == "PASS"
    assert module.startup_gate(report, report) == "INVESTIGATE_RESET_CONTROLLER"


def test_nonfinite_or_incomplete_trace_cannot_pass():
    module = diagnostic()
    value = trace()
    value["valid"][-1, 0] = False
    with pytest.raises(ValueError, match="complete"):
        module.summarize_trace(value, {0: 0}, velocity_limit=3.1415, caps=[.9] * 6)
    value = trace()
    value["joint_velocity_rad_s"][10, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        module.summarize_trace(value, {0: 0}, velocity_limit=3.1415, caps=[.9] * 6)


def test_pair_rejects_different_resets_and_gains():
    module = diagnostic()
    metadata = dict(reset_hashes=["physical-reset"], route_signs=[0], selected_worlds={0: 0},
                    first_action_sha256="same-action", contract={"same": True})
    start = startup_snapshot()
    start["first_action_raw"] = torch.zeros(1, 13)
    values = {"kp": torch.ones(160, 1, 6), "kd": torch.ones(160, 1, 6)}
    module.validate_pair(metadata, start, values, metadata.copy(), start.copy(), values.copy())
    with pytest.raises(ValueError, match="reset_hashes"):
        module.validate_pair(metadata, start, values, {**metadata, "reset_hashes": ["different"]}, start.copy(), values.copy())
    changed = {**values, "kp": values["kp"].clone()}
    changed["kp"][50, 0, 2] *= 2
    with pytest.raises(ValueError, match="gains"):
        module.validate_pair(metadata, start, values, metadata.copy(), start.copy(), changed)


def test_bad_hold_target_is_rejected_before_any_integration():
    module = diagnostic()
    calls = []
    controller = SimpleNamespace(ids=list(range(6)), qids=list(range(7)), count=0, updates=1,
                                 original_step=lambda: calls.append("integrated"))
    data = SimpleNamespace(ctrl=torch.zeros(1, 7), qpos=torch.ones(1, 7))
    env = SimpleNamespace(_sampled_pd500=controller, sim=SimpleNamespace(data=data))
    original = controller.original_step
    with pytest.raises(ValueError, match="reset pose"):
        with module.preintegration_guard(env, "reset_hold", torch.ones(1, 6)):
            controller.original_step()
    assert calls == []
    assert controller.original_step is original


def test_unselected_hold_world_cannot_hide_overspeed():
    module = diagnostic()
    hold = {key: value.repeat(1, 2, 1) if value.ndim == 3 else value.repeat(1, 2)
            for key, value in trace().items()}
    learned = {key: value.clone() for key, value in hold.items()}
    hold["joint_velocity_rad_s"][4, 1, 5] = 3.5
    assert module.all_world_startup_gate(hold, learned, velocity_limit=3.1415, caps=[.9] * 6) == "INVESTIGATE_RESET_CONTROLLER"
