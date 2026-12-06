"""Overlay relative joint commands on the frozen learned-clock version."""
import hashlib
from pathlib import Path
import shutil

stage = Path(__file__).resolve().parent
parent = stage.parent / "runtime-v2"
shutil.copy(parent/"scripts/u20_reference_clock.py",stage/"scripts/u20_reference_clock.py")
shutil.copy(parent/"test_clock.py",stage/"test_clock.py")
for name in ("fixture/warm.py","scripts/z1_u22_timed_pair.py"):
    source = (parent/name).read_text()
    def edit(old,new):
        global source
        if source.count(old) != 1:
            raise ValueError((name,old[:64],source.count(old)))
        source = source.replace(old,new)
    edit('    parser.add_argument("--clock-mode",', '''    parser.add_argument("--relative-joint-radius-deg", type=float, choices=(3.6,7.2),
                        help="Measure q at each control start and add at most this many degrees before joint limits")
    parser.add_argument("--clock-mode",''')
    edit('    from scripts.u20_reference_clock import ReferenceClock, expand_fixture','''    from scripts.u20_reference_clock import ReferenceClock, expand_fixture
    from scripts.u20_relative_actions import RelativeTargets
    radius = args.relative_joint_radius_deg
    if saved_objective is not None:
        saved_radius = saved_objective.get("relative_joint_targets", {}).get("radius_deg")
        if radius is not None and radius != saved_radius:
            raise ValueError("Relative target radius must match the evaluated checkpoint")
        radius = saved_radius
    relative = None if radius is None else RelativeTargets(position_mapping, radius, device)
    relative_trace = {}''')
    edit('    objective["reference_clock"] =', '''    if relative is not None:
        objective["relative_joint_targets"] = relative.metadata()
    objective["reference_clock"] =''')
    edit('        obs, raw, dones, extras = step(physical_actions)', '''        if relative is not None:
            current = env.sim.data.qpos[:, controller.qids[controller.ids]]
            motor_command, target, ideal = relative.convert(current, actions[:, :6])
            physical_actions[:, :6] = motor_command
            if args.evaluate or args.smoke:
                relative_trace.update(relative_start_q=current.clone(), relative_raw_action=actions[:, :6].clone(),
                                      relative_target=target, relative_prelimit_target=ideal)
        obs, raw, dones, extras = step(physical_actions)''')
    edit('        captured["vectors"] = errors(', '''        if relative is not None and relative_trace:
            requested = controller.requested_joint_position
            torch.testing.assert_close(requested, relative_trace["relative_target"], atol=8e-7, rtol=0)
            torch.testing.assert_close(controller.applied_joint_position, requested, atol=0, rtol=0)
            captured.update(relative_trace)
            captured["relative_applied_joint_target"] = controller.applied_joint_position.clone()
        captured["vectors"] = errors(''')
    (stage/name).write_text(source)
