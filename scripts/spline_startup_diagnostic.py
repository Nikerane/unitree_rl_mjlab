"""Bounded 40 ms actual-reset-hold versus frozen learned-target diagnostic.

This is a diagnostic target intervention, never a training task or safety claim.
The first learned action is frozen for both policy steps. Only delivered arm
position targets differ; stiffness, speed selection, physics and limits match.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import torch

TASK = "Unitree-Z1-Hammer-Quintic-ThreeStarts-SplineSpeedCurriculum"
DT = .00025
SAMPLES = 160
CHECKPOINT_SHA = "04f058a1d490d1dcec7d3d4e7fd280cbbe6694297d01d33798e5d3b5b9cf3f40"


def select_route_worlds(signs):
    selected = {route: signs.index(route) for route in (-1, 0, 1) if route in signs}
    if set(selected) != {-1, 0, 1}:
        raise ValueError("diagnostic requires all three naturally sampled routes")
    return selected


def validate_startup(snapshot, mode):
    if mode not in ("reset_hold", "learned_target"):
        raise ValueError("unknown startup mode")
    for name, value in snapshot.items():
        if isinstance(value, torch.Tensor) and not torch.isfinite(value).all():
            raise ValueError(f"startup {name} is not finite")
    q = snapshot["reset_joint_position_rad"]
    if q.ndim != 2 or q.shape[1] != 6:
        raise ValueError("startup requires six ordered arm joints")
    for original, first in (("reset_joint_position_rad", "first_preintegration_joint_position_rad"),
                            ("reset_joint_velocity_rad_s", "first_preintegration_joint_velocity_rad_s")):
        if not torch.equal(snapshot[original], snapshot[first]):
            raise ValueError("physical reset changed before first integration")
    for key, expected in (("reset_controller_count", 0), ("reset_controller_updates", 0),
                          ("first_controller_count", 0), ("first_controller_updates", 1)):
        if not torch.all(snapshot[key] == expected):
            raise ValueError("controller reset clock is not at the first scheduled sample")
    if mode == "reset_hold" and not torch.equal(snapshot["first_delivered_joint_target_rad"], q):
        raise ValueError("actual reset pose hold did not deliver physical reset qpos")


@contextmanager
def actual_pose_hold(position_term, reset_qpos):
    """Replace only the target after native action application, before scene write."""
    original = position_term.apply_actions
    frozen = reset_qpos.detach().clone()
    if frozen.ndim != 2 or frozen.shape[1] != 6 or not torch.isfinite(frozen).all():
        raise ValueError("pose hold requires finite physical reset positions for six joints")
    def apply():
        original()
        position_term._entity.set_joint_position_target(frozen, joint_ids=position_term._target_ids)
    position_term.apply_actions = apply
    try:
        yield
    finally:
        position_term.apply_actions = original


@contextmanager
def preintegration_guard(env, mode, reset_qpos):
    """Assert the actual target before any integration and record the controller clock."""
    controller = env._sampled_pd500
    original = controller.original_step
    rows = []
    def integrate(*args, **kwargs):
        if len(rows) >= SAMPLES:
            raise ValueError("diagnostic exceeded its 40 ms physics budget")
        target = env.sim.data.ctrl[:, controller.ids].detach().clone()
        q = env.sim.data.qpos[:, controller.qids][:, controller.ids].detach().clone()
        if mode == "reset_hold" and not torch.equal(target, reset_qpos):
            raise ValueError("actual reset pose target mismatch before integration")
        if not rows and not torch.equal(q, reset_qpos):
            raise ValueError("physical reset moved before first integration")
        if (controller.count != len(rows) or controller.updates != len(rows) // 8 + 1):
            raise ValueError("controller clock or 500 Hz update schedule changed")
        if not torch.isfinite(target).all() or not torch.isfinite(q).all():
            raise ValueError("nonfinite startup target or joint position")
        rows.append(dict(controller_count=controller.count, controller_updates=controller.updates,
            target_rad=target.cpu(), preintegration_position_rad=q.cpu(),
            preintegration_error_rad=(target-q).cpu()))
        return original(*args, **kwargs)
    controller.original_step = integrate
    try:
        yield rows
    finally:
        controller.original_step = original


def summarize_trace(trace, selected, *, velocity_limit, caps):
    caps = torch.tensor(caps)
    if caps.shape != (6,) or not torch.isfinite(caps).all() or not (caps > 0).all():
        raise ValueError("six finite positive load caps are required")
    if not 0 < velocity_limit < float("inf"):
        raise ValueError("velocity limit must be finite and positive")
    valid = trace["valid"]
    if valid.ndim != 2 or valid.shape[0] != SAMPLES or not valid.all():
        raise ValueError("diagnostic needs a complete 40 ms first-episode trace")
    for field in ("joint_velocity_rad_s", "joint_load_nms"):
        value = trace[field]
        if value.shape != (*valid.shape, 6) or not torch.isfinite(value).all():
            raise ValueError(f"{field} must contain finite six-joint samples")
    def first_time(mask):
        indices = mask.nonzero().flatten()
        return (int(indices[0]) + 1) * DT if len(indices) else None
    result = {}
    for route, world in selected.items():
        velocity = trace["joint_velocity_rad_s"][:, world].abs()
        load = trace["joint_load_nms"][:, world]
        crossed = velocity > velocity_limit
        load_crossed = load > caps
        raw = trace["raw_contact"][:, world]
        accepted = trace["contact_started"][:, world]
        before_raw = ~raw.cumsum(0).bool()
        before_accepted = ~accepted.cumsum(0).bool()
        result[route] = dict(world=world, samples=SAMPLES,
            peak_abs_velocity_rad_s=velocity.max(0).values.tolist(),
            velocity_violations=crossed.any(0).tolist(),
            first_velocity_crossing_s=[first_time(crossed[:, j]) for j in range(6)],
            velocity_violations_before_raw_contact=(crossed & before_raw[:, None]).any(0).tolist(),
            velocity_violations_before_accepted_contact=(crossed & before_accepted[:, None]).any(0).tolist(),
            peak_load_nms=load.max(0).values.tolist(), load_violations=load_crossed.any(0).tolist(),
            first_load_crossing_s=[first_time(load_crossed[:, j]) for j in range(6)],
            torque_saturation=trace["saturated"][:, world].any(0).tolist(),
            first_raw_contact_s=first_time(raw), first_accepted_contact_s=first_time(accepted))
    return result


def startup_gate(hold, learned):
    if not hold or set(hold) != set(learned):
        raise ValueError("startup comparison requires matching route results")
    return ("INVESTIGATE_RESET_CONTROLLER" if any(any(row["velocity_violations"]) for row in hold.values())
            else "PASS")


def all_world_startup_gate(hold_trace, learned_trace, *, velocity_limit, caps):
    if hold_trace["valid"].shape != learned_trace["valid"].shape:
        raise ValueError("matched startup pair has different world/sample coverage")
    worlds = {world: world for world in range(hold_trace["valid"].shape[1])}
    return startup_gate(
        summarize_trace(hold_trace, worlds, velocity_limit=velocity_limit, caps=caps),
        summarize_trace(learned_trace, worlds, velocity_limit=velocity_limit, caps=caps))


def _digest(*values):
    h = hashlib.sha256()
    for value in values:
        value = value.detach().cpu().contiguous().numpy()
        h.update(str((value.shape, value.dtype)).encode())
        h.update(value.tobytes())
    return h.hexdigest()


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_json(path, data):
    with Path(path).open("x") as stream:
        stream.write(json.dumps(data, indent=2, allow_nan=False) + "\n")


def _condition(args, mode):
    import src.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
    from scripts.contact_trace import ContactTrace
    from scripts.impact_speed_observer import FirstActionSnapshot
    from src.tasks.hammer.rl.impact_speed_contract import build_impact_speed_metadata, validate_impact_speed_metadata
    from src.tasks.hammer.rl.impact_speed_wrapper import (
        configure_impact_speed_experiment, configure_impact_speed_controller,
        install_impact_speed_controller, wrap_impact_speed_env)

    task = getattr(args, "task", TASK)
    cfg, agent = load_env_cfg(task, play=False), load_rl_cfg(task)
    configure_impact_speed_experiment(cfg, bounds=(1., 1.5), cost=.8493676, mode="policy")
    configure_impact_speed_controller(cfg, sampled_pd500=True, gain_mode="variable")
    cfg.seed, cfg.scene.num_envs = args.seed, args.num_envs
    env = ManagerBasedRlEnv(cfg, device=args.device)
    try:
        install_impact_speed_controller(env, sampled_pd500=True, gain_mode="variable")
        wrapped = wrap_impact_speed_env(env, agent.clip_actions)
        runner = load_runner_cls(task)(wrapped, asdict(agent), device=args.device)
        infos = runner.load(str(args.checkpoint), load_cfg={"actor": True}, strict=True, map_location=args.device)
        contract = build_impact_speed_metadata(env, wrapped.clip_actions)
        validate_impact_speed_metadata((infos or {}).get("impact_speed_contract"), contract)
        env.seed(args.seed)
        obs, _ = wrapped.reset()
        controller = env._sampled_pd500
        reset_q = env.sim.data.qpos[:, controller.qids][:, controller.ids].detach().clone()
        signs = env._strike_reference.route_signs().cpu().tolist()
        selected = select_route_worlds(signs)
        reference = env._strike_reference
        reset_hash = [_digest(env.sim.data.qpos[i], env.sim.data.qvel[i],
            reference._head0[i], reference._nail[i], reference._target[i], reference._route_sign[i])
            for i in range(env.num_envs)]
        actor = runner.get_inference_policy(device=args.device)
        with torch.inference_mode():
            raw = actor(obs).detach().clone()
        if raw.shape != (env.num_envs, 13) or not torch.isfinite(raw).all():
            raise ValueError("finite 13D first learned action required")
        first = FirstActionSnapshot(env)
        trace = ContactTrace(env, max_policy_steps=2)
        position = env.action_manager.get_term("joint_position")
        target_context = actual_pose_hold(position, reset_q) if mode == "reset_hold" else nullcontext()
        with torch.inference_mode(), target_context, first, preintegration_guard(env, mode, reset_q) as clock, trace:
            first.set_action(raw)
            for _ in range(2):
                _, _, done, _ = wrapped.step(raw.clone())
                trace.finish_step(done)
                if done.any():
                    raise ValueError("diagnostic unexpectedly reset before the 40 ms budget")
        snapshot = first.tensors()
        validate_startup(snapshot, mode)
        values = trace.tensors()
        if len(clock) != SAMPLES:
            raise ValueError("incomplete controller clock capture")
        frozen_target = snapshot["first_delivered_joint_target_rad"]
        if not torch.equal(values["desired_joint_position_rad"], frozen_target[None].expand(SAMPLES, -1, -1)):
            raise ValueError("delivered target was not frozen throughout 40 ms")
        for key, startup in (("kp", "first_applied_kp"), ("kd", "first_applied_kd")):
            if not torch.equal(values[key], snapshot[startup][None].expand(SAMPLES, -1, -1)):
                raise ValueError("learned initial gains changed during frozen-target diagnostic")
        if build_impact_speed_metadata(env, wrapped.clip_actions) != contract:
            raise ValueError("controller or task contract drift during startup diagnostic")
        safety = cfg.metrics["cat_soft"].params
        summary = summarize_trace(values, selected, velocity_limit=safety["limit"], caps=safety["imp_limit"])
        output = args.output / mode
        output.mkdir()
        first.save(output / "startup")
        trace.save(output / "trace")
        with (output / "clock.pt").open("xb") as stream:
            torch.save(clock, stream)
        metadata = dict(mode=mode, reset_hashes=reset_hash, route_signs=signs,
            selected_worlds=selected, first_action_sha256=_digest(raw), contract=contract,
            strict_actor_reload=True, summary=summary,
            velocity_limit_rad_s=safety["limit"], load_caps_nms=list(safety["imp_limit"]))
        _write_json(output / "summary.json", metadata)
        return metadata, snapshot, values
    finally:
        env.close()


def validate_pair(learned, learned_start, learned_trace, hold, hold_start, hold_trace):
    for key in ("reset_hashes", "route_signs", "selected_worlds", "first_action_sha256", "contract"):
        if learned[key] != hold[key]:
            raise ValueError(f"matched startup pair differs in {key}")
    for key in ("reset_joint_position_rad", "reset_joint_velocity_rad_s", "first_action_raw",
                "first_preintegration_joint_position_rad", "first_preintegration_joint_velocity_rad_s",
                "first_applied_kp", "first_applied_kd"):
        if not torch.equal(learned_start[key], hold_start[key]):
            raise ValueError(f"matched startup pair differs in {key}")
    for key in ("kp", "kd"):
        if not torch.equal(learned_trace[key], hold_trace[key]):
            raise ValueError("matched startup pair must use identical gains throughout")


def run(args):
    from scripts.vega_spline_speed_curriculum import source_identity
    if not 3 <= args.num_envs <= 24:
        raise ValueError("startup diagnostic requires 3..24 worlds")
    checkpoint_sha = getattr(args, "checkpoint_sha256", CHECKPOINT_SHA)
    if not isinstance(checkpoint_sha, str) or len(checkpoint_sha) != 64 or any(c not in "0123456789abcdef" for c in checkpoint_sha):
        raise ValueError("explicit lowercase SHA256 checkpoint identity required")
    if _sha(args.checkpoint) != checkpoint_sha:
        raise ValueError("startup diagnostic requires the frozen completed policy checkpoint")
    args.output.mkdir(parents=True, exist_ok=False)
    identity = source_identity()
    _write_json(args.output / "source-before.json", identity)
    learned, learned_start, learned_trace = _condition(args, "learned_target")
    hold, hold_start, hold_trace = _condition(args, "reset_hold")
    validate_pair(learned, learned_start, learned_trace, hold, hold_start, hold_trace)
    if _sha(args.checkpoint) != checkpoint_sha:
        raise ValueError("checkpoint changed during startup diagnostic")
    after = source_identity()
    if after != identity:
        _write_json(args.output / "source-after-drift.json", after)
        raise ValueError("source or asset identity changed during startup diagnostic")
    files = {str(path.relative_to(args.output)): _sha(path) for path in sorted(args.output.rglob("*")) if path.is_file()}
    report = dict(schema_version="spline_startup_diagnostic_v1", task=getattr(args, "task", TASK), seed=args.seed,
        worlds=args.num_envs, device=args.device, duration_s=.04, physics_dt_s=DT,
        checkpoint_sha256=checkpoint_sha, utility_sha256=_sha(__file__),
        source_identity_before=identity["sha256"], source_identity_after=after["sha256"],
        condition_order=["learned_target", "reset_hold"],
        interpretation="First learned action/gains frozen for 40ms; hold changes only delivered arm targets to actual reset qpos. Diagnostic only; no full-strike safety qualification.",
        gate=all_world_startup_gate(hold_trace, learned_trace,
            velocity_limit=hold["velocity_limit_rad_s"], caps=hold["load_caps_nms"]),
        gate_worlds=args.num_envs, velocity_limit_rad_s=hold["velocity_limit_rad_s"],
        load_caps_nms=hold["load_caps_nms"],
        all_world_hold_peak_abs_velocity_rad_s=hold_trace["joint_velocity_rad_s"].abs().amax((0, 1)).tolist(),
        all_world_learned_peak_abs_velocity_rad_s=learned_trace["joint_velocity_rad_s"].abs().amax((0, 1)).tolist(),
        reset_and_gains_matched=True, learned=learned["summary"], hold=hold["summary"], files_sha256=files)
    _write_json(args.output / "manifest.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--task", default=TASK)
    parser.add_argument("--checkpoint-sha256", default=CHECKPOINT_SHA,
                        help="Expected immutable checkpoint hash; defaults to the original pilot identity")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=20260930)
    parser.add_argument("--num-envs", type=int, default=24)
    args = parser.parse_args()
    result = run(args)
    print(json.dumps({"output": str(args.output), "gate": result["gate"]}))
    if result["gate"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
