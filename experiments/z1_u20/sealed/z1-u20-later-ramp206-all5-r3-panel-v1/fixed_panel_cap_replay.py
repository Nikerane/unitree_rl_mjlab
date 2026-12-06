"""Run the pinned nominal checkpoint evaluator with evaluation-only all-five draws."""

import os
from pathlib import Path
import sys

import scripts.z1_u22_timed_pair as native


def main():
    assert "--evaluate" in sys.argv and "--smoke" not in sys.argv
    source = Path(native.__file__)
    code = source.read_text()
    hooks = {
        "    env = ManagerBasedRlEnv(cfg.env, device=device)": """
    from scripts import encoder
    from scripts.u20_pose_dr import configure_pose_dr, PoseDraws
    from scripts.u20_physics_dr import configure_physics_dr, physics_receipt
    dr_seed = 2026120207
    configure_pose_dr(cfg.env, "all5", dr_seed)
    configure_physics_dr(cfg.env, {"mass", "friction", "offsets"}, seed=dr_seed)
    env = ManagerBasedRlEnv(cfg.env, device=device)""",
        "    execution_timing = dict(physics_dt_s=env.physics_dt, policy_dt_s=env.step_dt,": """
    encoder.bind(env._sampled_pd500, env)
    execution_timing = dict(physics_dt_s=env.physics_dt, policy_dt_s=env.step_dt,""",
        "    def errors(step, offsets):": """
    nominal_anchor = torch.load(os.environ["U20_IK_BANK"], map_location="cpu", weights_only=True)["reader_nail"][0]
    pose = PoseDraws(env, env._sampled_pd500, geometry, "all5", dr_seed, nominal_anchor)

    def errors(step, offsets):""",
        "    def observe(obs, vectors=None, phase=None):": """
    def observe(obs, vectors=None, phase=None):
        obs = obs.clone()
        pose.hide_height(obs)""",
        "        if impulse_owner is not None:\n            impulse_owner.reset(ids)\n        return result": """
        if len(ids):
            frames_reset = frames if starts is not None else torch.zeros_like(ids)
            pose.restore(ids, frames_reset)
        if impulse_owner is not None:
            impulse_owner.reset(ids)
        return result""",
        "        obs = observe(wrapped.reset()[0])": """
        matched_noise = encoder.MatchedNoise(env)
        obs = observe(wrapped.reset()[0])
        draw_receipt = pose.receipt()
        assert draw_receipt["frame"] == [0] * args.worlds
        draw_receipt["physics"] = physics_receipt(env)
        qvel = env.sim.data.qvel[:, controller.vids[controller.ids]]
        assert (qvel == 0).all()
        draw_receipt["qvel_initial_rad_s"] = qvel.tolist()
        (args.output / "domain-draws.json").write_text(json.dumps(draw_receipt, sort_keys=True, allow_nan=False))""",
        "                obs, _, done, _ = wrapped.step(policy(obs))": """
                matched_noise.control += 1
                obs, _, done, _ = wrapped.step(policy(obs))""",
        '        torch.save(trace, args.output / "tracking.pt")': """
        torch.save(trace, args.output / "tracking.pt")
        bias = env._u20_physics_dr["offsets"]["values"]
        matched_noise.write(args.output / "encoder-panel.json", "all5", args.output / "initial-context.json", bias)""",
    }
    for old, new in hooks.items():
        assert code.count(old) == 1, old
        code = code.replace(old, new)
    namespace = {"__name__": "__main__", "__file__": str(source), "os": os}
    exec(compile(code, str(source), "exec"), namespace)


if __name__ == "__main__":
    main()
