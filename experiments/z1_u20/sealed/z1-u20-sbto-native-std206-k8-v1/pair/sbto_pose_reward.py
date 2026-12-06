"""SBTO joint-only tracking and the earlier pre-impact prior for the U20 trainer."""

import argparse
import hashlib
import os
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parents[1] / ".teacher-runtime/source"
TRAINER = RUNTIME / "scripts/z1_u22_timed_pair.py"
TRAINER_SHA = "5926a36ba80a29a4e869bc559c84b79e3a3249791ebfff60379ae7dde54f6a93"
REFERENCE = HERE / "inputs/sbto-training-joints.npy"
SHARE = 0.10
COEFFICIENT = 8.0


class JointPosePrior:
    def __init__(self, device):
        poses = np.load(REFERENCE, allow_pickle=False)
        if poses.shape != (191, 6) or not np.isfinite(poses).all():
            raise ValueError(
                "Expected finite J1–J6 states at 2 ms over the 380 ms swing"
            )
        self.poses = torch.tensor(poses, device=device, dtype=torch.float32)
        self.spec = dict(
            version="u20_sbto_joint_pose_v1",
            training_reference_sha256=hashlib.sha256(
                REFERENCE.read_bytes()
            ).hexdigest(),
            teacher="face-down-moving",
            joint_order=[f"J{i}" for i in range(1, 7)],
            reference="achieved joint positions, radians, 2 ms",
            phase="post-control reference time; first-contact control and later use head only",
            formula="head_reward * (1 - share + share * exp(-coefficient * sum((q_actual-q_ref)^2)))",
            share=SHARE,
            coefficient_per_rad2=COEFFICIENT,
        )

    def joint_match(self, step, q):
        sample = (step * 10).clamp(0, len(self.poses) - 1)
        lo = sample.long()
        target = torch.lerp(
            self.poses[lo],
            self.poses[(lo + 1).clamp_max(len(self.poses) - 1)],
            (sample - lo).unsqueeze(-1),
        )
        squared_error = (q - target).square().sum(-1)
        return torch.exp(-COEFFICIENT * squared_error)

    def joint_only(self, progress, step, q):
        return 0.90 * progress * self.joint_match(step, q)

    def apply(self, head_reward, step, q, contact):
        match = self.joint_match(step, q)
        return torch.where(
            contact, head_reward, head_reward * (1 - SHARE * (1 - match))
        )

    def objective(self, base, joint_only):
        if not joint_only:
            return dict(base, sbto_joint_pose_prior=self.spec)
        if base["impulse_reward"] != dict(
            shape="tanh", delay_ms=200, weight=0.10, beta=4
        ):
            raise ValueError(
                "Joint-only U20 requires the 0.10 first-strike J50 reward with beta 4"
            )
        return dict(
            base,
            reward_weights={
                **base["reward_weights"],
                "timed_head_position": 0.0,
                "sbto_joint_position": 0.90,
            },
            sbto_joint_tracking=dict(
                version="u20_sbto_joint_only_v1",
                training_reference_sha256=self.spec["training_reference_sha256"],
                teacher=self.spec["teacher"],
                joint_order=self.spec["joint_order"],
                reference=self.spec["reference"],
                coefficient_per_rad2=COEFFICIENT,
                formula=f"0.90 * reference_progress * exp(-{COEFFICIENT:g} * sum((q_actual-q_ref)^2))",
                horizon="post-control phase through 380 ms; independent of contact; zero thereafter",
            ),
        )


def apply_to_trainer(source, *, teacher_replay=False, joint_only=False):
    """Apply the opt-in arm to the immutable trainer and its terminal-state audit."""
    if hashlib.sha256(source.encode()).hexdigest() != TRAINER_SHA:
        raise ValueError("Unexpected U20 trainer revision")
    anchor = "    if study and saved_objective is not None and (saved_objective != objective or saved_timing != execution_timing):"
    register = (
        ""
        if teacher_replay
        else f"    objective = joint_prior.objective(objective, {joint_only})\n"
    )
    if joint_only:
        tracked = (
            'joint_prior.joint_only(clock.progress, clock.step, captured["q_rad"])'
        )
        checked = "joint_prior.joint_only(clock.progress[checked_ids], clock.step[checked_ids], env.sim.data.qpos[checked_ids][:, controller.qids[controller.ids]])"
    else:
        tracked = 'joint_prior.apply(tracked, clock.step, captured["q_rad"], env._hammer_first_strike.started)'
        checked = "joint_prior.apply(tracking, clock.step[checked_ids], env.sim.data.qpos[checked_ids][:, controller.qids[controller.ids]], env._hammer_first_strike.started[checked_ids])"
    edits = {
        anchor: "    joint_prior = JointPosePrior(device)\n"
        '    if args.clock_mode != "fixed1" or tracking_budget != .90:\n'
        '        raise ValueError("SBTO pose prior requires the fixed-speed U20 0.90 tracking budget")\n'
        + register
        + anchor,
        '            captured["tracking_reward"] = tracked': '            captured["head_only_reward"] = tracked\n'
        f"            tracked = {tracked}\n"
        '            captured["tracking_reward"] = tracked',
        '            if impulse_owner is None:\n                torch.testing.assert_close(captured["reward"][checked_ids], tracking)': f"            tracking = {checked}\n"
        '            if impulse_owner is None:\n                torch.testing.assert_close(captured["reward"][checked_ids], tracking)',
        '            for name in ("tracking_reward", "impulse_reward",': '            for name in ("head_only_reward", "tracking_reward", "impulse_reward",',
    }
    if teacher_replay:
        # Keep both native checkpoint identity checks. Only the replay's receipt
        # records the alternative scoring arm on a teacher-driven trajectory.
        receipt = "json.dumps(objective, indent=2)"
        edits[receipt] = (
            f"json.dumps(joint_prior.objective(objective, {joint_only}), indent=2)"
        )
    for old, new in edits.items():
        if source.count(old) != 1:
            raise ValueError(f"Unknown joint reward insertion point: {old}")
        source = source.replace(old, new)
    return source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, add_help=False, allow_abbrev=False
    )
    parser.add_argument(
        "--trainer",
        type=Path,
        required=True,
        help="Pinned z1_u22_timed_pair.py in the prepared training stage",
    )
    parser.add_argument(
        "--joint-only",
        action="store_true",
        help="Use 0.90 for achieved joint-pose tracking through reference end",
    )
    args, native_args = parser.parse_known_args()
    trainer = args.trainer.resolve()
    code = apply_to_trainer(trainer.read_text(), joint_only=args.joint_only)
    source_dir = trainer.parent.parent
    os.chdir(source_dir)
    sys.path.insert(0, str(source_dir))
    sys.argv = [str(trainer), *native_args]
    exec(
        compile(code, str(trainer), "exec"),
        dict(__name__="__main__", __file__=str(trainer), JointPosePrior=JointPosePrior),
    )
