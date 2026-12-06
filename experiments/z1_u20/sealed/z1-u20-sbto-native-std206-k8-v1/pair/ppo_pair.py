"""Start the matched PPO arms in the pinned fixed-impedance U20 runner."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from tensordict import TensorDict

from sbto_pose_reward import JointPosePrior, apply_to_trainer

HERE = Path(__file__).resolve().parent
WARM_SHA = "184c9df5a66b5afc6285e2f5ea8bfa8ce4f525bf098a3992bd1d84e007769eff"
NATIVE_STD = [0.3] * 12 + [1.0]


def initialization():
    arm = os.environ["U20_PPO_ARM"]
    if arm not in ("warm", "fresh"):
        raise ValueError(f"Unknown actor initialization {arm}")
    warm = arm == "warm"
    return dict(arm=arm, actor_checkpoint_sha256=WARM_SHA if warm else None,
                actor_normalizer_samples=4862 if warm else 0, critic_normalizer_samples=0,
                initial_std=NATIVE_STD, critic="fresh", optimizer="fresh", online_updates=0)


@torch.no_grad()
def initialize(algorithm, mapping, output):
    spec = initialization()
    actor = algorithm.actor
    if spec["arm"] == "warm":
        path = HERE / "warm-actor.pt"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == WARM_SHA
        state = torch.load(path, weights_only=True, map_location="cpu")
        assert state["format"] == "z1_u20_cloned_actor_v1" and state["online_updates"] == 0
        assert state["position_mapping"] == mapping.metadata() and state["actor_observation_width"] == 57
        actor.load_state_dict(state["actor_state_dict"], strict=True)
    dist = actor.distribution
    assert dist.mode == "independent" and dist.std_param.requires_grad
    scales = dist.std_param.new_tensor(NATIVE_STD)
    torch.testing.assert_close(dist.std_param, scales, rtol=0, atol=0)
    with np.load(HERE / "mean-probe.npz", allow_pickle=False) as data:
        raw = scales.new_tensor(data["observation"])
        obs = TensorDict({"actor": raw}, batch_size=raw.shape[:1])
        mode_after = actor(obs)
        error = None
        if spec["arm"] == "warm":
            target = scales.new_tensor(data["action"])
            error = float((mode_after[:, :6] - target).abs().max())
            torch.testing.assert_close(mode_after[:, :6], target, rtol=0, atol=2e-5)
    counts = [int(model.obs_normalizer.count) for model in (actor, algorithm.critic)]
    assert counts == [spec["actor_normalizer_samples"], 0]
    (output / "update-zero.json").write_text(json.dumps(dict(spec, probe_actions=mode_after.tolist(),
            probe_max_abs_error=error, normalizer_counts=counts), indent=2))
    original_act = algorithm.act

    def first_act(*args, **kwargs):
        sampled = original_act(*args, **kwargs)
        torch.testing.assert_close(dist.std, scales.expand_as(dist.std), rtol=0, atol=0)
        assert torch.isfinite(sampled).all()
        noise = (sampled - dist.mean)[:, :6] / scales[:6]
        (output / "first-live-sampling.json").write_text(json.dumps(dict(
            worlds=len(sampled), std=dist.std[0].tolist(),
            first_six_standardized_noise_rms=float(noise.square().mean().sqrt()))))
        algorithm.act = original_act
        return sampled

    algorithm.act = first_act
    return counts


def patch(source):
    source = apply_to_trainer(source, joint_only=True)
    objective_anchor = "    if study and saved_objective is not None and (saved_objective != objective or saved_timing != execution_timing):"
    actor_anchor = "    initial = u20_overspeed.models_receipt(runner.alg)"
    changes = {
        objective_anchor: '    objective["ppo_initialization"] = initialization()\n'
            '    if initialization()["arm"] == "warm":\n'
            '        objective["overspeed_continuation"]["initialization"] = "supervised_actor_fresh_critic"\n' + objective_anchor,
        actor_anchor: "    initial_counts = initialize(runner.alg, position_mapping, args.output)\n" + actor_anchor,
        'assert initial["normalizer_samples"] == [u20_overspeed.PARENT_SAMPLES] * 2':
            'assert initial["normalizer_samples"] == initial_counts',
        'if counts[0] != counts[1]:': 'if counts[0] - initial_counts[0] != counts[1] - initial_counts[1]:',
        'samples = counts[0] - u20_overspeed.PARENT_SAMPLES': 'samples = counts[1] - initial_counts[1]',
        'normalizer_count=counts[0], rollout_controls=24,': 'normalizer_count=samples, actor_normalizer_count=counts[0], rollout_controls=24,',
        'for state in before_normalizers.values():': 'for name, state in before_normalizers.items():',
        '!= u20_overspeed.PARENT_SAMPLES + training_run["updates"]': '!= initialization()[name + "_normalizer_samples"] + training_run["updates"]',
    }
    for old, new in changes.items():
        if source.count(old) != 1:
            raise ValueError(f"Pinned runner missing unique anchor {old}")
        source = source.replace(old, new)
    return source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--trainer", type=Path, required=True)
    args, native_args = parser.parse_known_args()
    trainer = args.trainer.resolve()
    code = patch(trainer.read_text())
    os.chdir(trainer.parent.parent)
    sys.path.insert(0, str(trainer.parent.parent))
    sys.argv = [str(trainer), *native_args]
    exec(compile(code, str(trainer), "exec"), dict(__name__="__main__", __file__=str(trainer),
         JointPosePrior=JointPosePrior, initialization=initialization, initialize=initialize))
