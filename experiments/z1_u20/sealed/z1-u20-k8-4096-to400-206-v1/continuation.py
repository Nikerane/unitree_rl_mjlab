"""Continue the pinned 4096-world policy from update 100 and save updates 200 and 400."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(os.environ["QUALIFIED_STAGE"]) / "pair"))
from ppo_pair import JointPosePrior, initialization, patch

SOURCE_HASH = "5d1365b5ebaf3bb8134a7831cd693ecdb11d8ca84c083a3e79054fbf339d0d2a"

def restore(runner, output, objective, execution_timing):
    path = Path(os.environ["SOURCE_CHECKPOINT"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SOURCE_HASH
    state = torch.load(path, map_location="cpu", weights_only=False)
    info = runner.load(str(path), strict=True, map_location=runner.device)
    assert info["training_run"] == dict(updates=100, worlds=4096, smoke=False)
    assert info["execution_timing"] == execution_timing
    assert dict(info["optimized_objective"], production_updates=400, final_checkpoint=399) == objective
    alg = runner.alg
    for name in ("actor", "critic"):
        for key, actual in getattr(alg, name).state_dict().items():
            assert torch.equal(actual.cpu(), state[name + "_state_dict"][key]), (name, key)
    loaded = alg.optimizer.state_dict()
    expected = state["optimizer_state_dict"]
    assert loaded["param_groups"] == expected["param_groups"] and loaded["state"].keys() == expected["state"].keys()
    for i, moments in loaded["state"].items():
        for key, value in moments.items():
            assert torch.equal(value.cpu(), expected["state"][i][key]), (i, key)
    alg.learning_rate = alg.optimizer.param_groups[0]["lr"]
    assert alg.schedule == "adaptive" and alg.desired_kl == .01
    assert runner.current_learning_iteration == state["iter"] == 99
    runner.current_learning_iteration = 100
    spec = initialization()
    offsets = [spec["actor_normalizer_samples"], spec["critic_normalizer_samples"]]
    counts = [int(net.obs_normalizer.count) for net in (alg.actor,alg.critic)]
    assert counts == [offset + 100*4096*24 for offset in offsets]
    receipt = dict(source_sha256=SOURCE_HASH, source_updates=100, learning_rate=alg.learning_rate,
                   restored_normalizer_counts=counts, optimizer_steps=sorted({int(v["step"]) for v in loaded["state"].values()}),
                   simulator_reset=True, saved_environment_keys=sorted(info["env_state"]), new_updates=300)
    assert receipt["optimizer_steps"] == [2000]
    (output / "continuation.json").write_text(json.dumps(receipt,indent=2))
    return offsets

def build(source):
    source = patch(source)
    edits = [
        ('budget = dict(budget, ppo_updates=200, final_checkpoint=199)', 'budget = dict(budget, ppo_updates=400, final_checkpoint=399)'),
        ('args.worlds != 1024:', 'args.worlds != 4096:'),
        ('if (training_run != {"updates": 200, "smoke": False, "worlds": 1024}', 'completed = training_run["updates"]\n                    if (completed not in (200, 400) or training_run != {"updates": completed, "smoke": False, "worlds": 4096}'),
        ('saved["iter"] != 199 or saved_objective.get("production_updates") != 200', 'saved["iter"] != completed - 1 or saved_objective.get("production_updates") != 400'),
        ('!= 200 * 1024 * 24','!= completed * 4096 * 24'),
        ('a complete 200-update checkpoint','an update-200 or update-400 checkpoint from this continuation'),
        ('production_worlds=1024, rollout_controls=24','production_worlds=4096, rollout_controls=24'),
        ('index = control_index // 24','index = min(199, 100 + control_index // 24)'),
        ('threshold(control_index // 24, strict_stop_smoke)','threshold((0 if args.evaluate else 100) + control_index // 24, strict_stop_smoke)'),
        ('milestones = (1, 200) if args.u20_screen','milestones = (200, 400) if args.u20_screen'),
        ('assert control_index == updates * 24 and len(cap_history) == len(credit_history) == updates','assert control_index == 300 * 24 and len(cap_history) == len(credit_history) == 300'),
        ('sum(counts["transitions"]) != args.worlds * 24 * updates','sum(counts["transitions"]) != args.worlds * 24 * 300'),
        ('training_run=training_run, **counts)', 'training_run=training_run, segment_start_update=100, segment_updates=300, **counts)'),
    ]
    for old,new in edits:
        assert source.count(old) == 1, old
        source = source.replace(old,new)
    start = source.index('    assert runner.current_learning_iteration == 0')
    stop = source.index('    runner.learn(updates)', start) + len('    runner.learn(updates)')
    return source[:start] + """    initial_counts = restore(runner, args.output, objective, execution_timing)
    wrapped.reset()
    runner.learn(300)""" + source[stop:]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--trainer", type=Path, required=True)
    parsed, args = parser.parse_known_args()
    file = parsed.trainer.resolve()
    os.chdir(file.parent.parent)
    sys.path.insert(0, str(file.parent.parent))
    sys.argv = [str(file), *args]
    exec(compile(build(file.read_text()),str(file),"exec"), dict(__name__="__main__", __file__=str(file),
         initialization=initialization, JointPosePrior=JointPosePrior, restore=restore))
