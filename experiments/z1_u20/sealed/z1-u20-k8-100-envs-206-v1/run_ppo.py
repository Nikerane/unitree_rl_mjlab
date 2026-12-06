"""Time 100 synchronized iterations of the sealed k=8 warm-start trainer."""
from time import perf_counter
PROCESS_START = perf_counter()
import argparse
import json
import os
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(os.environ["QUALIFIED_STAGE"]) / "pair"))
from ppo_pair import JointPosePrior, initialization, initialize, patch


def timed_learn(runner, output, worlds):
    update = runner.alg.update
    timings = []
    torch.cuda.synchronize()
    start = previous = perf_counter()

    def timed_update(*args, **kwargs):
        nonlocal previous
        result = update(*args, **kwargs)
        torch.cuda.synchronize()
        now = perf_counter()
        timings.append(now - previous)
        previous = now
        return result

    runner.alg.update = timed_update
    runner.learn(100)
    torch.cuda.synchronize()
    end = perf_counter()
    assert len(timings) == 100
    info = dict(worlds=worlds, controls_per_world=24, updates=100,
                startup_s=start-PROCESS_START, end_to_end_loop_s=end-start,
                seconds_to_update_boundaries=timings,
                gpu=torch.cuda.get_device_name(), device_total_bytes=torch.cuda.get_device_properties(0).total_memory,
                peak_pytorch_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_pytorch_reserved_bytes=torch.cuda.max_memory_reserved())
    (output / "benchmark.json").write_text(json.dumps(info,indent=2))


parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
parser.add_argument("--trainer", type=Path, required=True)
args, native = parser.parse_known_args()
trainer = args.trainer.resolve()
code = patch(trainer.read_text())
# Keep the deployed 200-update CaT schedule. Only shorten this timing job and
# allow the extra batch size, with a matching final snapshot and receipt.
for old,new in [
    ('assert not optimizer.state and actual_lr == algorithm.learning_rate == initial_lr',
     'assert not optimizer.state and actual_lr == algorithm.learning_rate and initial_lr == 1e-5\n'
     '        assert actual_lr in (initial_lr, initial_lr * 1.5)'),
    ('budget = dict(budget, ppo_updates=200, final_checkpoint=199)', 'budget = dict(budget, ppo_updates=100, final_checkpoint=99)'),
    ('args.worlds != 1024:', 'args.worlds not in (1024, 2048, 4096):'),
    ('production_worlds=1024, rollout_controls=24', 'production_worlds=training_run["worlds"], rollout_controls=24'),
    ('milestones = (1, 200) if args.u20_screen', 'milestones = (1, 100) if args.u20_screen'),
    ('training_run != {"updates": 200, "smoke": False, "worlds": 1024}',
     'training_run["worlds"] not in (1024, 2048, 4096) or training_run != {"updates": 100, "smoke": False, "worlds": training_run["worlds"]}'),
    ('saved["iter"] != 199 or saved_objective.get("production_updates") != 200',
     'saved["iter"] != 99 or saved_objective.get("production_updates") != 100'),
    ('!= 200 * 1024 * 24', '!= 100 * training_run["worlds"] * 24'),
    ('a complete 200-update checkpoint', 'a complete 100-update checkpoint'),
    ('    runner.learn(updates)', '    assert updates == 100 and not args.smoke and args.clock_mode == "fixed1"\n    timed_learn(runner, args.output, args.worlds)')]:
    assert code.count(old) == 1, old
    code=code.replace(old,new)
os.chdir(trainer.parent.parent)
sys.path.insert(0,str(trainer.parent.parent))
sys.argv=[str(trainer),*native]
exec(compile(code,str(trainer),"exec"), dict(__name__="__main__",__file__=str(trainer),JointPosePrior=JointPosePrior,
    initialization=initialization,initialize=initialize,timed_learn=timed_learn))
