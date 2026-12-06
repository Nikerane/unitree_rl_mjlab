import json
import os
from pathlib import Path
import sys

folder = Path(sys.argv[1])
worlds = int(sys.argv[2])
baseline = Path(os.environ["QUALIFIED_STAGE"]) / "runs/warm-206/train"

def read(name, path=folder):
    return json.loads((path / name).read_bytes())

baseline_objective = read("objective.json", baseline)
baseline_objective.update(production_updates=100, final_checkpoint=99, production_worlds=worlds)
q = read("qualified.json")
assert q["objective"] == baseline_objective == read("objective.json")
assert q["updates"] == 100
assert read("first-live-sampling.json")["std"] == read("first-live-sampling.json", baseline)["std"]
assert read("exposure.json")["transitions"] == [100 * 24 * worlds]
assert q["checked_terminal_transitions"]["cat_world_steps"] == 100 * 24 * worlds
assert q["checked_terminal_transitions"]["action_rate_cost_sum"] > 0
assert q["checked_terminal_transitions"]["rtt_cost_sum"] > 0
assert len(read("overspeed-training.json")) == len(read("benchmark.json")["seconds_to_update_boundaries"]) == 100
assert (folder / "model_99.pt").stat().st_size > 0
