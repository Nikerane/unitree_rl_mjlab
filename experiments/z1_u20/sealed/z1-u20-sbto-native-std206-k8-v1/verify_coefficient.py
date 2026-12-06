"""Verify the sole objective change and compare the actual initialized models."""
import json
from pathlib import Path
import sys

treatment, baseline = map(Path, sys.argv[1:])
def load(p, name):
    return json.loads((p / name).read_text())

assert load(treatment, "fresh-initial.json") == load(baseline, "fresh-initial.json")
assert load(treatment, "first-adam.json") == load(baseline, "first-adam.json")
assert load(treatment, "first-live-sampling.json")["std"] == load(baseline, "first-live-sampling.json")["std"]
a, b = [load(p, "objective.json") for p in (baseline, treatment)]
spec = a["sbto_joint_tracking"]
assert spec["coefficient_per_rad2"] == 5.0 and "-5 *" in spec["formula"]
spec["coefficient_per_rad2"] = 8.0
spec["formula"] = spec["formula"].replace("-5 *", "-8 *")
assert a == b, [k for k in a if a[k] != b[k]]
