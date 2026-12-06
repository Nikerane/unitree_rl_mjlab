"""Verify continuation and true-terminal telemetry before publishing a job result."""

import json
import os
from pathlib import Path
import sys

from scripts.u20_overspeed import LIMIT, PARENT_SAMPLES, PARENT_SHA256, threshold


root, updates = Path(sys.argv[1]), int(sys.argv[2])
mode = os.environ["U20_OVERSPEED_MODE"]
scheduled_smoke = os.environ.get("U20_OVERSPEED_SCHEDULED_SMOKE") == "1"
strict_smoke = updates == 1 and not scheduled_smoke
initial = json.loads((root / "fresh-initial.json").read_bytes())
ledger = json.loads((root / "overspeed-training.json").read_bytes())
assert initial["parent_sha256"] is PARENT_SHA256 is None
adam = json.loads((root / "first-adam.json").read_bytes())
assert adam == dict(initial_lr=1e-5, actual_lr=1e-5, schedule="adaptive", target_kl=.01, completed_updates=0)
assert len((root / "first-rollout-actions.txt").read_text().strip()) == 64
assert initial["normalizer_samples"] == json.loads((root / "update-zero.json").read_text())["normalizer_counts"]
assert len(ledger) == updates
for i, row in enumerate(ledger):
    assert row["reference_threshold_rad_s"] == threshold(i, strict_smoke)
    assert 0 <= row["opening_zero_terminated"] <= row["opening_terminated"] <= row["terminated"]
    assert row["terminated"] == (row["scheduled_violations"] if mode == "terminate" else 0)
    assert 0 <= row["scheduled_violations"] <= row["target_violations"] <= row["controls"]
if mode == "terminate" and strict_smoke:
    assert ledger[0]["reference_threshold_rad_s"] == LIMIT and ledger[0]["terminated"] > 0
if mode == "terminate" and scheduled_smoke:
    assert 0 < ledger[0]["terminated"] < ledger[0]["controls"]
