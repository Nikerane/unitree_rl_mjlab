"""Verify the actor is the only initialization difference at update zero."""
import json
from pathlib import Path
import sys
import torch

root = Path(sys.argv[1])
def read(arm, filename):
    return json.loads((root / f"first-update-{arm}-206" / filename).read_text())

w, f = [read(a, "fresh-initial.json") for a in ("warm", "fresh")]
assert w["actor"] != f["actor"] and w["critic"] == f["critic"]
assert w["normalizer_samples"] == [4862, 0] and f["normalizer_samples"] == [0, 0]
assert read("warm", "first-adam.json") == read("fresh", "first-adam.json")
for arm in ("fresh", "warm"):
    meta = read(arm, "update-zero.json")
    live = read(arm, "first-live-sampling.json")
    assert meta["arm"] == arm and meta["initial_std"] == [0.3] * 12 + [1.0]
    torch.testing.assert_close(torch.tensor(live["std"]), torch.tensor(meta["initial_std"]), rtol=0, atol=0)
    assert live["worlds"] == 128 and .75 < live["first_six_standardized_noise_rms"] < 1.25
assert read("warm","update-zero.json")["probe_max_abs_error"] <= 2e-5
