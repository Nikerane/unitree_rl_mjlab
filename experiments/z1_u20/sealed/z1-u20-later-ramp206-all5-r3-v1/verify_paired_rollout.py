"""Verify pre-learning first actions and quantify later numerical divergence."""

import json
from pathlib import Path
import sys

import torch


receipt = Path(sys.argv[1])
files = [receipt / f"first-update-{arm}-206" / "first-rollout-actions.pt" for arm in ("constant", "ramp")]
a, b = [torch.load(path, map_location="cpu", weights_only=True) for path in files]
assert a.shape == b.shape and a.ndim == 3 and a.shape[:2] == (24, 128)
assert torch.isfinite(a).all() and torch.isfinite(b).all()
error = (a - b).abs()
per_control = error.amax(dim=(1, 2))
report = dict(shape=list(a.shape), first_control_max_abs=float(per_control[0]),
              first_control_exact=torch.equal(a[0], b[0]),
              max_abs_by_control=per_control.tolist(), same_coordinate_fraction=float((a == b).float().mean()))
(receipt / "paired-rollout-actions.json").write_text(json.dumps(report, allow_nan=False) + "\n")
torch.testing.assert_close(a[0], b[0], atol=8e-6, rtol=0.)
