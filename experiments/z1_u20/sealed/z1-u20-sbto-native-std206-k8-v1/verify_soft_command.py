"""Verify the exact change in applied CaT and publish opening-control counts."""

import json
import math
import os
from pathlib import Path
import sys

import torch

from scripts.soft_command_rate import BINS, COLUMNS, LIMIT_RAD_S, STARTUP_CONTROLS, startup_ceiling


mode, folder, updates = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
objective = json.loads((folder / "objective.json").read_text())
config = objective["command_rate_cat"]
final = float(os.environ["U20_COMMAND_RATE_PMAX"])
startup_mode = os.environ["U20_STARTUP_AGGREGATION"]
startup_scale = float(os.environ["U20_STARTUP_SCALE"])
assert objective["velocity_cat_normalization"]["startup"] == dict(
    controls=STARTUP_CONTROLS, rational_scale_rad_s=startup_scale or None, ceiling=1. if startup_scale else .90)
assert objective["fresh_initial_learning_rate"] == 1e-5
assert objective["velocity_cat_normalization"]["mode"] == "fixed_excess_scale"
assert config["startup"]["combine"] == startup_mode
assert config["startup"]["controls"] == STARTUP_CONTROLS and config["startup"]["final_pmax"] == .50
assert config["threshold_rad_s"] == LIMIT_RAD_S and config["period_s"] == .020
assert config["final_pmax"] == config["start_pmax"] == final
assert not config["hard_target_clamp"] and "executed_target_slew" not in objective
if mode == "train":
    history = json.loads((folder / "constraint-training.json").read_text())
    credit = history["command_credit_by_rollout"]
    assert history["command_bins"] == list(BINS) and history["command_columns"] == list(COLUMNS)
    assert history["command_ceiling_history"] == [startup_ceiling(t, updates) for t in range(updates)]
    assert len(credit) == updates
    for caps, rows, counts in zip(history["command_ceiling_history"], credit, history["counts_by_update"], strict=True):
        assert len(rows) == len(BINS)
        assert math.isclose(sum(row[6] for row in rows), counts[6], rel_tol=3e-6, abs_tol=1e-7)
        for n, crossing, positive, strict, increased, physical, applied in rows:
            assert 0 <= strict <= positive <= crossing <= n
            assert 0 <= increased <= strict * caps + 1e-6
            assert math.isclose(physical + increased, applied, rel_tol=3e-6, abs_tol=1e-7)
            if not caps:
                assert strict == positive == increased == 0
    if updates == 200:
        assert all(sum(rollout[i][0] for rollout in credit) > 0 for i in range(len(BINS)))
else:
    assert mode == "eval"
    trace = torch.load(folder / "tracking.pt", weights_only=True, map_location="cpu")
    for step in trace:
        active = step["active"].bool()
        velocity = step["cat_delta_candidates"]["velocity"]
        excess = step["constraint_excess"]["joint_velocity_excess"]
        expected_velocity = excess.clamp(0., 1.).amax(-1) * step["active_ceiling"]
        if startup_scale:
            magnitude = excess.clamp_min(0.).amax(-1)
            mapped = magnitude / (startup_scale + magnitude)
            expected_velocity = torch.where(step["step"] <= STARTUP_CONTROLS, mapped, expected_velocity)
        torch.testing.assert_close(velocity[active], expected_velocity[active], rtol=2e-6, atol=1e-7)
        expected_cap = torch.where((step["step"] <= STARTUP_CONTROLS) & bool(startup_scale),
                                   1., step["active_ceiling"])
        torch.testing.assert_close(step["effective_velocity_ceiling"][active], expected_cap[active])
        rate = (step["rate_target_rad"] - step["rate_prior_target_rad"]).abs() / .020
        torch.testing.assert_close(step["command_rate_rad_s"][active], rate[active])
        startup = step["step"] <= STARTUP_CONTROLS
        torch.testing.assert_close(step["command_is_startup"][active], startup[active])
        caps = torch.where(startup, rate.new_tensor(.50), rate.new_tensor(final))
        torch.testing.assert_close(step["command_rate_pmax"][active], caps[active])
        normalizer = step["command_rate_normalizer_rad_s"]
        # The issued-target identity is checked above. Reuse the float32 rate
        # that entered CaT so a small normalizer cannot amplify CPU/GPU rounding.
        expected = caps * ((step["command_rate_rad_s"] - LIMIT_RAD_S) / normalizer).clamp(0., 1.).amax(-1)
        command = step["command_delta_candidate"]
        physical = step["cat_delta_without_command"]
        applied = step["cat_delta_applied"]
        torch.testing.assert_close(command[active], expected[active])
        expected_delta = torch.maximum(command, physical)
        if startup_mode == "survival":
            expected_delta = torch.where(startup, 1. - (1. - command) * (1. - physical), expected_delta)
        torch.testing.assert_close(applied[active], expected_delta[active], rtol=2e-6, atol=1e-7)
    first = trace[0]
    torch.testing.assert_close(first["rate_prior_target_rad"], first["rate_start_q_rad"], atol=1e-6, rtol=0.)
    peak = first["command_rate_rad_s"].amax(-1)
    increase = first["cat_delta_applied"] - first["cat_delta_without_command"]
    data = dict(attempts=peak.numel(), threshold_crossings=int((peak > LIMIT_RAD_S).sum()),
                peak_rad_s=float(peak.max()), median_rad_s=float(peak.median()),
                strict_increase=int((increase > 0).sum()), mean_increase=float(increase.mean()),
                max_increase=float(increase.max()))
    (folder / "opening-command-cat.json").write_text(json.dumps(data, allow_nan=False) + "\n")
