"""Check issued absolute commands, including reset-to-first-action cost and terminal costs."""
import json
import os
import sys
from pathlib import Path
import torch

folder, weight = Path(sys.argv[1]), float(sys.argv[2])
objective = json.loads((folder/"objective.json").read_text())
assert "relative_joint_targets" not in objective
gain = float(sys.argv[3])
assert (gain,weight) == (0.05, 0.002)
assert objective["command_tracking"]["k_tt"] == gain
assert objective["command_tracking"]["effective_cost_coefficient"] == .02 * gain
assert objective["action_rate_penalty"]["weight"] == weight
scale = torch.tensor(objective["position_action_mapping"]["scale_rad"])
rows = torch.load(folder/"tracking.pt", weights_only=True, map_location="cpu")
first = rows[0]
torch.testing.assert_close(first["rate_prior_target_rad"], first["rate_start_q_rad"], atol=1e-6, rtol=0)
prior = first["rate_start_q_rad"]
total = 0.
for row in rows:
    active = row["active"].bool()
    current = row["rate_target_rad"]
    torch.testing.assert_close(row["rate_prior_target_rad"][active], prior[active], atol=1e-6, rtol=0)
    torch.testing.assert_close(row["rate_expected_target_rad"][active], current[active], atol=8e-7, rtol=0)
    slew = objective.get("executed_target_slew", {}).get("max_joint_delta_rad", 0.)
    assert slew == float(os.environ["U20_EXEC_TARGET_CAP"])
    if slew: assert ((current - prior).abs()[active] <= slew + 1e-6).all()
    expected = weight * ((current - prior) / scale).square().sum(-1)
    torch.testing.assert_close(row["rate_cost"][active], expected[active])
    sw = float(os.environ["U20_SPEED_WEIGHT"])
    limit = objective["cat_velocity_limit_rad_s"]
    excess = row["constraint_excess"]["joint_velocity_excess"].clamp_min(0.) / limit
    actual_speed = sw * excess.square().sum(-1)
    torch.testing.assert_close(row["speed_cost"][active], actual_speed[active])
    actual_rtt = (.02 * gain) * (current - row["q_rad"]).square().sum(-1)
    torch.testing.assert_close(row["rtt_cost"][active], actual_rtt[active])
    torch.testing.assert_close(row["reward"][active],
        (row["tracking_reward"] + row["impulse_reward"] - expected - actual_rtt - actual_speed)[active])
    total += float(expected[active].sum())
    prior = current
assert (total > 0) == (weight > 0), total
print(f"Verified executed target history and signed reward, total rate cost {total}")
