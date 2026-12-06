"""Verify the executed objective, exposure and applied CaT on the PPO rollout."""
import json
import math
import os
import sys
from pathlib import Path

from scripts.u20_constraint_screen import ceiling, LIMITS
from scripts.soft_command_rate import combined_ceiling

folder = Path(sys.argv[1])
arm, beta, index, updates = sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
def read(name):
    return json.loads((folder / name).read_text())

q = read("qualified.json")
obj, counts = q["objective"], q["checked_terminal_transitions"]
gain, rate_weight = map(float, sys.argv[6:8])
assert (gain,rate_weight) == (0.05, 0.002)
assert obj["command_tracking"]["k_tt"] == gain
assert obj["command_tracking"]["effective_cost_coefficient"] == .02 * gain
assert math.isfinite(counts["rtt_cost_sum"]) and (counts["rtt_cost_sum"] > 0 if gain else counts["rtt_cost_sum"] == 0)
assert obj["action_rate_penalty"]["weight"] == rate_weight
assert obj.get("executed_target_slew", {}).get("max_joint_delta_rad", 0.) == float(os.environ["U20_EXEC_TARGET_CAP"])
assert math.isfinite(counts["action_rate_cost_sum"]) and (counts["action_rate_cost_sum"] > 0) == (rate_weight > 0)
sw = float(os.environ["U20_SPEED_WEIGHT"])
assert obj.get("speed_excess_penalty", {}).get("weight", 0.) == sw
assert math.isfinite(counts["speed_cost_sum"]) and (counts["speed_cost_sum"] > 0) == (sw > 0)
exp = read("exposure.json")
history = read("constraint-training.json")
start, end = LIMITS[arm]
worlds = exp["training_run"]["worlds"]
assert q["updates"] == updates and obj["seed"] == int(os.environ["U20_TRAINING_SEED"]) and index == 1
assert obj["reward_weights"] == {"timed_head_position": 0.0, "sbto_joint_position": .9, "first_J50": .1}
assert obj["undiscounted_episode_reward_cap"] == 1.
assert obj["impulse_reward"] == dict(weight=.1, beta=beta, shape="tanh", delay_ms=200)
assert obj["impulse_contact_gate"] == "first_physical_nail_top"
assert obj["production_updates"] == 200 and obj["final_checkpoint"] == 199
assert obj["constraint_arm"] == arm and obj["cat_constraint"] == "combined"
assert obj["cat_p_max"] == end and obj["cat_start_p"] == start
assert obj["binary_return_cutoff"] == (arm == "hard")
assert obj["cat_peak_torque_limits_nm"] == [42.87,89.25,45.34,34.2,38.43,10.37]
assert obj["cat_impulse_limits_nms"] == [.369,.246,.738,.369,.246,.0164]
assert obj["cat_velocity_limit_rad_s"] == 3.1415 and obj["gain_mode"] == "fixed"
assert obj["training_reference"]["ids"] == exp["bank_ids"] == ["U20"]
assert exp["transitions"] == [updates * worlds * 24] and counts["cat_world_steps"] == updates * worlds * 24
if end > 0:
    # Each live cold-smoke substep already checks CaT probability against actual excess.
    # Bounded position targets can produce a full cold rollout within every physical cap.
    assert 0 <= counts["cat_nonzero_steps"] <= counts["cat_world_steps"]
else:
    assert (counts["cat_nonzero_steps"] > 0) == (end > 0)
command_caps = history["command_ceiling_history"]
assert 0 <= counts["cat_max_delta"] <= max(history["pmax_by_update"]) + 1e-7
startup_mode = obj["command_rate_cat"]["startup"]["combine"]
graded = obj["velocity_cat_normalization"]["startup"]["rational_scale_rad_s"] is not None
assert sw == 0.
def velocity_upper_bound(t):
    return 1. if graded else ceiling(arm, t, updates)
assert history["pmax_by_update"] == [combined_ceiling(max(.50, velocity_upper_bound(t)), command_caps[t], startup_mode)
                                    for t in range(updates)]
rows = history["counts_by_update"]
assert len(rows) == updates and all(len(row) == len(history["columns"]) for row in rows)
# Raw credit sums float32 world rewards; survival-weighted credit sums in float64.
def same_credit(credited, raw):
    return math.isclose(credited, raw, rel_tol=2e-6, abs_tol=1e-8)

assert all(math.isfinite(credited) and math.isfinite(raw) and min(credited, raw) >= 0
           and (credited <= raw or same_credit(credited, raw))
           for credited, raw in (row[2:4] for row in rows))
if arm == "hard":
    assert sum(row[5] for row in rows) == counts["cat_nonzero_steps"]
elif arm in ("off", "lag"):
    assert all(same_credit(row[2], row[3]) and row[6] == 0 for row in rows)
applied = history["applied_peak_and_subceiling_count_by_update"]
assert len(applied) == updates
assert all(0 <= peak <= cap + 1e-7 and fractionals >= 0
           for (peak, fractionals), cap in zip(applied, history["pmax_by_update"]))
if updates == 2:
    expected = LIMITS[arm]
    assert (start, end) == expected
    assert (sum(count for _, count in applied) > 0) == (end > 0)
    assert (max(peak for peak, _ in applied) > 0) == (end > 0)
    assert counts["positive_impulse_steps"] > 0
    if arm == "hard":
        assert counts["hard_cutoff_without_reset"] > 0
if arm == "lag":
    log = read("lag-training.json")
    assert len(log) == updates and obj["ppo_lagrangian"]["cat_applied"] == 0.
    assert obj["ppo_lagrangian"]["budgets"] == [6.05, 1.26, 0.05]
    assert all(len(entry["multipliers"]) == 3 and entry["cost_value_loss"] >= 0 for entry in log)
    if updates >= 2:
        assert any(entry["completed_episodes"] > 0 for entry in log)
        assert any(entry["multipliers"] != entry["multipliers_before"] for entry in log)

rsi = read("reference-starts.json")
sampler_cfg = obj["reference_state_initialization"]
zero_share = float(os.environ["U20_EXACT_ZERO_SHARE"])
assert sampler_cfg["training"] == ("half_zero_half_uniform_precontact_IK" if zero_share else "uniform_precontact_IK")
assert obj["reference_state_initialization"]["evaluation"] == "frame_zero"
assert rsi["evaluation_start_frame"] == 0 and len(rsi["counts_by_physics_frame"]) == 171
assert sum(rsi["counts_by_physics_frame"][85:]) > 0 and sum(rsi["counts_by_physics_frame"][:85]) > 0
if zero_share:
    assert rsi["frame_zero_probability"] == sampler_cfg["frame_zero_probability"] == .5+.5/171
    if updates == 200:
        counts = rsi["counts_by_physics_frame"]
        assert .48 < counts[0] / sum(counts) < .53
else:
    assert rsi["probability_per_frame"] == sampler_cfg["probability_per_frame"] == 1/171
if updates == 200:
    assert min(rsi["counts_by_physics_frame"]) > 0

# Executed as part of the frozen check_training.py, with its verified inputs in scope.
assert not obj['binary_return_cutoff']
assert obj['overspeed_continuation']['mode'] == os.environ['U20_OVERSPEED_MODE']
assert obj['cat_family_ceiling_final'] == [end, .50, .50]
assert obj['cat_family_ceiling_start'] == [start,.5,.5]
assert obj['cat_first_final_ceiling_rollout'] == (159 if arm.startswith("speedramp") else 0)
assert obj['cat_family_order'] == history['family_names'] == ['velocity','impulse','peak_torque']
assert history['family_caps_by_rollout'] == [[velocity_upper_bound(t),.5,.5] for t in range(updates)]
if updates == 200 and arm.startswith("speedramp") and not graded:
    speeds = [caps[0] for caps in history['family_caps_by_rollout']]
    assert speeds.index(end)==159 and speeds[159:]==[end]*41
    assert math.isclose(sum(speeds)/200,(80*(.05+end)+40*end)/200,abs_tol=1e-12)
family_history=history['family_by_rollout']
assert len(family_history)==updates
for i,families in enumerate(family_history):
    strict_count = 0
    strict_sum = 0.
    any_ties = False
    for name,cap,values in zip(history['family_names'],history['family_caps_by_rollout'][i],families):
        m=dict(zip(history['family_columns'],values)); n=24*worlds
        assert all(math.isfinite(x) and x >= 0 for x in values)
        assert m['strict_winner']+m['positive_tied_winner']+m['positive_masked']==m['positive']<=n
        assert m['strict_subceiling'] <= m['positive'] and m['maximum'] <= cap+1e-7
        assert m['sum'] <= (cap+1e-7)*m['positive']
        strict_count += m['strict_winner']; strict_sum += m['applied_delta_when_strict']
        any_ties |= m['positive_tied_winner'] > 0
    assert strict_count <= n
    applied_sum = sum(b[5] for b in history["command_credit_by_rollout"][i])
    assert strict_sum <= applied_sum or math.isclose(strict_sum, applied_sum, rel_tol=3e-6, abs_tol=1e-7)
    if not any_ties: assert math.isclose(strict_sum,applied_sum,rel_tol=3e-6,abs_tol=1e-7)

phase=history['phase_by_rollout']
assert len(phase)==updates
for i,stages in enumerate(phase):
    assert len(stages)==5 and sum(n for n,_,_ in stages)==24*worlds
    assert all(0<=a<=n and math.isfinite(s) and 0<=s<=(history['pmax_by_update'][i]+1e-6)*a for n,a,s in stages)
    assert math.isclose(sum(s for _,_,s in stages),rows[i][6],rel_tol=3e-6,abs_tol=1e-7)
assert sum(a for stages in phase for _,a,_ in stages)==q['checked_terminal_transitions']['cat_nonzero_steps']
if updates==200:
    assert all(sum(stages[j][0] for stages in phase)>0 for j in (0,1,2))
    # Contact may disappear in a collapsed policy. Retain the measured zeros.
    assert sum(count for _,count in applied)>0
