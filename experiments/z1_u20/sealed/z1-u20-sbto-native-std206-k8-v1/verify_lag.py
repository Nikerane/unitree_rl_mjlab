"""Recompute the mixed-start dual history and independently verify canonical evaluation costs."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

FAMILIES = ("velocity", "impulse", "peak_torque")
BUDGET = (6.05, 1.26, 0.05)


def read(path):
    return json.loads(path.read_text())


def contract(obj):
    m = obj["ppo_lagrangian"]
    assert m["schema"] == "z1_u20_absolute_rsi_three_cost_lee2023_v1"
    assert tuple(m["channels"]) == FAMILIES and tuple(m["budgets"]) == BUDGET
    assert (m["gamma"], m["gae_lambda"], m["dual_lr"], m["dual_raw_init"]) == (.99,.95,.01,-1.3)
    assert (m["ppo_clip_epsilon"], m["cost_advantage_standardization_epsilon"],
            m["strict_physical_excess_above"], m["cat_applied"]) == (.2,1e-8,0.,0.)
    assert obj["actor_width"] == obj["critic_width"] == 57
    assert "relative_joint_targets" not in obj and obj["reference_state_initialization"]["zero_branch_probability"] == .5
    assert obj["reference_clock"]["mode"] == "fixed1"
    assert obj["gain_mode"] == "fixed" and obj["constraint_arm"] == "lag"
    assert obj["impulse_reward"] == dict(weight=.1, beta=4., shape="tanh", delay_ms=200)
    assert obj["cat_peak_torque_limits_nm"] == [42.87,89.25,45.34,34.2,38.43,10.37]
    assert obj["cat_impulse_limits_nms"] == [.369,.246,.738,.369,.246,.0164]
    assert obj["cat_velocity_limit_rad_s"] == 3.1415
    return m


def training(folder, updates):
    obj = read(folder/"qualified.json")["objective"]
    m = contract(obj)
    hist = read(folder/"lag-training.json")
    assert [row["update"] for row in hist] == list(range(1, updates+1))
    # Rebuild the three independent Adam moments from the closed physical episodes.
    raw = torch.nn.Parameter(torch.full((3,), m["dual_raw_init"]))
    optimizer = torch.optim.Adam([raw], lr=m["dual_lr"])
    budget = torch.tensor(BUDGET)
    for row in hist:
        torch.testing.assert_close(torch.nn.functional.softplus(raw), torch.tensor(row["multipliers_before"]), rtol=2e-5, atol=1e-6)
        if row["completed_episodes"]:
            observed = torch.tensor(row["completed_mean"])
            assert (observed >= 0).all() and torch.isfinite(observed).all()
            optimizer.zero_grad()
            loss = -(raw * (observed-budget)).sum()
            loss.backward()
            optimizer.step()
        else:
            assert row["completed_mean"] is None
        torch.testing.assert_close(torch.nn.functional.softplus(raw), torch.tensor(row["multipliers"]), rtol=2e-5, atol=1e-6)
    cp = folder/f"model_{updates-1}.pt"
    snap = torch.load(cp, map_location="cpu", weights_only=False)
    state = snap["hammer_cmdp"]
    assert snap["infos"]["optimized_objective"] == obj and state["contract"] == m
    torch.testing.assert_close(state["dual_raw"], raw.detach(), rtol=2e-5, atol=1e-6)
    assert all(state["critics"][f"{j}.mlp.0.weight"].shape == (128,57) for j in range(3))
    assert len(state["optimizer"]["state"]) == 12
    if updates >= 2:
        assert any(row["completed_episodes"] for row in hist)
        assert any(row["multipliers"] != row["multipliers_before"] for row in hist)
    return dict(clock=obj["reference_clock"]["mode"], updates=updates, budgets=m["budgets"],
                completed=sum(row["completed_episodes"] for row in hist),
                last_episode_cost=hist[-1]["completed_mean"], final_multipliers=hist[-1]["multipliers"],
                independent_adam_replay=True, checkpoint_sha256=hashlib.sha256(cp.read_bytes()).hexdigest())


def evaluation(folder):
    obj = read(folder/"objective.json")
    contract(obj)
    protocol = read(folder/"evaluation-protocol.json")
    assert protocol["policy_actions"] == "mean" and protocol["evaluation_seed"] == 2026110203
    assert protocol["physics_dt_s"] == .002 and protocol["policy_dt_s"] == .02
    assert protocol["decimation"] == 10 and protocol["controller"]["pd_dt_s"] == .002
    rows = torch.load(folder/"tracking.pt", weights_only=True, map_location="cpu")
    def field(name):
        return torch.stack([row[name] for row in rows])
    active = field("active").bool()
    step = field("step")
    assert active.shape[1] == 32 and (active[0] & (step[0] == 1)).all()
    assert not ((~active[:-1]) & active[1:]).any()
    assert not field("cat_delta_applied")[active].any()
    gamma = .99 ** (step.double()-1)
    records = {}
    for family, signal, limit in zip(FAMILIES,
            ("joint_speed_peak_rad_s","joint_load_nms","joint_peak_transmitted_torque_nm"),
            (3.1415,obj["cat_impulse_limits_nms"],obj["cat_peak_torque_limits_nm"])):
        measured = field(signal)
        caps = measured.new_tensor(limit)
        signed = torch.stack([row["constraint_excess"][f"joint_{family}_excess"] for row in rows])
        torch.testing.assert_close((measured-caps)[active], signed[active], rtol=1e-5, atol=1e-5)
        crossing = (measured > caps).any(-1) & active
        assert torch.equal((signed>0).any(-1) & active, crossing)
        records[family] = dict(mean_discounted_count=float((gamma*crossing).sum(0).mean()),
                               active_control_fraction=float(crossing.sum()/active.sum()),
                               affected_episodes=int(crossing.any(0).sum()))
    native = field("terminated").bool() | field("truncated").bool()
    reason = field("contact_termination").bool() | field("time_out").bool()
    assert torch.equal(native[active], reason[active])
    assert torch.equal(active[:-1] & ~native[:-1], active[1:])
    assert not (active[-1] & ~native[-1]).any()
    return dict(clock=obj["reference_clock"]["mode"], attempts=32,
                checkpoint_sha256=protocol["checkpoint_sha256"], physical_costs=records,
                active_controls=int(active.sum()), nonzero_delta=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path)
    p.add_argument("--updates", type=int)
    p.add_argument("--eval", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    result = {}
    if args.train:
        result["training"] = training(args.train, args.updates)
    if args.eval:
        result["evaluation"] = evaluation(args.eval)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(text+"\n")
    else:
        print(text)
