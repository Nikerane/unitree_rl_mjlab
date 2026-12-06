"""Recompute tracking, impact and constraint metrics from native U20 evaluation traces."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def mean(values):
    return float(values.double().mean()) if values.numel() else None


def rmse_per_attempt(error_sq, weight):
    denom = weight.sum(0)
    per_attempt = ((error_sq * weight).sum(0) / denom.clamp_min(1e-12)).sqrt()
    return mean(per_attempt[denom > 0])


def check_substeps(phase, progress, end_rate, mean_rate, desired, action, mask, step, mode, apex, intervals, decimation):
    """Independently integrate each held action, including the final partial control."""
    before_rate = torch.cat((torch.ones_like(end_rate[:1]), end_rate[:-1]))
    before_phase = torch.cat((torch.zeros_like(phase[:1]), phase[:-1]))
    if mode == "learned":
        choice = torch.exp2(action.clamp(-1., 1.))
    elif mode == "fixed1":
        choice = torch.ones_like(phase)
    elif mode == "half":
        choice = torch.full_like(phase, .5)
    elif mode == "mixed":
        choice = torch.where(before_phase < apex - 1e-6, .5, 1.).to(phase.dtype)
    else:
        raise ValueError(f"Unknown reference speed mode {mode}")
    torch.testing.assert_close(desired[mask], choice[mask], atol=2e-6, rtol=0.)
    assert ((desired[mask] >= .5-2e-6) & (desired[mask] <= 2.+2e-6)).all()
    # Sequential integration is intentionally independent of the runtime's vectorized formula.
    sub_rate = before_rate
    rate_sum = torch.zeros_like(before_rate)
    for _ in range(decimation):
        sub_rate = sub_rate + (desired - sub_rate).clamp(-.01, .01)
        sub_rate = torch.where(step == 1, desired, sub_rate)
        rate_sum += sub_rate
    measured_mean = rate_sum / decimation
    torch.testing.assert_close(end_rate[mask], sub_rate[mask], atol=2e-6, rtol=0.)
    torch.testing.assert_close(mean_rate[mask], measured_mean[mask], atol=2e-6, rtol=0.)
    expected = torch.minimum(measured_mean / intervals, (1.-before_phase).clamp_min(0.))
    torch.testing.assert_close(progress[mask], expected[mask], atol=2e-6, rtol=0.)
    return int(((expected > 1e-8) & (expected + 1e-6 < measured_mean / intervals) & mask).sum())


def report(folder, bank_path, train=None, legacy_fixed=False):
    rows = torch.load(folder / "tracking.pt", weights_only=True, map_location="cpu")
    def field(name):
        return torch.stack([row[name] for row in rows])
    obj = read(folder / "objective.json")
    protocol = read(folder / "evaluation-protocol.json")
    context = read(folder / "initial-context.json")
    bank = read(bank_path)
    clip = next(x for x in bank["clips"] if x["id"] == "U20")
    points = torch.tensor(clip["points_m"], dtype=torch.double)
    dt, source_dt = protocol["policy_dt_s"], bank["source_dt_s"]
    nominal_s = (len(points) - 1) * source_dt
    apex = clip["apex_index"] / (len(points) - 1)
    intervals = nominal_s / dt
    assert protocol["evaluation_reference"]["ids"] == ["U20"]
    assert .0 < apex < 1 and abs(dt - .02) < 1e-8
    active = field("active").bool()
    step = field("step")
    controls, worlds = active.shape
    assert active[0].all() and not ((~active[:-1]) & active[1:]).any()
    assert (step[active] == torch.arange(1, controls + 1)[:, None].expand_as(step)[active]).all()
    # Use integer indices for final active samples, even if a world has reset since.
    ids = torch.arange(worlds)
    final = active.sum(0) - 1
    original = (step.double() * dt / nominal_s).clamp(max=1.)
    def target(phase):
        sample = phase.clamp(0, 1) * (len(points) - 1)
        lo, hi = sample.floor().long(), sample.ceil().long()
        return (torch.lerp(points[lo], points[hi], (sample - lo)[..., None])
                - points[-1] + torch.tensor(context["nail"], dtype=torch.double)[None])
    if legacy_fixed:
        assert "clock_phase" not in rows[0], "legacy mode is only for historical fixed-clock traces"
        phase = original
        delta = (phase - ((step.double() - 1) * dt / nominal_s).clamp(max=1.))
        end_rate = rate = desired = torch.ones_like(phase)
        partial_final_controls = 0
    else:
        clock = obj["reference_clock"]
        assert clock["version"] == "kyber_substep_v2" and protocol["decimation"] == 10
        phase, delta, end_rate, rate, desired, action = (field(k).double() for k in (
            "clock_phase", "clock_progress", "clock_rate", "clock_mean_rate", "clock_desired_rate", "clock_action"))
        partial_final_controls = check_substeps(phase, delta, end_rate, rate, desired, action, active,
                          step, clock["mode"], apex, nominal_s / dt, protocol["decimation"])
        torch.testing.assert_close(field("clock_original_target_m")[active].double(), target(original)[active], atol=2e-6, rtol=0.)
    assert (delta[active] >= -1e-7).all() and (phase[active] <= 1.+1e-6).all()
    progress = torch.where(active, delta.clamp_min(0.), 0.)
    torch.testing.assert_close(progress.cumsum(0)[active], phase[active], atol=2e-5, rtol=0.)
    torch.testing.assert_close(field("target_m")[active].double(), target(phase)[active], atol=2e-6, rtol=0.)
    head = field("head_m").double()
    err_sq = (head - target(phase)).square().sum(-1)
    wall_err_sq = (head - target(original)).square().sum(-1)
    torch.testing.assert_close(field("error_m")[active].double(), err_sq[active].sqrt(), atol=2e-6, rtol=0.)
    scored = progress > 1e-8
    nominal = (step.double()*dt <= nominal_s + 1e-7) & active
    pre = phase - progress
    ascent = (phase.clamp(max=apex) - pre.clamp(max=apex)).clamp_min(0.) * active
    descent = (progress - ascent).clamp_min(0.)
    end = (phase >= 1.-1e-6) & active
    finished = end.any(0)
    end_step = end.long().argmax(0)
    contact = (field("top_contact_seen").bool() & active).any(0)
    top = (field("top_contact_valid").bool() & active).any(0)
    productive = (field("productive").bool() & active).any(0)
    assert not (top & ~contact).any()
    complete = field("impulse_window_complete")[final, ids].bool()
    censored = contact & ~complete
    j50 = torch.where(contact, field("delivered_impulse_ns")[final, ids].double(), 0.)
    due = (field("impulse_due").bool() & active)
    assert (due.sum(0) <= 1).all() and not due[:, ~top].any()
    track = field("tracking_reward").double()
    imp = field("impulse_reward").double()
    weights = obj["reward_weights"]
    assert weights == {"sbto_joint_position": .90, "timed_head_position": 0., "first_J50": .10}
    spec = obj["sbto_joint_tracking"]
    reference = Path(__file__).resolve().parents[1] / "pair/inputs/sbto-training-joints.npy"
    assert hashlib.sha256(reference.read_bytes()).hexdigest() == spec["training_reference_sha256"]
    poses = torch.from_numpy(np.load(reference, allow_pickle=False)).double()
    assert poses.shape == (191, 6) and nominal_s == .380 and clock["mode"] == "fixed1"
    sample = (phase * (len(poses) - 1)).clamp(0, len(poses) - 1)
    left = sample.long()
    q_ref = torch.lerp(poses[left], poses[(left + 1).clamp_max(len(poses) - 1)], (sample - left).unsqueeze(-1))
    joint_error = (field("q_rad").double() - q_ref).square().sum(-1)
    expected = weights["sbto_joint_position"] * progress * torch.exp(-spec["coefficient_per_rad2"] * joint_error)
    torch.testing.assert_close(track[active], expected[active], atol=1e-6, rtol=1e-5)
    expected_pay = weights["first_J50"] * torch.tanh(obj["impulse_reward"]["beta"]*field("delivered_impulse_ns").double()) * due
    torch.testing.assert_close(imp[active], expected_pay[active], atol=1e-6, rtol=1e-5)
    gamma = .99 ** (step.double() - 1)
    cat = field("cat_delta_applied").double()
    assert torch.isfinite(cat[active]).all() and ((cat[active]>=0) & (cat[active]<=1)).all()
    survival = (1 - torch.where(active, cat, 0.)).cumprod(0)
    def discount_credit(credit):
        return mean((credit*active*gamma).sum(0))
    def family_report(family, physical, limit):
        raw = field(physical).abs()
        margin = torch.stack([row["constraint_excess"][f"joint_{family}_excess"] for row in rows])
        torch.testing.assert_close((raw-torch.as_tensor(limit))[active], margin[active], atol=1e-5, rtol=1e-5)
        crossing = (margin > 0) & active[..., None]
        any_joint = crossing.any(-1)
        return dict(violating_controls=int(any_joint.sum()), attempts=int(any_joint.any(0).sum()),
                    attempt_flags=any_joint.any(0).tolist(),
                    first_control_attempts=int(any_joint[0].sum()), scored_violating_controls=int((scored & any_joint).sum()),
                    attempts_per_joint=crossing.any(0).sum(0).tolist(), peak_per_joint=raw[active].amax(0).tolist())
    result = dict(schema="u20_phase_report_v2", seed=obj["seed"], checkpoint=protocol["checkpoint_sha256"],
                  controller=protocol["controller"]["version"], dt_s=dt, nominal_reference_duration_s=nominal_s,
                  reward_weights=weights, constraint_arm=obj["constraint_arm"], episode_controls=int(active.sum()),
                  attempts=worlds, scored_controls=int(scored.sum()), nominal_controls=int(nominal.sum()),
                  paths_completed=int(finished.sum()), coverage_mean=mean(phase[final, ids]),
                  completion_ms=mean((end_step[finished]+1)*dt*1000), episode_duration_ms=mean((final+1)*dt*1000),
                  contact_ms=mean(field("contact_time_s")[final, ids][contact]*1000),
                  path_rmse_mm=rmse_per_attempt(err_sq * 1e6, progress),
                  phase_ascent_rmse_mm=rmse_per_attempt(err_sq * 1e6, ascent),
                  phase_descent_rmse_mm=rmse_per_attempt(err_sq * 1e6, descent),
                  wall_clock_rmse_mm=rmse_per_attempt(wall_err_sq*1e6, nominal.double()),
                  retimed_wall_sample_rmse_mm=rmse_per_attempt(err_sq*1e6, scored.double()),
                  endpoint_rmse_mm=(float(err_sq[end_step[finished], ids[finished]].mean().sqrt()*1000) if finished.any() else None),
                  first_top_hits=int(top.sum()), productive=int(productive.sum()), contacts=int(contact.sum()),
                  missed=int((~contact).sum()), censored_j50=int(censored.sum()), j50_Ns=None if censored.any() else mean(j50),
                  uncensored_attempt_j50_Ns=[None if c else float(j) for c,j in zip(censored,j50)],
                  tracking_return=discount_credit(track), impulse_return=discount_credit(imp),
                  action_rate_cost_return=discount_credit(field("rate_cost").double()),
                  speed_cost_return=discount_credit(field("speed_cost").double()),
                  rtt_cost_return=discount_credit(field("rtt_cost").double()),
                  cat_total_return=mean((active*gamma*((track+imp)*survival -
                      (field("rtt_cost").double() + field("rate_cost").double() + field("speed_cost").double())*torch.cat((torch.ones_like(survival[:1]), survival[:-1])))).sum(0)), applied_delta_max=float(cat[active].max()),
                  clock_mode=("legacy_fixed1" if legacy_fixed else obj["reference_clock"]["mode"]),
                  final_partial_progress_controls=partial_final_controls, mean_executed_rate=mean(rate[scored]),
                  mean_end_of_control_rate=mean(end_rate[scored]), mean_requested_rate=mean(desired[scored]),
                  mean_ascent_rate=mean(rate[(ascent>0) & scored]), mean_descent_rate=mean(rate[(descent>0) & scored]),
                  scored_controls_rate_at_or_below_051=int((scored & (rate <= .51)).sum()),
                  scored_controls_rate_at_or_above_199=int((scored & (rate >= 1.99)).sum()),
                  scored_controls_rate_above_101=int((scored & (rate > 1.01)).sum()),
                  scored_controls_requested_rate_at_or_above_199=int((scored & (desired >= 1.99)).sum()),
                  scored_controls_requested_rate_at_or_below_051=int((scored & (desired <= .51)).sum()),
                  trace_sha256=hashlib.sha256((folder/"tracking.pt").read_bytes()).hexdigest(),
                  reset_context_sha256=hashlib.sha256((folder/"initial-context.json").read_bytes()).hexdigest())
    result["equivalent_full_paths_eval"] = float(progress.sum())
    position_clips = field("action_clip_count")[..., :6]
    result["position_clipping"] = {
        "first_control_clips_per_joint": position_clips[0].sum(0).tolist(),
        "first_control_any_attempts": int(position_clips[0].any(-1).sum()),
        "first_control_all_six_attempts": int(position_clips[0].bool().all(-1).sum()),
        "scored_joint_control_fraction": mean(position_clips[scored]),
    }
    # Assign the apex-straddling control by midpoint for disjoint rate distributions.
    mid_phase = (pre + phase) / 2
    result["rate_by_phase"] = {}
    for name, mask in (("ascent", scored & (mid_phase < apex)), ("descent", scored & (mid_phase >= apex))):
        values = rate[mask]
        result["rate_by_phase"][name] = {
            "controls": values.numel(),
            "percentiles_0_10_50_90_100": torch.quantile(values, torch.tensor([0., .1, .5, .9, 1.], dtype=values.dtype)).tolist() if values.numel() else [],
            "at_or_below_051_controls": int((values <= .51).sum()),
            "at_or_above_199_controls": int((values >= 1.99).sum()),
            "above_101_controls": int((values > 1.01).sum()),
        }
    result["violations"] = {}
    for family, channel, physical, key in (
        ("velocity", "velocity", "joint_speed_peak_rad_s", "cat_velocity_limit_rad_s"),
        ("joint_impulse", "impulse", "joint_load_nms", "cat_impulse_limits_nms"),
        ("peak_torque", "peak_torque", "joint_peak_transmitted_torque_nm", "cat_peak_torque_limits_nm"),
    ):
        result["violations"][family] = family_report(channel, physical, obj[key])
    if train:
        exposure = read(train/"exposure.json")
        if not legacy_fixed:
            [equivalents] = exposure["phase_equivalents"]
            starts = sum(exposure["collected_episode_starts"])
            scored_controls = sum(exposure["scored_controls"])
            assert 0 <= equivalents <= starts + 1e-3
            # At most one partially-consumed final step per episode.
            assert max(0., .5*(scored_controls-starts)/intervals - 1e-3) <= equivalents <= 2*scored_controls/intervals + 1e-3
        result["training_exposure"] = exposure
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("eval_folder",type=Path)
    parser.add_argument("--bank",required=True,type=Path)
    parser.add_argument("--train",type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--legacy-fixed",action="store_true")
    args = parser.parse_args()
    data = report(args.eval_folder,args.bank,args.train,args.legacy_fixed)
    tmp=args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    tmp.replace(args.output)
