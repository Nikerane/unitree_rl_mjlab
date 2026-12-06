"""Score finished Vega runs against the established U20 tracking and safety gates."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "z1-u20-decap-rate/analysis"))
from reduce_decap import screens


def score(folder, reference_xy_offset=None, include_attempts=False):
    trace = torch.load(folder / "tracking.pt", map_location="cpu", weights_only=True)
    obj = json.loads((folder / "objective.json").read_text())

    def field(name):
        return torch.stack([step[name] for step in trace])

    active = field("active").bool()
    assert active.shape[1] == 32
    tracking_trace = trace
    if reference_xy_offset is not None:
        tracking_trace = [dict(step, head_m=step["head_m"] - reference_xy_offset,
                               target_m=step["target_m"] - reference_xy_offset)
                          for step in trace]
    complete, track, track95, _ = screens(tracking_trace)
    productive = field("productive").bool() & field("top_contact_valid").bool()
    strikes = (productive & active).any(0)
    excess = torch.stack([torch.stack([row["constraint_excess"][f"joint_{name}_excess"]
                                      for row in trace])
                          for name in ("velocity", "impulse", "peak_torque")])
    crosses = (excess > 0) & active[None, :, :, None]
    attempt = crosses.any(dim=(1, 3))
    failures = torch.stack((~track, ~strikes, *attempt))
    failure_count = failures.sum(0)
    only_failure = dict(zip(("tracking", "strike", "speed", "impulse", "torque"),
                            (failures & (failure_count == 1)).sum(1).tolist()))
    rmse_squared = (field("head_m") - field("target_m")).square().sum(-1)
    progress = field("clock_progress") * active

    def rmse(end):
        weights = progress[:end]
        return float(((weights * rmse_squared[:end]).sum(0) /
                      weights.sum(0)).sqrt().mean() * 1000)

    finalized = field("impulse_window_complete").bool()
    j50 = field("delivered_impulse_ns").masked_fill(~(productive & finalized & active), 0).amax(0)
    censored = ((field("contact").bool() & active).any(0) & ~(finalized & active).any(0)).sum()
    solved_speed = field("joint_speed_peak_rad_s").abs()
    first_peak = solved_speed[0].amax(-1)
    attempt_peak = solved_speed.masked_fill(~active[..., None], 0).amax(dim=(0, 2))
    peak_limit = float(obj["cat_velocity_limit_rad_s"])
    torch.testing.assert_close((solved_speed - peak_limit).clamp_min(0)[active],
                               excess[0].clamp_min(0)[active], rtol=2e-6, atol=2e-6)
    speed_controls = crosses[0].any(-1)
    full_pass = track & strikes & ~attempt.any(0)
    row = dict(seed=obj["seed"], method=obj["constraint_arm"],
                lag_history_mode=obj.get("load_history", {}).get("mode"),
                effective_rtt=obj["command_tracking"]["effective_cost_coefficient"],
                action_rate=obj["action_rate_penalty"]["weight"], frames=32,
                tracking=int(track.sum()), tracking95=int(track95.sum()),
                full_reference=int(complete.sum()), productive=int(strikes.sum()),
                simultaneous=int(full_pass.sum()),
                single_failed_gate=only_failure, multiple_failed_gates=int((failure_count > 1).sum()),
                crossings=attempt.sum(1).tolist(),
                first_speed_attempts=int(crosses[0, 0].any(1).sum()),
                first_speed_max_rad_s=float(first_peak.max()),
                first_speed_median_rad_s=float(first_peak.median()),
                whole_speed_max_rad_s=float(attempt_peak.max()),
                whole_speed_median_rad_s=float(attempt_peak.median()),
                speed_crossing_control_count=int(speed_controls.sum()),
                active_control_count=int(active.sum()),
                first_five_speed_controls=int(speed_controls[:5].sum()),
                after_first_five_speed_controls=int(speed_controls[5:].sum()),
                after_first_five_speed_attempts=int(speed_controls[5:].any(0).sum()),
                tracking_and_productive=int((track & strikes).sum()),
                tracking_strike_with_speed_crossing=int((track & strikes & attempt[0]).sum()),
                tracking_strike_other_limits_ok=int((track & strikes & ~attempt[1:].any(0)).sum()),
                all_gates_except_first_control_speed=int((
                    track & strikes & ~attempt[1:].any(0) &
                    speed_controls[0] & ~speed_controls[1:].any(0)).sum()),
                later_speed_attempts=int(speed_controls[1:].any(0).sum()),
                first_200ms_speed_attempts=int(crosses[0, :10].any(dim=(0, 2)).sum()),
                max_speed_excess_rad_s=excess[0].masked_fill(~active[..., None], 0).clamp_min(0).amax(dim=(0, 1)).tolist(),
                path_rmse_mm=rmse(None), first_240ms_rmse_mm=rmse(12),
                j50_miss_zero_Ns=float(j50.mean()), j50_contact_windows_censored=int(censored))
    if include_attempts:
        row["attempts"] = dict(tracking=track.tolist(), strike=strikes.tolist(),
                               opening_speed=speed_controls[0].tolist(), speed=attempt[0].tolist(),
                               impulse=attempt[1].tolist(), torque=attempt[2].tolist(),
                               full_pass=full_pass.tolist(), peak_rad_s=attempt_peak.tolist())
    return row


def summarize_training(path):
    history = json.loads(path.read_text())
    rows = history["counts_by_update"]
    phases = history.get("phase_by_rollout")
    assert rows and (phases is None or len(phases) == len(rows))

    def period(start, stop):
        ledger = dict(zip(history["columns"], map(sum, zip(*rows[start:stop]))))
        measured_phases = {}
        if phases is not None:
            for name, entries in zip(history["phase_names"], zip(*phases[start:stop])):
                controls, active, summed = map(sum, zip(*entries))
                measured_phases[name] = dict(controls=int(controls), positive=int(active),
                                             mean_delta=summed / controls if controls else None)
        raw = ledger["raw_payout_sum"]
        return dict(updates=stop-start, unit_delta_controls=int(ledger["unit_delta_steps"]),
                    positive_payouts=int(ledger["positive_payouts"]),
                    raw_payout_sum=raw, survival_weighted_payout_sum=ledger["survival_weighted_payout_sum"],
                    payout_retained=ledger["survival_weighted_payout_sum"] / raw if raw else None,
                    phase=measured_phases)

    window = min(40, len(rows))
    return dict(first=period(0, window), last=period(len(rows)-window, len(rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = []
    contexts = set()
    for complete in sorted(args.runs.glob("*/COMPLETE")):
        dest = complete.parent / complete.read_text().strip()
        context_hash = sha256((dest / "initial-context.json").read_bytes()).hexdigest()
        contexts.add(context_hash)
        row = dict(run=complete.parent.name, context_sha256=context_hash, **score(dest))
        if row["method"] == "lag":
            report = json.loads((dest / "phase-report.json").read_text())
            assert report["trace_sha256"] == sha256((dest / "tracking.pt").read_bytes()).hexdigest()
            assert report["reset_context_sha256"] == context_hash
            assert report["attempts"] == row["frames"] and report["paths_completed"] == row["full_reference"]
            assert abs(report["path_rmse_mm"] - row["path_rmse_mm"]) < 0.002
            row.update(episode_duration_ms=report["episode_duration_ms"],
                       clock_completion_ms=report["completion_ms"],
                       contact_ms=report["contact_ms"])
        history = complete.parent / "train/constraint-training.json"
        if history.is_file():
            row["training_credit"] = summarize_training(history)
        rows.append(row)
    assert rows, "No completed evaluations"
    assert len(contexts) == 1, "Frame-zero reset contexts differ within the batch"
    args.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    for row in rows:
        print(row["run"], row["tracking"], row["productive"], row["crossings"],
              row["first_speed_attempts"], row["simultaneous"])


if __name__ == "__main__":
    main()
