"""Reduce immutable, outgoing control samples from one recorded tracking evaluation."""
from __future__ import annotations

import math
from statistics import mean

import torch

from .timed_reference_bank import POLICY_DT


def cpu_snapshot(value):
    if isinstance(value, dict):
        return {k: cpu_snapshot(v) for k, v in value.items()}
    return value.detach().to("cpu", copy=True)


def _rmse_mm(error):
    return float(1000 * error.square().mean().sqrt()) if error.numel() else None


def _mean_available(records, key):
    available = [row[key] for row in records if row[key] is not None]
    return mean(available) if available else None


def summarize_physical_clip(rows):
    result = dict(controls=sum(r["controls"] for r in rows))
    peaks = ("joint_load_nms", "joint_speed_peak_rad_s", "torque_peak_nm",
             "joint_velocity_excess_peak", "joint_impulse_excess_peak")
    counts = ("effort_saturation_count", "action_clip_count",
              "joint_velocity_excess_controls", "joint_impulse_excess_controls")
    for keys, reduce in ((peaks, max), (counts, sum)):
        for key in keys:
            result[key] = [reduce(axis) for axis in zip(*(r[key] for r in rows), strict=True)]
    return result


def summarize_study(trace, bank, initial_error_m, *, seed):
    episodes = []
    for world, initial_error in enumerate(initial_error_m):
        rows = [row for row in trace if row["active"][world]]
        record = bank.records[int(rows[0]["clip_index"][world])]
        cutoff = math.ceil((len(record.points_m) - 1) / 2)
        def column(key):
            return torch.stack([r[key][world] for r in rows])
        if not ((column("clip_index") == bank.ids.index(record.id)).all() and
                (column("cutoff") == cutoff).all() and
                torch.equal(column("step"), torch.arange(1, len(rows) + 1))):
            raise ValueError("A recorded attempt changed identity, cutoff or episode clock")
        step = column("step")
        scored = step <= cutoff
        frame = 2 * step
        errors = column("error_m")
        observed = int(scored.sum())
        ended = rows[-1]
        contact = bool(ended["contact"][world])
        complete = bool(ended["impulse_window_complete"][world])
        reached = observed == cutoff
        row = dict(clip=record.id, world=world, seed=seed, initial_error_mm=float(1000 * initial_error),
                   controls=len(rows), scored_controls=observed, required_controls=cutoff,
                   source_duration_s=record.duration_s, observed_source_s=min(len(rows)*POLICY_DT, record.duration_s),
                   prefix_rmse_mm=_rmse_mm(errors[scored]),
                   ascent_rmse_mm=_rmse_mm(errors[scored & (frame <= record.apex_index)]),
                   descent_rmse_mm=_rmse_mm(errors[scored & (frame > record.apex_index) &
                                                     (frame <= len(record.points_m)-1)]),
                   endpoint_reached=reached, endpoint_error_mm=float(1000*errors[cutoff-1]) if reached else None,
                   coverage_adjusted_tracking_return=float(column("reward").sum()) / (.5 * POLICY_DT * cutoff),
                   scored_fraction=observed/cutoff, contact=contact, miss=not contact,
                   first_contact_s=float(ended["contact_time_s"][world]) if contact else None,
                   axial_speed_m_s=float(ended["axial_speed_m_s"][world]) if contact else None,
                   contact_termination=bool(ended["contact_termination"][world]),
                   time_out=bool(ended["time_out"][world]), productive=bool(ended["productive"][world]),
                   peak_depth_m=float(column("peak_depth_m").max()), complete_J50=complete,
                   censored_J50=contact and not complete,
                   complete_J50_ns=float(ended["delivered_impulse_ns"][world]) if complete else None)
        for key in ("joint_load_nms", "joint_speed_peak_rad_s", "torque_peak_nm"):
            row[key] = column(key).amax(0).tolist()
        for key in ("effort_saturation_count", "action_clip_count"):
            row[key] = column(key).sum(0).tolist()
        for key in ("joint_impulse_excess", "joint_velocity_excess"):
            excess = torch.stack([r["constraint_excess"][key][world] for r in rows])
            row[key + "_controls"] = (excess > 0).sum(0).tolist()
            row[key + "_peak"] = excess.amax(0).tolist()
        episodes.append(row)

    clips = {}
    for clip in bank.ids:
        rows = [r for r in episodes if r["clip"] == clip]
        if not rows:
            continue
        summary = {key: _mean_available(rows, key) for key in
                   ("initial_error_mm", "prefix_rmse_mm", "ascent_rmse_mm", "descent_rmse_mm",
                    "scored_fraction", "coverage_adjusted_tracking_return", "peak_depth_m")}
        endpoint_errors = [r["endpoint_error_mm"] for r in rows if r["endpoint_reached"]]
        summary.update(attempts=len(rows), endpoint_reached=len(endpoint_errors),
                       endpoint_missing=len(rows)-len(endpoint_errors),
                       endpoint_rmse_mm=math.sqrt(mean(e*e for e in endpoint_errors)) if endpoint_errors else None,
                       contacts=sum(r["contact"] for r in rows), misses=sum(r["miss"] for r in rows),
                       complete_J50=sum(r["complete_J50"] for r in rows),
                       censored_J50=sum(r["censored_J50"] for r in rows),
                       complete_J50_mean_ns=_mean_available(rows, "complete_J50_ns"))
        summary.update(scored_controls=sum(r["scored_controls"] for r in rows),
                       required_controls=sum(r["required_controls"] for r in rows),
                       contact_rate=mean(int(r["contact"]) for r in rows),
                       endpoint_rate=mean(int(r["endpoint_reached"]) for r in rows),
                       physical=summarize_physical_clip(rows))
        clips[clip] = summary
    metrics = ("initial_error_mm", "prefix_rmse_mm", "ascent_rmse_mm", "descent_rmse_mm", "scored_fraction",
               "coverage_adjusted_tracking_return", "endpoint_rmse_mm", "complete_J50_mean_ns", "peak_depth_m",
               "contact_rate", "endpoint_rate")
    macro = {key: _mean_available(clips.values(), key) for key in metrics}
    available = {key: sum(c[key] is not None for c in clips.values()) for key in metrics}
    return dict(seed=seed, attempts=len(episodes), episodes=episodes, clips=clips,
                equal_clip_macro=macro, contributing_clips=available)


class TrainingTelemetry:
    """Passive 50 Hz action and 500 Hz arm-effort counters for stochastic PPO."""
    def __init__(self, clips, worlds, device, action_limit):
        self.clips = tuple(clips)
        self.action_limit = action_limit
        widths = {"action_clip_count": 13, "raw_action_nonfinite_count": 13,
                  "effort_saturation_count": 6, "effort_nonfinite_count": 6}
        self.interval = {key: torch.zeros((worlds, width), dtype=torch.long, device=device)
                         for key, width in widths.items()}
        self.by_clip = {key: value.new_zeros(len(clips), value.shape[1]) for key, value in self.interval.items()}
        self.controls = torch.zeros(len(clips), dtype=torch.long, device=device)
        self.pd_samples = torch.zeros_like(self.controls)
        self.ones = self.controls.new_ones(worlds)
        self.interval_pd_samples = 0

    def begin_control(self, raw_action):
        self.interval["action_clip_count"].copy_(raw_action.abs() > self.action_limit)
        self.interval["raw_action_nonfinite_count"].copy_(~torch.isfinite(raw_action))
        self.interval["effort_saturation_count"].zero_()
        self.interval["effort_nonfinite_count"].zero_()
        self.interval_pd_samples = 0

    def sample_effort(self, requested, applied, saturated):
        self.interval["effort_saturation_count"].add_(saturated)
        self.interval["effort_nonfinite_count"].add_(~(torch.isfinite(requested) & torch.isfinite(applied)))
        self.interval_pd_samples += 1

    def finish_control(self, outgoing_clip):
        self.controls.index_add_(0, outgoing_clip, self.ones)
        self.pd_samples.index_add_(0, outgoing_clip, self.ones * self.interval_pd_samples)
        for key, counts in self.by_clip.items():
            counts.index_add_(0, outgoing_clip, self.interval[key])

    def receipt(self, clip_transitions, expected_pd_per_control):
        controls, pd_samples = self.controls.tolist(), self.pd_samples.tolist()
        if controls != clip_transitions or pd_samples != [n * expected_pd_per_control for n in controls]:
            raise ValueError("Stochastic telemetry sample counts differ from PPO exposure or PD timing")
        counts = {key: value.tolist() for key, value in self.by_clip.items()}
        per_clip = {}
        for i, name in enumerate(self.clips):
            row = {key: value[i] for key, value in counts.items()}
            for key, values in row.items():
                denominator = pd_samples[i] if key.startswith("effort_") else controls[i]
                if any(n < 0 or n > denominator for n in values):
                    raise ValueError(f"Invalid stochastic {key} count for {name}")
            per_clip[name] = dict(action_samples_per_coordinate=controls[i], pd_samples_per_joint=pd_samples[i], **row)
        total = {key: value.sum(0).tolist() for key, value in self.by_clip.items()}
        total.update(action_samples_per_coordinate=sum(controls), pd_samples_per_joint=sum(pd_samples))
        return dict(total=total, clips=per_clip,
                    all_finite=not any(total["raw_action_nonfinite_count"] + total["effort_nonfinite_count"]))
