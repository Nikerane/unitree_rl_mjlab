"""Training-only hard joint-speed termination and the matched U20 run ledger."""

import hashlib

import torch

from src.tasks.hammer.mdp.velocity_bound import joint_vel_hard_termination


LIMIT = 3.1415
START_LIMIT = 12.0
FINAL_ROLLOUT = 159
PARENT_SAMPLES = 0
PARENT_SHA256 = None


def threshold(rollout, smoke=False):
    if smoke or rollout >= FINAL_ROLLOUT:
        return LIMIT
    return START_LIMIT + (LIMIT - START_LIMIT) * rollout / FINAL_ROLLOUT


def terminated(env):
    # The checkpoint restores mjlab's environment counter. The caller sets this
    # limit from the continuation's own control index before each environment step.
    return joint_vel_hard_termination(env, limit=env._u20_overspeed_limit, warmup_steps=0)


def protocol(mode):
    return dict(mode=mode, parent_sha256=PARENT_SHA256, parent_normalizer_samples=PARENT_SAMPLES,
                optimizer="fresh_matched", initialization="from_scratch", detection="2ms_substep_peak", reset="end_of_20ms_control",
                initial_limit_rad_s=START_LIMIT, final_limit_rad_s=LIMIT,
                first_final_rollout=FINAL_ROLLOUT, evaluation_cutoff_enabled=False)


def models_receipt(algorithm):
    result = {"parent_sha256": PARENT_SHA256, "normalizer_samples": []}
    for name in ("actor", "critic"):
        model = getattr(algorithm, name)
        digest = hashlib.sha256()
        for key, tensor in sorted(model.state_dict().items()):
            digest.update(key.encode())
            digest.update(str(tuple(tensor.shape)).encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        result[name] = digest.hexdigest()
        result["normalizer_samples"].append(int(model.obs_normalizer.count))
    return result


class Ledger:
    def __init__(self, device):
        self.data = torch.zeros(7, device=device, dtype=torch.int64)
        self.peak = torch.zeros((), device=device)
        self.history = []

    def add(self, peak, first, frame_zero, stop, limit):
        self.limit = limit
        self.data += torch.stack((torch.ones_like(first), peak > LIMIT, peak > limit, stop,
                                  first & stop, first & frame_zero & stop, first), dim=0).sum(1)
        self.peak.copy_(torch.maximum(peak.max(), self.peak))

    def finish_rollout(self):
        controls, violated, exceeded, stopped, opening, opening_zero, openings = self.data.tolist()
        self.history.append(dict(controls=controls, target_violations=violated, scheduled_violations=exceeded,
                                 terminated=stopped, opening_terminated=opening, opening_zero_terminated=opening_zero,
                                 openings=openings, reference_threshold_rad_s=self.limit, peak_rad_s=float(self.peak)))
        self.data.zero_()
        self.peak.zero_()
