"""Soft CaT on issued target changes and its marginal contribution to PPO."""

import torch


LIMIT_RAD_S = 2.
COMMAND_KEY = "joint_command_rate_excess"
BINS = ("first_frame_zero", "first_moving_rsi", "later")
COLUMNS = ("controls", "threshold_crossings", "positive_candidate", "strict_increase",
           "delta_increase_sum", "physical_delta_sum", "applied_delta_sum")


def ceiling(final, index, updates):
    final_rollout = 159 if updates == 200 else max(1, updates - 1)
    return final * min(index, final_rollout) / final_rollout


STARTUP_CONTROLS = 5


def startup_ceiling(index, updates):
    return .25 + ceiling(.25, index, updates)


def combine(physical, command, startup, mode):
    ordinary = torch.maximum(physical, command)
    if mode == "max":
        return ordinary
    return torch.where(startup, physical + (1. - physical) * command, ordinary)


def combined_ceiling(physical, command, mode):
    if mode == "max":
        return max(physical, command)
    return physical + (1. - physical) * command


def candidate(normalizer, target, previous, period, cap):
    rate = (target - previous).abs() / period
    normalizer.add(COMMAND_KEY, rate - LIMIT_RAD_S, max_p=1.)
    return rate, cap * normalizer.probs[COMMAND_KEY].amax(-1)


class Credit:
    def __init__(self, device):
        self.data = torch.zeros((len(BINS), len(COLUMNS)), device=device, dtype=torch.float64)
        self.history = []

    def add(self, first, frame_zero, rate, command, physical, applied):
        groups = torch.stack((first & frame_zero, first & ~frame_zero, ~first), dim=1)
        values = torch.stack((torch.ones_like(applied), (rate > LIMIT_RAD_S).any(1), command > 0,
                              applied > physical, applied - physical, physical, applied), dim=1)
        self.data += groups.to(torch.float64).T @ values.to(torch.float64)

    def finish_rollout(self):
        self.history.append(self.data.tolist())
        self.data.zero_()
