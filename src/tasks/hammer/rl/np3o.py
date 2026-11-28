"""Lee et al. N-P3O, arXiv:2309.15430v1 equations 15–16 and Table III.

Independently implemented from the equations, not copied from a public learner.
The shared host supplies normalized reward advantages. Each cost uses its own
rollout mean and sample standard deviation; adding 1e-8 to the denominator is a
local numerical choice. Both normalized advantages and the offset use that same
denominator. Budgets are fixed at zero and kappa at one for both Z1 costs.
"""

import math

import torch


NORMALIZATION_EPS = 1e-8


def normalized_cost_advantages(raw):
    """Keep raw statistics for Eq.16, fixed across every minibatch/epoch."""
    if raw.ndim < 2 or raw.numel() // raw.shape[-1] < 2:
        raise ValueError("N-P3O sample standardization needs at least two samples")
    if not torch.isfinite(raw).all():
        raise ValueError("nonfinite N-P3O cost advantages")
    axes = tuple(range(raw.ndim - 1))
    mean = raw.mean(dim=axes)
    scale = raw.std(dim=axes) + NORMALIZATION_EPS
    return (raw - mean) / scale, mean, scale


def cost_violation_offset(cost_estimate, mean, scale, gamma):
    """Eq.16 for zero discounted budgets; call only with a fresh valid J estimate."""
    if (not math.isfinite(gamma) or not 0 <= gamma < 1
            or cost_estimate.shape != mean.shape or scale.shape != mean.shape
            or not torch.isfinite(cost_estimate).all() or (cost_estimate < 0).any()
            or not torch.isfinite(mean).all() or not torch.isfinite(scale).all()
            or (scale <= 0).any()):
        raise ValueError("invalid N-P3O cost-return offset inputs")
    return ((1.0 - gamma) * cost_estimate + mean) / scale


def np3o_surrogate(ratio, reward_adv, cost_adv, offset, clip_param):
    """Minimization form: separate reward min/cost max clipping, then channel hinges.

    The positive part is outside the sample mean and includes the Eq.16 offset.
    It is neither a per-transition penalty nor a hinge on the sum of costs.
    """
    ratio = ratio.reshape(-1)
    clipped = ratio.clamp(1.0 - clip_param, 1.0 + clip_param)
    reward_adv = reward_adv.reshape(-1)
    reward = torch.minimum(ratio * reward_adv, clipped * reward_adv).mean()
    costs = torch.maximum(ratio[:, None] * cost_adv, clipped[:, None] * cost_adv).mean(dim=0)
    return -reward + torch.relu(costs + offset).sum()
