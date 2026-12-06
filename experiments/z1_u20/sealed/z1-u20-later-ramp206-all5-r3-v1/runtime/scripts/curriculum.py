"""Matched U20 soft-discount schedule and measurements on the executed control transitions."""
import torch


RAMP = 'softcurr'
ARMS = (RAMP, 'soft100')
PHASES = ('first_control_frame_zero', 'first_control_mid_swing', 'other_precontact',
          'first_contact_control', 'after_first_contact_control')


def curriculum_cap(index):
    if not 0 <= index < 200:
        raise ValueError(f'PPO rollout index outside 0..199: {index}')
    if index >= 159:
        return 1.0
    return .05 + .95 * index / 159


def apply_to_learner(extras, key, delta, cap):
    # The unmodified hook has max_p=.5. It reduces all three families before any reset.
    raw = extras[key].reshape_as(delta)
    torch.testing.assert_close(delta, raw * (cap / .5), rtol=2e-6, atol=1e-7)
    if not torch.isfinite(delta).all() or (delta < 0).any() or (delta > cap + 1e-7).any():
        raise ValueError('Applied soft delta is outside its control ceiling')
    extras[key] = delta
    return extras[key]


def add_phase_counts(ledger, delta, first, frame_zero, seen_before, seen_after):
    prior_to_contact = ~seen_before & ~seen_after
    masks = torch.stack((first & frame_zero & prior_to_contact, first & ~frame_zero & prior_to_contact,
                         ~first & prior_to_contact, ~seen_before & seen_after, seen_before))
    ledger[:, 0] += masks.sum(1)
    ledger[:, 1] += (masks & (delta > 0)).sum(1)
    ledger[:, 2] += (masks * delta).sum(1, dtype=torch.float64)
