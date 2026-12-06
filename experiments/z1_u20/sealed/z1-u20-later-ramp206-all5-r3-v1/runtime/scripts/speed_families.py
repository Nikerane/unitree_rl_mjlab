"""Vary only the graded speed ceiling on the fixed-impedance U20 task."""
import torch


NAMES = ("velocity", "impulse", "peak_torque")
ARMS = ("speedramp90", "speedramp100", "speedconst100")
COLUMNS = ("sum", "maximum", "positive", "strict_subceiling", "strict_winner",
           "positive_tied_winner", "positive_masked", "applied_delta_when_strict",
           "applied_delta_when_tied", "applied_delta_when_masked")


def speed_ceiling(arm, index):
    if arm not in (*ARMS, "speedconst90") or not 0 <= index < 200:
        raise ValueError(f"Unknown speed schedule or rollout: {arm}, {index}")
    final = 1. if arm.endswith("100") else .90
    if arm.startswith("speedconst") or index >= 159:
        return final
    return .05 + (final - .05) * index / 159


def candidates(native_probabilities, speed_cap):
    """Native probability columns have floor zero and ceiling .50 for every family."""
    scaled = {name: native_probabilities[f"joint_{name}_excess"].amax(-1) for name in NAMES}
    scaled["velocity"] = scaled["velocity"] * (speed_cap / .50)
    scaled["combined"] = torch.stack([scaled[name] for name in NAMES]).amax(0)
    return scaled


def fixed_velocity(family, margins, speed_cap):
    family["velocity"] = speed_cap * margins.amax(-1).clamp(0., 1.)
    family["combined"] = torch.stack([family[name] for name in NAMES]).amax(0)


def select_delta(extras, key, family, speed_cap, native_velocity=None):
    """Verify the original pre-reset soft-OR, then install the per-family reduction for PPO."""
    v, i, t = (family[name] for name in NAMES)
    native = v if native_velocity is None else native_velocity
    original = torch.maximum(torch.maximum(native * (.50 / speed_cap), i), t)
    torch.testing.assert_close(original, extras[key].reshape_as(original), rtol=2e-6, atol=1e-7)
    selected = torch.maximum(v, torch.maximum(i, t))
    torch.testing.assert_close(selected, family["combined"], rtol=0, atol=0)
    extras[key] = selected
    return selected


class FamilyLedger:
    """Per-rollout statistics measured from the exact per-world candidates entering PPO."""
    def __init__(self, device):
        self.data = torch.zeros((len(NAMES), len(COLUMNS)), device=device, dtype=torch.float64)
        self.history = []

    def add(self, family, speed_cap):
        values = torch.stack([family[name] for name in NAMES], dim=-1)
        applied = family["combined"][:, None]
        velocity_caps = torch.as_tensor(speed_cap, dtype=values.dtype, device=values.device).expand_as(values[:, 0])
        load_caps = torch.full_like(velocity_caps, .50)
        caps = torch.stack((velocity_caps, load_caps, load_caps), dim=-1)
        positive = values > 0
        winner = (values == applied) & positive
        strict = winner & (winner.sum(-1, keepdim=True) == 1)
        tied = winner & ~strict
        masked = positive & ~winner
        self.data[:, 0] += values.sum(0, dtype=torch.float64)
        self.data[:, 1] = torch.maximum(self.data[:, 1], values.amax(0))
        for column, measurements in enumerate((positive, positive & (values < caps-1e-7), strict, tied, masked,
                                               applied*strict, applied*tied, applied*masked), start=2):
            self.data[:, column] += measurements.sum(0, dtype=torch.float64)

    def finish_rollout(self):
        self.history.append(self.data.tolist())
        self.data.zero_()
