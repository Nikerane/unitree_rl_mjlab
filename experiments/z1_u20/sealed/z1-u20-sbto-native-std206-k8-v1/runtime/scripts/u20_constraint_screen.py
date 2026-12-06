"""Constraint variants for the matched 200-update U20 experiment."""
import torch

# Each probability ceiling applies once per 20 ms control, after reducing all joints.
LIMITS = {
    "speedramp100": (.05, 1.), "speedconst100": (1., 1.), "speedramp90": (.05, .90), "speedconst90": (.90, .90),
    "softcurr": (.05, 1.),
    "soft75": (.75, .75),
    "soft15": (.15, .15),
    "soft075": (.075, .075),
    "soft035": (.035, .035),
    "soft05": (.05, .05), "soft10": (.1, .1),
    "off": (0., 0.), "soft02": (.02, .02), "soft20": (.2, .2), "soft50": (.5, .5),
    "ramp50": (.5, 1.), "soft100": (1., 1.), "hard": (1., 1.),
    "ramp02": (.02, 1.), "lag": (0., 0.),
}
CHANNELS = ("velocity", "impulse", "peak_torque")


def ceiling(arm, update_index, updates=200):
    if not 0 <= update_index < updates:
        raise ValueError(f"Update index {update_index} is outside the {updates}-update run")
    if arm in ('speedramp90', 'speedconst90', 'speedramp100', 'speedconst100'):
        from scripts.speed_families import speed_ceiling
        return speed_ceiling(arm, update_index)
    if arm == 'softcurr':
        from scripts.curriculum import curriculum_cap
        return curriculum_cap(update_index)
    start, end = LIMITS[arm]
    return start + (end - start) * update_index / max(updates - 1, 1)


def apply_constraint(arm, probabilities, margins, cap):
    if arm in ('speedramp90', 'speedconst90', 'speedramp100', 'speedconst100'):
        from scripts.speed_families import candidates
        return candidates(probabilities, cap)
    candidates = {}
    for name in CHANNELS:
        key = f"joint_{name}_excess"
        base = probabilities[key].amax(dim=1)
        if arm == "hard":
            candidates[name] = (margins[key] > 0).any(dim=1).to(base.dtype)
        else:
            candidates[name] = base * (2. * cap)
    candidates["combined"] = torch.stack([candidates[name] for name in CHANNELS]).amax(dim=0)
    return candidates
