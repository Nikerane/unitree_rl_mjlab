"""Precontact requested motor effort for the paired D22 ablation."""

import torch

from src.tasks.hammer.cat.constraint_manager import CaT


def install_motor_demand(runner, *, max_p=.2):
    env = runner.env.unwrapped
    manager = env.metrics_manager
    hook = manager.cfg["cat_soft"].func
    pd = env._sampled_pd500
    sensor = env.scene["hammer_nail_contact"]
    if getattr(hook, "_peak_contact_update", None) is not None:
        raise ValueError("motor-demand ablation requires the original CaT channels")
    if not hook._cat.min_p <= max_p <= 1.:
        raise ValueError("invalid motor-demand probability ceiling")
    limits = pd.limits[pd.ids, 1]
    if limits.shape != (6,) or not torch.equal(-limits, pd.limits[pd.ids, 0]):
        raise ValueError("expected six symmetric arm torque limits")

    peak = limits.new_zeros((env.num_envs, 6))
    contacted = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    scale = limits.new_full((1, 6), .1)
    seeded = torch.zeros_like(scale, dtype=torch.bool)
    substep = 0
    native_substep = manager.compute_substep

    def capture():
        nonlocal substep
        result = native_substep()
        if substep == 0:
            contacted.logical_and_(env.episode_length_buf != 0)
        contacted.logical_or_((sensor.data.found > 0).any(-1))
        excess = (pd.requested_torque[:, pd.ids].abs() / limits - 1.).clamp_min(0.)
        peak.copy_(torch.maximum(peak, torch.where(contacted[:, None], 0., excess)))
        substep += 1
        return result

    def update():
        nonlocal substep
        if substep != env.cfg.decimation:
            raise RuntimeError("incomplete motor-demand policy step")
        batch = peak.amax(0, keepdim=True)
        active = batch > 0
        ema = hook._cat.tau * scale + (1. - hook._cat.tau) * batch
        scale.copy_(torch.where(active, torch.where(seeded, ema, batch.clamp_min(.1)), scale))
        seeded.logical_or_(active)
        key = "joint_precontact_motor_demand"
        hook._cat.raw_constraints[key] = peak.clone()
        hook._cat.running_maxes[key] = scale  # Expose the existing scale to rollout telemetry.
        hook._cat.probs[key] = CaT.delta_map(peak, scale.clamp_min(.1), hook._cat.min_p, max_p)
        peak.zero_()
        substep = 0

    manager.compute_substep = capture
    hook._peak_contact_update = update
