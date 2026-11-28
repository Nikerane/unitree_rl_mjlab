"""Opt-in peak contact torque channel for the D22 paired study."""
import math
import os

import torch
import warp as wp

from src.tasks.hammer.cat.constraint_manager import CaT
from src.tasks.hammer.mdp.contact_row_impulse import (
    _CONTACT_TYPE_CONSTRAINT_BIT,
    _resolve_contact_geom_ids,
    arm_dof_cols,
)


def install_peak_contact_torque(runner, *, joint=None, budget_nm):
    """Read solved contact rows, then augment CaT before rollout storage."""
    budgets = tuple(budget_nm) if joint is None else (budget_nm,)
    if (joint is not None and joint not in range(6)) or len(budgets) != (6 if joint is None else 1):
        raise ValueError("expected six budgets or one budget for a valid joint")
    if any(not math.isfinite(value) or value <= 0 for value in budgets):
        raise ValueError("peak torque budgets must be finite and positive")
    env = runner.env.unwrapped
    manager = env.metrics_manager
    hook = manager.cfg["cat_soft"].func
    cols = arm_dof_cols(env)
    if joint is not None:
        cols = cols[joint:joint + 1]
    hammer, nail = _resolve_contact_geom_ids(env)
    data = env.sim.wp_data
    geom = wp.to_torch(data.contact.geom)
    world = wp.to_torch(data.contact.worldid)
    kind = wp.to_torch(data.contact.type)
    address = wp.to_torch(data.contact.efc_address)
    jacobian = wp.to_torch(data.efc.J)
    force = wp.to_torch(data.efc.force)
    nacon = wp.to_torch(data.nacon)
    peak = torch.zeros(env.num_envs, len(budgets), device=env.device)
    budget = peak.new_tensor(budgets)[None, :]
    floor = budget * 0.1
    scale = floor.clone()
    seeded = torch.zeros_like(scale, dtype=torch.bool)
    compute_substep = manager.compute_substep
    audit_remaining = 8 if os.environ.get("Z1_PEAK_AUDIT") == "1" else 0

    def capture_substep():
        nonlocal audit_remaining
        result = compute_substep()
        count = int(nacon[0])
        if count > data.naconmax:
            raise RuntimeError("contact buffer overflow")
        pair = geom[:count]
        is_hammer = torch.zeros_like(pair, dtype=torch.bool)
        is_nail = torch.zeros_like(is_hammer)
        for idx in hammer:
            is_hammer |= pair == idx
        for idx in nail:
            is_nail |= pair == idx
        selected = ((is_hammer[:, 0] & is_nail[:, 1]) |
                    (is_nail[:, 0] & is_hammer[:, 1]))
        selected &= (kind[:count] & _CONTACT_TYPE_CONSTRAINT_BIT) != 0
        rows = address[:count].long()
        worlds = world[:count].long()[:, None].expand_as(rows)
        valid = selected[:, None] & (rows >= 0)
        rows, worlds = rows[valid], worlds[valid]
        torque = torch.zeros_like(peak)
        values = jacobian[worlds[:, None], rows[:, None], cols] * force[worlds, rows, None]
        torque.index_add_(0, worlds, values)
        if audit_remaining and len(rows):
            from src.tasks.hammer.mdp.contact_row_impulse import contact_row_qfrc
            reference = contact_row_qfrc(env)[:, cols]
            torch.testing.assert_close(torque, reference, atol=1e-5, rtol=1e-5)
            audit_remaining -= 1
            if not audit_remaining:
                print("PEAK_AUDIT_PASS eight solved contact substeps", flush=True)
        torch.maximum(peak, torque.abs(), out=peak)
        return result

    def apply_peak():
        margin = peak - budget
        batch_max = margin.amax(dim=0, keepdim=True).clamp_min(0.)
        violated = batch_max > 0.
        ema = hook._cat.tau * scale + (1. - hook._cat.tau) * batch_max
        scale.copy_(torch.where(violated, torch.where(seeded, ema, batch_max.clamp_min(floor)), scale))
        seeded.logical_or_(violated)
        probability = CaT.delta_map(margin, scale.clamp_min(floor), hook._cat.min_p, hook._imp_max_p)
        hook._cat.raw_constraints["joint_peak_contact_torque"] = margin
        hook._cat.probs["joint_peak_contact_torque"] = probability
        peak.zero_()

    manager.compute_substep = capture_substep
    hook._peak_contact_update = apply_peak
