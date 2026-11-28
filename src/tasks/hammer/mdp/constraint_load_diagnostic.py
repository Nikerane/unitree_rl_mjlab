"""Opt-in signed constraint decomposition; never a reward or CaT input.

Unlike the historical per-event contact-row metric, this diagnostic compares
forces through the production reader's time window and policy-step peak latch.
The production reader, its caps, and historical measurement identities are unchanged.
"""
from __future__ import annotations

import math

import mujoco
import torch
import warp as wp

from .contact_row_impulse import _resolve_contact_geom_ids, arm_dof_cols, ARM_JOINT_NAMES


def target_contact_row_mask(
    *, nefc: torch.Tensor, row_capacity: int, geom: torch.Tensor,
    world: torch.Tensor, contact_type: torch.Tensor, addresses: torch.Tensor,
    hammer_ids: set[int], nail_ids: set[int],
) -> torch.Tensor:
    """Select target contact rows, rejecting overflow or invalid active addresses."""
    if bool(((nefc < 0) | (nefc > row_capacity)).any()):
        raise ValueError("constraint row count exceeds capacity")
    if bool(((world < 0) | (world >= len(nefc))).any()):
        raise ValueError("contact references an invalid world")
    hammer = torch.zeros_like(geom, dtype=torch.bool)
    nail = torch.zeros_like(hammer)
    for geom_id in hammer_ids:
        hammer |= geom == geom_id
    for geom_id in nail_ids:
        nail |= geom == geom_id
    selected = ((hammer[:, 0] & nail[:, 1]) | (nail[:, 0] & hammer[:, 1]))
    selected &= (contact_type & 1) != 0  # MJWarp ContactType.CONSTRAINT
    valid = selected[:, None] & (addresses >= 0)
    worlds = world[:, None].expand_as(addresses)[valid].long()
    rows = addresses[valid].long()
    if bool((rows >= nefc[worlds]).any()):
        raise ValueError("target contact references an inactive constraint row")
    mask = torch.zeros(len(nefc), row_capacity, dtype=torch.bool, device=geom.device)
    mask[worlds, rows] = True  # boolean assignment also prevents double-counting duplicate addresses
    return mask


def decompose_constraint_rows(
    jacobian: torch.Tensor,
    force: torch.Tensor,
    row_type: torch.Tensor,
    nefc: torch.Tensor,
    target_rows: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Partition signed J-transpose-force by type, retaining only active rows.

    Inputs use dense per-world row layout; ``target_rows`` identifies the chosen
    contact pair. Sum the returned signed channels before any rectification.
    """
    if (force.ndim != 2 or jacobian.ndim != 3 or jacobian.shape[:2] != force.shape
            or row_type.shape != force.shape or target_rows.shape != force.shape
            or nefc.shape != (force.shape[0],) or target_rows.dtype != torch.bool):
        raise ValueError("expected dense world/row/dof arrays with matching row dimensions")
    if bool(((nefc < 0) | (nefc > force.shape[1])).any()):
        raise ValueError("constraint row count exceeds capacity")
    rows = torch.arange(force.shape[1], device=force.device)[None, :]
    active = rows < nefc[:, None]
    c = mujoco.mjtConstraint
    contact = ((row_type == int(c.mjCNSTR_CONTACT_FRICTIONLESS))
               | (row_type == int(c.mjCNSTR_CONTACT_PYRAMIDAL))
               | (row_type == int(c.mjCNSTR_CONTACT_ELLIPTIC)))
    if bool((active & target_rows & ~contact).any()):
        raise ValueError("target contact address points to a non-contact row")
    masks = {
        "target_contact": contact & target_rows,
        "other_contact": contact & ~target_rows,
        "friction_dof": row_type == int(c.mjCNSTR_FRICTION_DOF),
        "joint_limit": row_type == int(c.mjCNSTR_LIMIT_JOINT),
        "equality": row_type == int(c.mjCNSTR_EQUALITY),
    }
    masks["other_constraint"] = ~torch.stack(tuple(masks.values())).any(dim=0)
    # Inactive storage may contain NaN/Inf as well as stale finite data. Mask
    # both factors before multiplication so even NaN*0 never enters the sum.
    signed = torch.where(active[:, :, None], jacobian, 0.) * torch.where(active, force, 0.)[:, :, None]
    if not bool(torch.isfinite(signed[active]).all()):
        raise ValueError("active constraint row has nonfinite generalized force")
    return {
        name: torch.where((active & mask)[:, :, None], signed, 0.).sum(dim=1)
        for name, mask in masks.items()
    }


def constraint_row_forces(env, *, dtype=None) -> dict[str, torch.Tensor]:
    """Read signed force classes from solved MJWarp rows, without mutating them."""
    data = env.sim.wp_data
    if hasattr(data.efc, "J_rownnz") and wp.to_torch(data.efc.J_rownnz).numel():
        raise ValueError("constraint diagnostic requires the verified dense Jacobian layout")
    count = int(wp.to_torch(data.nacon)[0])
    if not 0 <= count <= data.naconmax:
        raise ValueError("contact count exceeds capacity")
    nefc = wp.to_torch(data.nefc).long()
    force = wp.to_torch(data.efc.force)
    hammer, nail = _resolve_contact_geom_ids(env)
    target = target_contact_row_mask(
        nefc=nefc, row_capacity=data.njmax,
        geom=wp.to_torch(data.contact.geom)[:count],
        world=wp.to_torch(data.contact.worldid)[:count].long(),
        contact_type=wp.to_torch(data.contact.type)[:count],
        addresses=wp.to_torch(data.contact.efc_address)[:count].long(),
        hammer_ids=hammer, nail_ids=nail,
    )
    jacobian = wp.to_torch(data.efc.J)[:, :force.shape[1], :env.sim.wp_model.nv]
    if dtype is not None:
        jacobian, force = jacobian.to(dtype), force.to(dtype)
    return decompose_constraint_rows(jacobian, force, wp.to_torch(data.efc.type), nefc, target)


def native_constraint_projection(data, scratch: torch.Tensor, done: torch.Tensor) -> None:
    """Recompute the installed native dense FMA order into diagnostic-only storage."""
    from mujoco_warp._src.solver import update_constraint_init_qfrc_constraint_dense

    wp.synchronize_device(data.efc.force.device)
    wp.launch(update_constraint_init_qfrc_constraint_dense,
              dim=tuple(scratch.shape),
              inputs=[data.nefc, data.efc.J, data.efc.force, data.njmax, wp.from_torch(done)],
              outputs=[wp.from_torch(scratch)], device=data.efc.force.device)
    wp.synchronize_device(data.efc.force.device)


class RollingImpulseReader:
    """Rectified contact-masked ring sum with the production policy-step latch.

    ``substep_index`` preserves the global policy phase when attaching after a
    reset; per-world resets clear history but do not reset that shared clock.
    """

    def __init__(self, template: torch.Tensor, *, physics_dt: float,
                 window_substeps: int, decimation: int, substep_index: int = 0):
        if not math.isfinite(physics_dt) or physics_dt <= 0:
            raise ValueError("physics_dt must be finite and positive")
        if window_substeps < 1 or decimation < 1 or substep_index < 0:
            raise ValueError("window and decimation must be positive; clock nonnegative")
        self.physics_dt = physics_dt
        self.window_substeps = window_substeps
        self.decimation = decimation
        self.substep_index = substep_index
        self._buffer = template.new_zeros(*template.shape, window_substeps)
        self._rolling = torch.zeros_like(template)
        self._pulse = torch.zeros_like(template)

    @property
    def rolling(self) -> torch.Tensor:
        return self._rolling

    @property
    def impulse(self) -> torch.Tensor:
        return torch.maximum(self._rolling, self._pulse)

    def push(self, force: torch.Tensor, in_contact: torch.Tensor) -> None:
        if self.substep_index % self.decimation == 0:
            self._pulse.zero_()
        self._buffer[..., self.substep_index % self.window_substeps] = (
            force.abs() * self.physics_dt * in_contact[:, None]
        )
        self._rolling = self._buffer.sum(dim=-1)
        torch.maximum(self._pulse, self._rolling, out=self._pulse)
        self.substep_index += 1

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        idx = slice(None) if env_ids is None else env_ids
        self._buffer[idx] = 0.
        self._rolling[idx] = 0.
        self._pulse[idx] = 0.


class ConstraintLoadDiagnostic:
    """Observe solved substeps alongside the unchanged enforced load reader.

    Construct with an empty native ring (normally immediately after reset), then
    call ``sample`` exactly once after each native accumulator substep. Forward
    per-world resets to ``reset``. Returned tensors are independent snapshots.
    CPU/GPU synchronizations are intentional for bounded diagnostic replays;
    this observer is not suitable for silently enabling in large PPO runs.
    """

    def __init__(self, env):
        self._native = env._hammer_substep_impulse
        if bool(self._native._buf.any()) or bool(self._native._pulse.any()):
            raise ValueError("attach constraint diagnostic only with an empty native impulse history")
        self._cols = arm_dof_cols(env)
        self._baseline = self._native._last_off_qfrc.detach().clone()
        self._projection = torch.empty_like(wp.to_torch(env.sim.wp_data.qfrc_constraint))
        self._projection_done = torch.zeros(self._projection.shape[0], dtype=torch.bool,
                                            device=self._projection.device)
        self._next_substep = self._native._i
        self._dt = float(env.physics_dt)
        self._dec = int(env.cfg.decimation)
        self._window = self._native._window
        if self._native._dec != self._dec:
            raise ValueError("native and environment policy periods disagree")
        self._readers = {
            name: RollingImpulseReader(self._baseline, physics_dt=self._dt,
                                       window_substeps=self._window, decimation=self._dec,
                                       substep_index=self._next_substep)
            for name in ('production', 'target_contact', 'raw_constraint', 'noncontact_residual')
        }
        self.metadata = dict(
            schema='signed_constraint_matched_window_v1', joint_names=list(ARM_JOINT_NAMES),
            physics_dt_s=self._dt, window_substeps=self._window, window_s=self._window*self._dt,
            decimation=self._dec, policy_step_s=self._dec*self._dt,
            production_subtract_baseline=bool(self._native._subtract_baseline),
            load_units='N m s', signed_force_units='N m',
            target_contact='hammer/nail active constraint rows, contact-masked',
            noncontact_residual=('non-target residual, INCLUDING other contacts: '
                                 'qfrc_constraint - target_contact - production_baseline'),
            rolling='sum(abs(signed force)*physics_dt*contact) over last window_substeps',
            load='maximum rolling value observed within current policy step',
            caps_changed=False, enforced_reader_changed=False,
            reconstruction_gate='installed native dense Warp projection bit-exact; independent float64 class partition',
            grouped_float32_residual='retained as diagnostic, not a fixed relative-to-cancelled-total acceptance test',
        )

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        idx = slice(None) if env_ids is None else env_ids
        self._baseline[idx] = 0.
        for reader in self._readers.values(): reader.reset(env_ids)

    @torch.no_grad()
    def sample(self, env) -> dict:
        if self._native._i != self._next_substep + 1:
            raise RuntimeError("diagnostic must sample exactly once after each native impulse substep")
        if (float(env.physics_dt) != self._dt or int(env.cfg.decimation) != self._dec
                or self._native._window != self._window):
            raise RuntimeError("diagnostic timing changed after attachment")
        parts = constraint_row_forces(env)
        total = wp.to_torch(env.sim.wp_data.qfrc_constraint)
        reconstructed = sum(parts.values())
        # Grouped float32 class sums reorder native sequential FMA operations.
        # The captured cancellation failure is therefore checked in two distinct
        # ways: exact native arithmetic and independent signed partition identity.
        data = env.sim.wp_data
        native_constraint_projection(data, self._projection, self._projection_done)
        torch.testing.assert_close(self._projection, total, rtol=0, atol=0)
        force = wp.to_torch(data.efc.force)
        jacobian = wp.to_torch(data.efc.J)[:, :force.shape[1], :total.shape[1]]
        count = wp.to_torch(data.nefc).long()
        active = torch.arange(force.shape[1], device=force.device)[None, :] < count[:, None]
        products64 = (torch.where(active[:, :, None], jacobian, 0.).double()
                      * torch.where(active, force, 0.).double()[:, :, None])
        full64 = products64.sum(dim=1)
        sumabs64 = products64.abs().sum(dim=1)
        partition64 = sum(constraint_row_forces(env, dtype=torch.float64).values())
        partition_error = (partition64-full64).abs()
        partition_allowance = (2*count[:, None]+12)*torch.finfo(torch.float64).eps*sumabs64
        if not bool((partition_error <= partition_allowance).all()):
            raise AssertionError('signed constraint class partition does not reconstruct full float64 rows')
        k_u = 2*count[:, None].double()*(torch.finfo(torch.float32).eps/2)
        native_roundoff_bound = k_u/(1-k_u)*sumabs64
        signed = {name: value[:, self._cols].clone() for name, value in parts.items()}
        qfrc = total[:, self._cols].clone()
        baseline = self._baseline.clone() if self._native._subtract_baseline else torch.zeros_like(qfrc)
        contact = (self._native._sensor.data.found > 0).any(dim=-1)
        signals = dict(production=qfrc-baseline, target_contact=signed['target_contact'],
                       raw_constraint=qfrc, noncontact_residual=qfrc-signed['target_contact']-baseline)
        for name, value in signals.items(): self._readers[name].push(value, contact)
        mirror = self._readers['production']
        torch.testing.assert_close(mirror.rolling, self._native._rolling, rtol=1e-5, atol=1e-7)
        torch.testing.assert_close(mirror.impulse, self._native.impulse, rtol=1e-5, atol=1e-7)
        self._baseline = torch.where(contact[:, None], self._baseline, qfrc)
        self._next_substep += 1
        return dict(
            signed_qfrc=signed, qfrc_constraint=qfrc, production_baseline=baseline,
            baseline_updated=(~contact).clone(), in_contact=contact.clone(),
            rolling_impulse={name: reader.rolling.clone() for name, reader in self._readers.items()},
            load_impulse={name: reader.impulse.clone() for name, reader in self._readers.items()},
            native_impulse=self._native.impulse.clone(),
            reconstruction_error=(reconstructed-total)[:, self._cols].clone(),
            reconstruction_max_abs_all_dofs=(reconstructed-total).abs().amax(dim=-1),
            native_projection_error=(self._projection-total)[:, self._cols].clone(),
            partition_float64_error=partition_error[:, self._cols].clone(),
            native_vs_float64_error=(total.double()-full64)[:, self._cols].clone(),
            native_float32_roundoff_bound=native_roundoff_bound[:, self._cols].clone(),
            original_fixed_tolerance_exceeded=((reconstructed-total).abs() >
                                               1e-6+1e-4*total.abs())[:, self._cols].clone(),
            production_mirror_error=(mirror.impulse-self._native.impulse).clone(),
        )
