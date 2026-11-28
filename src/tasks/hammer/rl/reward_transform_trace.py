"""Read-only rollout population summaries for the controlled CaT reward ablation.

Clone pre-reset tensors on device, then reduce after the existing return computation.
No constraint evaluation, normalizer updates, random draws, or model forwards.
"""
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path

import torch

from src.tasks.hammer.cat.keys import CAT_DELTA_KEY, CAT_R_POS_KEY

_MISSING = object()
_LIMIT = 32 * 1024**2


def _need(condition, message):
    if not condition:
        raise ValueError(message)


def _clone(value):
    return value.detach().clone()


def _summary(value, *, per_joint=False):
    value = value.reshape(-1, value.shape[-1]) if per_joint else value.reshape(-1)
    _need(bool(torch.isfinite(value).all()), 'nonfinite reward-transform telemetry')
    value = value.float()
    return {name: reduction(dim=0).cpu().tolist() for name, reduction in
            (('mean', value.mean), ('sum', value.sum), ('min', value.amin), ('max', value.amax))}


class _RewardTransformTrace:
    def __init__(self, runner, path, max_bytes, max_updates):
        self.env, self.alg = runner.env.unwrapped, runner.alg
        self.mode = self.alg.cat_reward_transform
        self.motor_max_p = getattr(runner, 'study_cell', {}).get('precontact_motor_demand', {}).get('max_p')
        _need(self.mode in ('preserve_negative', 'reference_clipped'), 'unknown reward transform')
        _need(type(max_bytes) is int and 0 < max_bytes <= _LIMIT, 'invalid trace byte cap')
        _need(type(max_updates) is int and 0 < max_updates <= 500, 'invalid trace update cap')
        self.path = Path(path)
        _need(self.path.is_absolute(), 'trace output must be absolute')
        self.names = tuple(self.env.reward_manager.active_terms)
        _need(0 < len(self.names) <= 64 and len(set(self.names)) == len(self.names), 'invalid reward terms')
        _need(self.env.reward_manager._scale_by_dt is True and math.isfinite(self.env.step_dt)
              and self.env.step_dt > 0, 'trace requires dt-scaled rewards')
        self.hook = self.env.metrics_manager.cfg['cat_soft'].func
        self.steps = self.alg.storage.num_transitions_per_env
        self.buffer, self.updates, self.written = [], 0, 0
        self.cap, self.max_updates = max_bytes, max_updates
        self.original_metrics = self.env.metrics_manager.compute
        self.original_returns = self.alg.compute_returns
        self.previous_metrics = self.env.metrics_manager.__dict__.get('compute', _MISSING)
        self.previous_returns = self.alg.__dict__.get('compute_returns', _MISSING)
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        self.stream = os.fdopen(fd, 'wb', buffering=0)
        self.env.metrics_manager.compute = self.metrics
        self.alg.compute_returns = self.returns

    def metrics(self, *args, **kwargs):
        result = self.original_metrics(*args, **kwargs)
        env, cm = self.env, self.hook._cat
        _need(self.updates < self.max_updates and len(self.buffer) < self.steps
              and self.alg.storage.step == len(self.buffer), 'trace collection/storage step mismatch')
        _need(tuple(env.reward_manager.active_terms) == self.names, 'reward term order changed')
        terms = _clone(env.reward_manager._step_reward) * env.step_dt
        _need(terms.shape == (env.num_envs, len(self.names)), 'invalid reward ledger shape')
        negative = self.hook._neg_idx
        _need(isinstance(negative, list), 'CaT negative producer indices are not initialized')
        row = {name: _clone(value).reshape(env.num_envs) for name, value in (
            ('raw', env.reward_buf), ('positive', env.extras[CAT_R_POS_KEY]),
            ('delta', env.extras[CAT_DELTA_KEY]), ('done', env.reset_buf),
            ('timeout', env.reset_time_outs), ('terminated', env.reset_terminated),
            ('value', self.alg.transition.values))}
        row['terms'] = terms
        # Match the hook's producer reduction order: sum weighted rates, then multiply dt.
        row['negative_producer_sum'] = _clone(env.reward_manager._step_reward[:, negative]).sum(1) * env.step_dt
        row['probs'] = {name: _clone(value) for name, value in cm.probs.items()}
        row['margins'] = {name: _clone(value) for name, value in cm.raw_constraints.items()}
        row['cmax'] = {name: _clone(value).reshape(-1) for name, value in cm.running_maxes.items()}
        if 'joint_impulse_excess' in cm.probs:
            row['cmax']['joint_impulse_excess'] = _clone(self.hook._imp_cmax).reshape(-1)
        split = getattr(env,'_split_impulse',None)
        if split is not None:
            row['split_impulse'] = {name:_clone(value) for name,value in split.step.items()}
        self.buffer.append(row)
        return result

    def returns(self, *args, **kwargs):
        result = self.original_returns(*args, **kwargs)
        st = self.alg.storage
        _need(len(self.buffer) == self.steps and st.step == self.steps, 'trace requires a complete rollout')
        _need(self.alg.cat_reward_transform == self.mode, 'reward transform changed during trace')
        stack = lambda key: torch.stack([row[key] for row in self.buffer])
        raw, positive, delta = (stack(key) for key in ('raw', 'positive', 'delta'))
        done, timeout, terminated, values = (stack(key) for key in ('done', 'timeout', 'terminated', 'value'))
        reference = raw * (1. - delta)
        selected = raw - delta * positive if self.mode == 'preserve_negative' else reference.clamp_min(0.)
        bootstrap = (1. - delta) * self.alg.gamma * values * timeout.to(raw.dtype)
        expected = selected + bootstrap
        _need(torch.equal(st.values.reshape_as(values), values), 'trace value join mismatch')
        _need(torch.equal(st.soft_dones.reshape_as(delta), delta), 'trace soft mask join mismatch')
        _need(torch.equal(st.dones.reshape_as(done), done), 'trace hard mask join mismatch')
        _need(torch.equal(done.bool(), timeout.bool() | terminated.bool()), 'trace reset mask mismatch')
        _need(torch.allclose(st.rewards.reshape_as(expected), expected, rtol=1e-6, atol=1e-7),
              'trace reward/bootstrap join mismatch')
        reward = dict(raw=raw, positive=positive, negative_raw_minus_positive=raw-positive,
                      negative_producer_sum=stack('negative_producer_sum'),
                      selected_before_bootstrap=selected, timeout_bootstrap=bootstrap,
                      stored_after_bootstrap=st.rewards)
        constraints, cmax = {}, {}
        for name in self.buffer[0]['probs']:
            probs = torch.stack([row['probs'][name] for row in self.buffer])
            _need(probs.shape[:2] == raw.shape and bool(((probs >= 0) & (probs <= 1)).all()),
                  'invalid constraint probability shape/range')
            constraints[name] = dict(per_joint=_summary(probs, per_joint=True),
                                     aggregate=_summary(probs.amax(-1)))
            if name in self.buffer[0]['margins']:
                margins = torch.stack([row['margins'][name] for row in self.buffer])
                constraints[name]['raw_margin_per_joint'] = _summary(margins, per_joint=True)
        aggregate = torch.stack([torch.stack([row['probs'][name].amax(-1) for name in constraints]).amax(0)
                                 for row in self.buffer])
        _need(torch.equal(aggregate, delta), 'trace aggregate constraint/delta mismatch')
        for name in self.buffer[0]['cmax']:
            value = torch.stack([row['cmax'][name] for row in self.buffer])
            cmax[name] = dict(**_summary(value, per_joint=True), first=value[0].cpu().tolist(),
                             last=value[-1].cpu().tolist())
        fraction = lambda value: value.float().mean().cpu().item()
        terms = stack('terms')
        envelope = dict(schema='z1_reward_transform_trace_v1', update=self.updates,
            cat_reward_transform=self.mode, num_envs=self.env.num_envs, rollout_steps=self.steps,
            samples=raw.numel(), policy_dt_s=self.env.step_dt, gamma=self.alg.gamma, lam=self.alg.lam,
            reward={key: _summary(value) for key, value in reward.items()},
            reward_terms={name: _summary(terms[..., i]) for i, name in enumerate(self.names)},
            negative_semantics='RAW_MINUS_ACTUAL_CAT_R_POS_AND_SEPARATE_WEIGHTED_PRODUCER_RATE_SUM_TIMES_DT',
            raw_net_negative_fraction=fraction(raw < 0), reference_unclipped_negative_fraction=fraction(reference < 0),
            actually_clipped_fraction=0. if self.mode == 'preserve_negative' else fraction(reference < 0),
            timeout_fraction=fraction(timeout), hard_done_fraction=fraction(done),
            hard_termination_fraction=fraction(terminated), delta=_summary(delta),
            continuation_mask=_summary((1.-delta) * (~done.bool()).to(delta.dtype)),
            constraints=constraints, cmax=cmax, join_verified=True)
        if 'split_impulse' in self.buffer[0]:
            envelope['split_impulse'] = {name:_summary(torch.stack([row['split_impulse'][name] for row in self.buffer]))
                for name in self.buffer[0]['split_impulse']}
        motor_key = 'joint_precontact_motor_demand'
        peak_key = motor_key if motor_key in constraints else 'joint_peak_contact_torque'
        if peak_key in constraints:
            candidate = torch.stack([row['probs'][peak_key].amax(-1) for row in self.buffer])
            incumbent = torch.stack([
                torch.stack([prob.amax(-1) for name, prob in row['probs'].items()
                             if name != peak_key]).amax(0) for row in self.buffer])
            increase = (candidate - incumbent).clamp_min(0)
            envelope['motor_increment' if peak_key == motor_key else 'peak_increment'] = dict(
                raised_steps=int((increase > 1e-7).sum()),
                raised_from_zero_steps=int(((increase > 1e-7) & (incumbent == 0)).sum()),
                delta_increase=_summary(increase))
            if peak_key == motor_key and self.motor_max_p == .5 and self.hook._cat.min_p == 0.:
                delta_at_point_two = torch.maximum(incumbent, candidate * (.2 / .5))
                difference = delta - delta_at_point_two
                envelope['motor_ceiling_comparison'] = dict(
                    baseline_max_p=.2, raised_steps=int((difference > 1e-7).sum()),
                    delta_increase=_summary(difference))
        body = (json.dumps(envelope, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
        _need(self.written + len(body) <= self.cap, 'trace byte cap exceeded')
        offset = 0
        while offset < len(body):
            count = self.stream.write(body[offset:])
            _need(type(count) is int and count > 0, 'trace write made no progress')
            offset += count
        self.written += len(body)
        self.updates += 1
        self.buffer.clear()
        return result

    def close(self):
        for obj, name, previous in ((self.env.metrics_manager, 'compute', self.previous_metrics),
                                    (self.alg, 'compute_returns', self.previous_returns)):
            if previous is _MISSING:
                obj.__dict__.pop(name, None)
            else:
                setattr(obj, name, previous)
        if self.stream is not None:
            stream, self.stream = self.stream, None
            try:
                os.fsync(stream.fileno())
            finally:
                stream.close()


@contextmanager
def attach_reward_transform_trace(runner, output_path, *, max_bytes=_LIMIT, max_updates=500):
    """Attach before learn(); write one bounded JSONL row per full population rollout."""
    trace = _RewardTransformTrace(runner, output_path, max_bytes, max_updates)
    try:
        yield trace
        _need(not trace.buffer, 'trace ended with an unjoined partial rollout')
    finally:
        trace.close()
