"""Bounded frozen-actor diagnostics; no training and no production-reader changes.

Run from a preserved study source tree plus explicitly hashed diagnostic files.
The original evaluator owns actor loading, clocks, native reset and context noise.
Every physical model array must match the original bank byte for byte.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import traceback

import numpy as np

REALIZATION_INVARIANTS = (
    'checkpoint_sha256', 'bank_sha256', 'physical_context_sha256',
    'initial_observation_sha256', 'saved_common_step_counter', 'completed_updates',
    'worlds', 'reset_seed', 'noise_schedule_sha256', 'observation_compute_calls',
    'noise_clock_origin', 'physics_dt_s', 'policy_dt_s', 'maximum_policy_steps',
    'impact_speed_contract', 'evaluator_source_sha256', 'load_signal_semantics',
    'context_reference_ids', 'split_impulse_campaign')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def flatten_tensors(value, prefix=''):
    """Detach diagnostic snapshots without retaining simulator tensor storage."""
    result = {}
    for key, child in value.items():
        name = f'{prefix}.{key}' if prefix else key
        if isinstance(child, dict):
            result.update(flatten_tensors(child, name))
        else:
            result[name] = child.detach().cpu().contiguous().numpy().copy()
    return result


def compare_bank(path, arrays, metadata, *, profile='legacy'):
    """Require byte-identical original physical, controller and observation state."""
    if profile != 'legacy':
        raise ValueError('unchanged-physics diagnostic requires legacy profile')
    with np.load(path, allow_pickle=False) as saved:
        old_metadata = json.loads(str(saved['__metadata__']))
        canonical = lambda value: json.dumps(value, sort_keys=True, separators=(',', ':'))
        if canonical(old_metadata) != canonical(metadata):
            raise ValueError('bank metadata/reset/noise/source contract differs')
        if set(saved.files) != set(arrays) | {'__metadata__'}:
            raise ValueError('bank fields differ')
        for name, value in arrays.items():
            previous = saved[name]
            if not np.isfinite(value).all():
                raise ValueError('nonfinite bank field: ' + name)
            if previous.dtype != value.dtype or previous.shape != value.shape:
                raise ValueError('bank dtype/shape differs: ' + name)
            if previous.tobytes() != value.tobytes():
                raise ValueError('unchanged-physics context differs: ' + name)
    return dict(archived_bank_sha256=digest(path), profile=profile,
                exact_all_arrays=True, exact_reset_observations_noise=True,
                declared_model_changes=[])


def depth_budget(trace, dt, *, stop_m=.032):
    """Disclose invalid-domain impulse without changing the actual reward."""
    contact = trace['contact'].astype(bool)
    force = np.maximum((trace['force_world'] * trace['axis']).sum(-1), 0.)
    force = np.where(contact, force, 0.)
    onset = np.flatnonzero(trace['started'])
    window = np.zeros(len(force), dtype=bool)
    complete = False
    if len(onset):
        start, count = int(onset[0]), round(.05 / dt)
        window[start:start + count] = True
        complete = len(force) >= start + count
    invalid = trace['raw_depth'] > stop_m
    return dict(raw_peak_depth_m=float(trace['raw_depth'].max()),
                raw_min_depth_m=float(trace['raw_depth'].min()),
                j50_complete=complete,
                j50_ns=float(force[window].sum() * dt),
                j50_above_stop_ns=float(force[window & invalid].sum() * dt),
                full_observed_ns=float(force.sum() * dt),
                full_observed_above_stop_ns=float(force[invalid].sum() * dt),
                above_stop_samples=int(invalid.sum()),
                meaning='recorded simulated force only; no physical-validity certification')


def compare_archived_trace(reference_path, current_path):
    """All archived fields must remain exact; new diagnostic columns are allowed."""
    differences = []
    with np.load(reference_path, allow_pickle=False) as previous, np.load(current_path, allow_pickle=False) as current:
        for key in previous.files:
            if key not in current.files:
                differences.append(dict(field=key, reason='missing'))
                continue
            before, after = previous[key], current[key]
            if before.shape != after.shape or before.dtype != after.dtype:
                differences.append(dict(field=key, reason='shape_or_dtype'))
            elif before.tobytes() != after.tobytes():
                differences.append(dict(field=key, reason='values',
                    max_absolute_difference=float(np.max(np.abs(before.astype(float)-after.astype(float))))))
        return dict(exact_all_archived_fields=not differences, compared_fields=len(previous.files),
                    additional_diagnostic_fields=len(set(current.files)-set(previous.files)), differences=differences)


def admit_trajectory(reference, current, parity, *, mode='strict_archive'):
    """Separate a new observed realization from reproduction of archived bytes."""
    if mode == 'strict_archive':
        if not parity['exact_all_archived_fields']:
            raise ValueError('observational replay changed an archived physical trajectory field')
        return dict(status='complete', archived_waveform_reproduced=True,
                    trajectory_contract=mode, numerical_tolerance_applied=False)
    if mode != 'new_realization':
        raise ValueError('unknown trajectory contract')
    for key in REALIZATION_INVARIANTS:
        if current[key] != reference[key]:
            raise ValueError('new realization invariant changed: '+key)
    if any(item['reason'] != 'values' for item in parity['differences']):
        raise ValueError('new realization changed archived trace structure')
    for key, expected in dict(attempts=32, native_terminals=32, unknown_contact_safety=0).items():
        if current['summary'][key] != expected or reference['summary'][key] != expected:
            raise ValueError('new realization lacks complete native episodes')
    if (len(current['contexts']) != 32 or len(reference['contexts']) != 32
            or [row['context'] for row in current['contexts']] != list(range(32))
            or [row['context'] for row in reference['contexts']] != list(range(32))):
        raise ValueError('new realization context identities changed')

    def categories(value, path=''):
        if isinstance(value, dict):
            return {k:v for key, child in value.items()
                    for k,v in categories(child, path+'/'+key).items()}
        if isinstance(value, list):
            return {k:v for i, child in enumerate(value)
                    for k,v in categories(child, path+'/'+str(i)).items()}
        return {path:value} if isinstance(value, (bool, str)) or value is None else {}

    before, after = categories(reference['contexts']), categories(current['contexts'])
    if before != after:
        raise ValueError('new realization changed archived context/phase safety category')
    return dict(status='collected_new_realization', trajectory_contract=mode,
                archived_waveform_reproduced=parity['exact_all_archived_fields'],
                exact_invariants=list(REALIZATION_INVARIANTS), exact_categorical_fields=len(before),
                numerical_tolerance_applied=False,
                interpretation='new diagnostic realization only; no waveform equivalence or universal numerical envelope')


def active_contact_pairs(*, nacon, geom, world, contact_type, addresses, nefc, row_type):
    """List active constraint-contact records, ignoring sensor entries and padding."""
    if not 0 <= nacon <= len(geom):
        raise ValueError('contact count exceeds capacity')
    pairs = []
    for i in range(nacon):
        if not int(contact_type[i]) & 1:
            continue
        w = int(world[i])
        if not 0 <= w < len(nefc):
            raise ValueError('contact references invalid world')
        rows = np.unique(addresses[i][addresses[i] >= 0])
        if not len(rows):
            continue
        if np.any(rows >= nefc[w]) or np.any(rows >= row_type.shape[1]):
            raise ValueError('contact references inactive constraint row')
        if not np.isin(row_type[w, rows], [5, 6, 7]).all():
            raise ValueError('contact address points to non-contact row')
        a, b = sorted(int(value) for value in geom[i])
        pairs.append((w, a, b, len(rows)))
    return pairs


def accumulate_contact_pairs(inventory, pairs, ticks, active_worlds, geom_names):
    """Count first-episode pair presence; counts do not measure force attribution."""
    for world, a, b, rows in pairs:
        if not active_worlds[world]:
            continue
        tick = int(ticks[world])
        pair = inventory.setdefault((a, b), dict(geom_ids=[a, b],
            geom_names=[geom_names[a], geom_names[b]], worlds={}))
        entry = pair['worlds'].setdefault(world, dict(first_tick=tick, last_tick=None,
            active_samples=0, contact_records=0, constraint_rows=0))
        entry['active_samples'] += entry['last_tick'] != tick
        entry['last_tick'] = tick
        entry['contact_records'] += 1
        entry['constraint_rows'] += rows


def observe_contact_pairs(env, inventory, active_worlds, geom_names):
    import warp as wp
    data = env.sim.wp_data
    def cpu(value):
        return wp.to_torch(value).detach().cpu().numpy()
    pairs = active_contact_pairs(nacon=int(cpu(data.nacon)[0]),
        geom=cpu(data.contact.geom), world=cpu(data.contact.worldid),
        contact_type=cpu(data.contact.type), addresses=cpu(data.contact.efc_address),
        nefc=cpu(data.nefc), row_type=cpu(data.efc.type))
    accumulate_contact_pairs(inventory, pairs,
        env._hammer_first_strike._substep_count.detach().cpu().numpy(),
        active_worlds.detach().cpu().numpy(), geom_names)


def payment_exposure(samples, gamma):
    """First-episode immediate payouts and prior survival, never a PPO objective."""
    if not 0 < gamma <= 1:
        raise ValueError('invalid discount')
    worlds = len(samples[0]['delta'])
    output = []
    for world in range(worlds):
        survival, step, payments = 1., 0, []
        for sample in samples:
            if not bool(sample['active'][world]):
                continue
            delta = float(sample['delta'][world])
            if not 0 <= delta <= 1:
                raise ValueError('delta outside probability domain')
            early = float(sample['ledger.early_paid'][world])
            reserve = float(sample['ledger.reserve_paid'][world])
            raw = float(sample['ledger.raw_impulse_payout'][world])
            post = float(sample['ledger.post_cat_impulse_payout'][world])
            if not (np.isclose(raw, early+reserve, rtol=1e-6, atol=1e-6)
                    and np.isclose(post, raw*(1-delta), rtol=1e-6, atol=1e-6)):
                raise ValueError('current payment/CaT accounting mismatch')
            if early or reserve:
                payments.append(dict(episode_policy_step=step+1, physics_tick=int(sample['tick'][world]),
                    early_raw=early, reserve_raw=reserve, delta=delta,
                    early_immediate=early*(1-delta), reserve_immediate=reserve*(1-delta),
                    prior_survival=survival, prior_ordinary_discount=gamma**step,
                    impulse_discounted_to_episode_start=gamma**step*survival*post,
                    true_done=bool(sample['true_done'][world])))
            survival *= 1-delta
            step += 1
        output.append(dict(context=world, first_episode_policy_steps=step, payments=payments,
                           final_survival_product=survival))
    return dict(gamma=gamma, contexts=output,
        semantics='fresh evaluation CaT; positive impulse component only, not full return/GAE/PPO objective')


def preserve_failure_packet(env, output, error):
    """Capture solved rows at the failing seam without accepting or advancing it."""
    import warp as wp
    from src.tasks.hammer.mdp.constraint_load_diagnostic import constraint_row_forces
    from src.tasks.hammer.mdp.contact_row_impulse import _resolve_contact_geom_ids
    data = env.sim.wp_data
    arrays = {}
    for name, value in {
        'efc_J':data.efc.J, 'efc_force':data.efc.force, 'efc_type':data.efc.type,
        'nefc':data.nefc, 'native_qfrc_constraint':data.qfrc_constraint,
        'contact_geom':data.contact.geom, 'contact_worldid':data.contact.worldid,
        'contact_type':data.contact.type, 'contact_efc_address':data.contact.efc_address,
        'nacon':data.nacon,
    }.items():
        arrays[name] = wp.to_torch(value).detach().cpu().numpy().copy()
    hammer, nail = _resolve_contact_geom_ids(env)
    arrays['target_hammer_geom_ids'] = np.array(sorted(hammer), dtype=np.int64)
    arrays['target_nail_geom_ids'] = np.array(sorted(nail), dtype=np.int64)
    native = env._hammer_substep_impulse
    arrays.update(flatten_tensors(dict(
        production_buffer=native._buf, production_baseline=native._last_off_qfrc,
        production_rolling=native._rolling, production_pulse=native._pulse,
        physics_tick=env._hammer_first_strike._substep_count)))
    parts = constraint_row_forces(env)
    arrays.update(flatten_tensors(parts, 'signed_class'))
    arrays['diagnostic_grouped_qfrc'] = sum(parts.values()).detach().cpu().numpy().copy()
    with (output/'constraint-failure.npz').open('xb') as stream:
        np.savez_compressed(stream, **arrays)
    write_json(output/'constraint-failure.json', dict(error=str(error),
        physics_dt_s=env.physics_dt, policy_dt_s=env.step_dt,
        native_substep_index=native._i, common_step_counter=env.common_step_counter,
        packet_sha256=digest(output/'constraint-failure.npz'),
        semantics='failure-only post-solver snapshot; strict reconstruction gate remains failed'))


def replay(args):
    import torch
    from mjlab.managers.manager_base import ManagerTermBase
    from mjlab.managers.metrics_manager import MetricsTermCfg
    from scripts import z1_reward_transform_eval as evaluator
    from scripts import z1_reward_transform as entry
    from src.tasks.hammer.mdp.constraint_load_diagnostic import ConstraintLoadDiagnostic

    if args.nail_profile != 'legacy':
        raise ValueError('unchanged-physics diagnostic requires legacy profile')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    checkpoint, bank = args.checkpoint.resolve(), args.bank.resolve()
    hashes = dict(checkpoint=digest(checkpoint), bank=digest(bank))
    if hashes != dict(checkpoint=args.checkpoint_sha256, bank=args.bank_sha256):
        write_json(output / 'failed.json', dict(reason='input SHA-256 differs', observed=hashes))
        raise ValueError('input SHA-256 differs')
    reference_path = args.reference_evaluation.resolve()
    reference = json.loads(reference_path.read_text())
    reference_trace = Path(reference['physics_trace'])
    if (reference['checkpoint_sha256'] != hashes['checkpoint']
            or reference['bank_sha256'] != hashes['bank']
            or reference['evaluator_source_sha256'] != digest(evaluator.__file__)
            or reference['split_impulse_campaign']['setting_id'] != args.setting
            or reference['physics_trace_sha256'] != digest(reference_trace)):
        write_json(output / 'failed.json', dict(reason='archived reference identity/source/trace mismatch'))
        raise ValueError('archived reference identity/source/trace mismatch')
    originals = {name: getattr(evaluator, name) for name in ('_recorder_class', '_noise_contract', 'bind_bank')}
    build_config = entry.build_config
    state = dict(policy_samples=[], ready=False, context=None, env=None, contact_pairs={})
    source_files = [Path(__file__), Path(evaluator.__file__),
                    Path(__import__(ConstraintLoadDiagnostic.__module__, fromlist=['']).__file__)]
    write_json(output / 'started.json', dict(schema='z1_nail_load_replay_v1',
        mode='frozen_actor_no_learning_native_horizon', setting=args.setting,
        trajectory_contract=args.trajectory_contract,
        nail_profile=args.nail_profile, checkpoint=str(checkpoint), bank=str(bank),
        reference_evaluation=str(reference_path), reference_evaluation_sha256=digest(reference_path),
        reference_trace_sha256=digest(reference_trace),
        input_sha256=hashes, sources={str(p): digest(p) for p in source_files},
        cat_state='fresh_evaluation_normalizers_not_training_state'))

    class PolicyEvidence(ManagerTermBase):
        def __init__(self, cfg, env):
            super().__init__(env)

        def reset(self, env_ids):
            pass

        def __call__(self, env):
            if not state['ready']:
                return torch.zeros(env.num_envs, device=env.device)
            hook = env.metrics_manager.cfg['cat_soft'].func
            tracker = env._hammer_first_strike
            telemetry = hook.constraint_telemetry()
            if not torch.equal(telemetry['delta'], env.extras['cat_delta']):
                raise RuntimeError('policy recorder delta is not the current hook delta')
            values = dict(tick=tracker._substep_count, active=~state['finished'],
                          delta=env.extras['cat_delta'], r_positive=env.extras['cat_r_pos'],
                          raw_reward=env.reward_buf, true_done=env.reset_buf,
                          load_cmax=hook._imp_cmax.expand(env.num_envs, -1),
                          velocity_cmax=hook._cat.running_maxes['joint_velocity_excess'].expand(env.num_envs, -1),
                          load_margin=hook._cat.raw_constraints['joint_impulse_excess'],
                          velocity_margin=hook._cat.raw_constraints['joint_velocity_excess'],
                          delta_load=telemetry['delta_impulse_per_joint'],
                          delta_velocity=telemetry['delta_velocity_per_joint'],
                          ledger=env._split_impulse.step)
            state['policy_samples'].append(flatten_tensors(values))
            return torch.zeros(env.num_envs, device=env.device)

    def configure(*a, **kw):
        task, cfg = build_config(*a, **kw)
        state['gamma'] = cfg.agent.algorithm.gamma
        cfg.env.metrics['nail_load_policy_evidence'] = MetricsTermCfg(func=PolicyEvidence, reduce='last')
        return task, cfg

    def recorder_class():
        Base = originals['_recorder_class']()

        class DiagnosticEvidence(Base):
            def __init__(self, cfg, env):
                super().__init__(cfg, env)
                self.observer = None
                state['recorder'] = self

            def reset(self, env_ids):
                super().reset(env_ids)
                if self.observer is not None:
                    self.observer.reset(env_ids)
                if state['ready']:
                    ids = slice(None) if env_ids is None else env_ids
                    state['finished'][ids] = True

            def __call__(self, env):
                result = super().__call__(env)
                if self.observer is None:
                    raise RuntimeError('load observer was not initialized at the matched reset')
                try:
                    sample = self.observer.sample(env)
                except Exception as error:
                    preserve_failure_packet(env, output, error)
                    raise
                self.samples[-1].update(flatten_tensors(sample, 'diagnostic'))
                observe_contact_pairs(env, state['contact_pairs'], ~state['finished'], state['geom_names'])
                controller = env._sampled_pd500
                values = {name: getattr(controller, name) for name in
                          ('requested_joint_position', 'applied_joint_position', 'applied_kp',
                           'applied_kd')}
                values.update({name: getattr(controller, name)[:, controller.ids] for name in
                               ('requested_torque', 'torque', 'saturated')})
                self.samples[-1].update(flatten_tensors(values, 'controller'))
                return result
        return DiagnosticEvidence

    def noise_contract(env, *a, **kw):
        metadata = originals['_noise_contract'](env, *a, **kw)
        order = list(env.metrics_manager.cfg)
        if not (order.index('cat_soft') < order.index('split_impulse_accounting')
                < order.index('nail_load_policy_evidence')):
            raise RuntimeError('policy evidence must follow current CaT and split accounting')
        state['env'] = env
        controller = env._sampled_pd500
        state['controller_metadata'] = dict(
            joint_names=['joint'+str(i) for i in range(1, 7)],
            actuator_ids=controller.ids.detach().cpu().tolist(),
            qpos_ids=controller.qids[controller.ids].detach().cpu().tolist(),
            dof_ids=controller.vids[controller.ids].detach().cpu().tolist(),
            effort_limits_nm=controller.limits[controller.ids].detach().cpu().tolist(),
            snapshot_convention='after sim.step and original substep metrics; solved forces and integrated qpos/qvel; derived site kinematics retain native one-substep convention')
        state['finished'] = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        state['geom_names'] = {i:env.sim.mj_model.geom(i).name for i in range(env.sim.mj_model.ngeom)}
        state['recorder'].observer = ConstraintLoadDiagnostic(env)
        state['ready'] = True
        return metadata

    def bind(path, arrays, metadata, *, create):
        if create:
            raise ValueError('diagnostics must use the immutable archived bank')
        state['context'] = compare_bank(path, arrays, metadata, profile=args.nail_profile)
        write_json(output / 'context-binding.json', state['context'])
        return dict(bank_sha256=digest(path),
                    physical_context_sha256=evaluator.array_digest({k: v for k, v in arrays.items() if not k.startswith('obs.')}),
                    initial_observation_sha256=evaluator.array_digest({k: v for k, v in arrays.items() if k.startswith('obs.')}))

    try:
        entry.build_config = configure
        evaluator._recorder_class = recorder_class
        evaluator._noise_contract = noise_contract
        evaluator.bind_bank = bind
        result = evaluator.evaluate(checkpoint, output / 'evaluation', bank, args.device,
                                    split_impulse_setting=args.setting)
        policy = state['policy_samples']
        if not policy:
            raise ValueError('no policy-boundary evidence recorded')
        with (output / 'policy-evidence.npz').open('xb') as stream:
            np.savez_compressed(stream, **{k: np.stack([sample[k] for sample in policy]) for k in policy[0]})
        write_json(output / 'payment-exposure.json', payment_exposure(policy, state['gamma']))
        parity = compare_archived_trace(reference_trace, result['physics_trace'])
        write_json(output / 'trajectory-parity.json', parity)
        admission = admit_trajectory(reference, result, parity, mode=args.trajectory_contract)
        budgets = []
        with np.load(result['physics_trace'], allow_pickle=False) as raw:
            for row in result['contexts']:
                prefix = f"context_{row['context']:02d}."
                trace = {key[len(prefix):]: raw[key] for key in raw.files if key.startswith(prefix)}
                budgets.append(dict(context=row['context'], native_terminal=row['native_terminal'],
                                    **depth_budget(trace, result['physics_dt_s'])))
        if hashes != dict(checkpoint=digest(checkpoint), bank=digest(bank)):
            raise ValueError('archived inputs changed during replay')
        write_json(output / 'complete.json', dict(schema='z1_nail_load_replay_v1', **admission,
            input_sha256=hashes, context_binding=state['context'],
            trajectory_parity=parity,
            diagnostic_metadata=state['recorder'].observer.metadata,
            contact_pair_inventory=dict(pairs=list(state['contact_pairs'].values()),
                semantics='first native episode only; CONSTRAINT contacts with active contact rows; unordered geom pairs; per-world active sample/contact-record/row counts, not force attribution'),
            controller_metadata=state['controller_metadata'],
            evaluation_summary=result['summary'], depth_budgets=budgets,
            artifacts={str(path.relative_to(output)): digest(path) for path in output.rglob('*') if path.is_file()},
            limitations=['unchanged physics and frozen actor; not retraining',
                         'native horizon only; no recovery guarantee beyond native termination',
                         'fresh evaluation CaT normalizers; no trained-pressure claim']))
        return output
    except BaseException as error:
        recorder = state.get('recorder')
        if recorder is not None and recorder.samples:
            common = set.intersection(*(set(sample) for sample in recorder.samples))
            with (output/'partial-vector-physics.npz').open('xb') as stream:
                np.savez_compressed(stream, **{key:np.stack([s[key] for s in recorder.samples]) for key in common})
        if state['policy_samples'] and not (output/'policy-evidence.npz').exists():
            with (output/'partial-policy-evidence.npz').open('xb') as stream:
                np.savez_compressed(stream, **{key:np.stack([s[key] for s in state['policy_samples']])
                                              for key in state['policy_samples'][0]})
        if not (output / 'failed.json').exists():
            write_json(output / 'failed.json', dict(type=type(error).__name__, error=str(error), traceback=traceback.format_exc()))
        raise
    finally:
        entry.build_config = build_config
        for name, original in originals.items():
            setattr(evaluator, name, original)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--checkpoint-sha256', required=True)
    parser.add_argument('--bank', required=True, type=Path)
    parser.add_argument('--bank-sha256', required=True)
    parser.add_argument('--reference-evaluation', required=True, type=Path)
    parser.add_argument('--setting', required=True, choices=('S01', 'S02', 'S04', 'S05'))
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--nail-profile', choices=('legacy',), default='legacy')
    parser.add_argument('--trajectory-contract', choices=('strict_archive', 'new_realization'),
                        default='strict_archive')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    print(replay(args), flush=True)


if __name__ == '__main__':
    main()
