"""Offline summaries and pairing checks for explicit safety diagnostic profiles."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np


def threshold_stats(values, mask, caps, dt):
    """Keep excluded timestamps as gaps so distinct exceedance intervals never merge."""
    values, mask, caps = np.asarray(values), np.asarray(mask, dtype=bool), np.asarray(caps)
    if values.ndim != 2 or values.shape[1] != 6 or mask.shape != values.shape[:1] or caps.shape != (6,):
        raise ValueError('expected all-six-joint timeline, mask and caps')
    exceeded = (values > caps) & mask[:, None]
    entries = exceeded & ~np.vstack((np.zeros((1,6), dtype=bool), exceeded[:-1]))
    observed = values[mask]
    return dict(observed_samples=int(mask.sum()), caps=caps.tolist(),
        max_ratio_per_joint=(observed/caps).max(0).tolist() if len(observed) else [None]*6,
        exceeded_per_joint=exceeded.any(0).tolist(), samples_per_joint=exceeded.sum(0).tolist(),
        duration_s_per_joint=(exceeded.sum(0)*dt).tolist(), events_per_joint=entries.sum(0).tolist(),
        integrated_excess_per_joint=((np.maximum(values-caps,0)*mask[:,None]).sum(0)*dt).tolist(),
        integrated_excess_units='signal_units times seconds',
        normalized_excess_burden_s_per_joint=((np.maximum(values/caps-1,0)*mask[:,None]).sum(0)*dt).tolist())


def trace_summary(trace, *, dt, horizon_s, velocity_cap, load_caps, native_boundary_tick):
    ticks = trace['tick'].astype(int)
    accepted = np.flatnonzero(trace['started'])
    onset = int(accepted[0]) if len(accepted) else None
    relative = ticks-ticks[onset] if onset is not None else np.full(len(ticks), -1)
    physical = trace['contact'].astype(bool)
    phases = dict(all_observed=np.ones(len(ticks),dtype=bool), before_accepted_contact=relative < 0,
        accepted_0_50ms=(relative >= 0)&(relative < 200),
        accepted_50_200ms=(relative >= 200)&(relative < 800),
        accepted_200_500ms=(relative >= 800)&(relative < 2000),
        physical_nail_contact=physical, physical_nail_noncontact=~physical,
        ground_contact_timestamps=trace['ground_contact'].astype(bool),
        other_constraint_contact_timestamps=trace['other_constraint_contact'].astype(bool))
    force = trace['force_world'].astype(float)
    axial = np.maximum((force*trace['axis']).sum(-1),0)*physical
    windows = {}
    physical_windows = {}
    physical_indices = np.flatnonzero(physical)
    physical_onset = int(physical_indices[0]) if len(physical_indices) else None
    physical_relative = ticks-ticks[physical_onset] if physical_onset is not None else np.full(len(ticks),-1)
    for milliseconds in (50, 200, 500):
        mask = (relative >= 0)&(relative < round(milliseconds/1000/dt))
        required = round(milliseconds/1000/dt)
        complete = onset is not None and int(mask.sum()) == required
        physical_mask=(physical_relative>=0)&(physical_relative<required)
        physical_complete=physical_onset is not None and int(physical_mask.sum())==required
        physical_windows[str(milliseconds)+'ms']=dict(complete=physical_complete,
            observed_samples=int(physical_mask.sum()),required_samples=required,
            observed_axial_impulse_ns=float(axial[physical_mask].sum()*dt),
            axial_impulse_ns=float(axial[physical_mask].sum()*dt) if physical_complete else None,
            peak_axial_force_n=float(axial[physical_mask].max()) if physical_mask.any() else None)
        windows[str(milliseconds)+'ms'] = dict(complete=complete, observed_samples=int(mask.sum()),
            required_samples=required, observed_axial_impulse_ns=float(axial[mask].sum()*dt),
            axial_impulse_ns=float(axial[mask].sum()*dt) if complete else None,
            peak_axial_force_n=float(axial[mask].max()) if mask.any() else None)
    requested = windows[str(round(horizon_s*1000))+'ms']
    native_prefix = ticks <= native_boundary_tick if native_boundary_tick is not None else np.zeros(len(ticks),dtype=bool)
    contact_starts = physical & ~np.r_[False,physical[:-1]]
    first_physical = np.flatnonzero(physical)
    end = int(first_physical[0]) if len(first_physical) else len(ticks)
    head = trace['head'][:end]
    axis = trace['axis'][0]
    windup = float(np.max(-((head-head[0])*axis).sum(-1))) if len(head) else None
    return dict(accepted_onset_tick=int(ticks[onset]) if onset is not None else None,
        physical_onset_tick=int(ticks[physical_onset]) if physical_onset is not None else None,
        physical_to_accepted_delay_s=(float((ticks[onset]-ticks[physical_onset])*dt) if onset is not None and physical_onset is not None else None),
        observed_end_tick=int(ticks[-1]), original_native_boundary_tick=native_boundary_tick,
        original_200ms_window_complete=windows['200ms']['complete'],
        requested_window_complete=requested['complete'],
        requested_safety_status=('UNKNOWN_NO_ACCEPTED_CONTACT' if onset is None else
            'OBSERVED_REQUESTED_WINDOW' if requested['complete'] else 'UNKNOWN_INCOMPLETE_REQUESTED_WINDOW'),
        phases={name:dict(observed_samples=int(mask.sum()),
            velocity=threshold_stats(np.abs(trace['qvel']),mask,np.repeat(velocity_cap,6),dt),
            load=threshold_stats(trace['load'],mask,load_caps,dt)) for name,mask in phases.items()},
        windows=windows, windows_anchor='first accepted-contact sample',
        physical_windows=physical_windows,physical_windows_anchor='first physical nail-contact sample, regardless of acceptance',
        original_native_boundary_episode_impulse_ns=(float(axial[native_prefix].sum()*dt)
            if native_boundary_tick is not None else None),
        observed_episode_axial_impulse_ns=float(axial.sum()*dt),
        observed_200_500ms_axial_impulse_ns=float(axial[phases['accepted_200_500ms']].sum()*dt),
        recontacts=max(0,int(contact_starts.sum())-1),
        ground_contact_samples=int(trace['ground_contact'].sum()),
        first_ground_tick=int(ticks[np.flatnonzero(trace['ground_contact'])[0]]) if trace['ground_contact'].any() else None,
        raw_peak_depth_m=float(trace['raw_depth'].max()), raw_final_depth_m=float(trace['raw_depth'][-1]),
        raw_above_32mm_samples=int((trace['raw_depth']>.032).sum()),
        prephysical_contact_windup_m=windup,
        prephysical_contact_path_rms_m=float(np.sqrt(np.mean(trace['nearest_path_error'][:end]**2))) if end else None,
        prephysical_contact_apex_distance_min_m=float(trace['apex_distance'][:end].min()) if end else None,
        prephysical_contact_progress_max=float(trace['committed_progress'][:end].max()) if end else None)


def native_boundary(policy_samples, world):
    for sample in policy_samples:
        if sample['active'][world] and sample['original_terminal'][world]:
            return int(sample['tick'][world])
    return None


def summarize_diagnostic(result, policy_samples, identity, velocity_cap, load_caps):
    rows = []
    with np.load(result['physics_trace'], allow_pickle=False) as archive:
        for context, old in enumerate(result['contexts']):
            prefix = f'context_{context:02d}.'
            trace = {key[len(prefix):]:archive[key] for key in archive.files if key.startswith(prefix)}
            summary = trace_summary(trace, dt=result['physics_dt_s'], horizon_s=identity['horizon_s'],
                velocity_cap=velocity_cap, load_caps=load_caps, native_boundary_tick=native_boundary(policy_samples,context))
            summary['instrument_errors_max_abs'] = {key:float(np.max(np.abs(trace['diagnostic.'+key]))) for key in
                ('native_projection_error','production_mirror_error','partition_float64_error')}
            rows.append(dict(context=context, productive=old['productive'], accepted_contact=old['accepted_contact'],
                actual_episode_terminal=old['native_terminal'], evaluator_censor_reason=old['censor_reason'],
                actual_termination_reasons=old['native_measurements']['termination_reasons'],
                impact_speed_mps=old['impact_speed_mps'],
                frozen_first_strike_j50_ns=old['native_measurements']['native']['delivered_impulse_ns'], **summary))
    return dict(identity=identity, attempts=32, contexts=rows,
        requested_window_complete=sum(row['requested_window_complete'] for row in rows),
        force_threshold_n=None, depth_30mm_role='descriptive reference only; not success/failure criterion',
        ground_phase_semantics='native rolling/latching load at ground-contact timestamps, NOT ground-attributed impulse',
        timing_semantics='first native accepted-contact sample included; exact windows differ from rounded policy terminal',
        prefix_comparator='first200 exact window and original native terminal prefix stored separately',
        training_horizon_scope='200–500ms suffix is out-of-training-horizon evaluation')


def prefix_sample_count(ticks, boundary):
    ticks=np.asarray(ticks)
    if not np.array_equal(ticks,np.arange(1,len(ticks)+1)):
        raise ValueError('first-episode ticks must be contiguous starting at1')
    return len(ticks) if boundary is None else int(np.searchsorted(ticks,boundary,side='right'))


def compare_prefix(reference, current, policy_samples):
    """Record every archived raw-field difference; do not select or reject outcomes."""
    keys = ('checkpoint_sha256','bank_sha256','physical_context_sha256','initial_observation_sha256',
            'noise_schedule_sha256','physics_dt_s','policy_dt_s','impact_speed_contract')
    mismatches = [key for key in keys if reference[key] != current[key]]
    if mismatches:
        raise ValueError('pre200 causal protocol identity mismatch: '+','.join(mismatches))
    rows = []
    with np.load(reference['physics_trace'],allow_pickle=False) as old, np.load(current['physics_trace'],allow_pickle=False) as new:
        for world in range(32):
            boundary = native_boundary(policy_samples, world)
            prefix = f'context_{world:02d}.'
            fields = {}
            current_count=prefix_sample_count(new[prefix+'tick'],boundary)
            prefix_sample_count(old[prefix+'tick'],None)
            for key in old.files:
                if not key.startswith(prefix): continue
                x, y = old[key], new[key]
                count = min(len(x),len(y),current_count)
                same = x[:count].dtype == y[:count].dtype and x[:count].shape == y[:count].shape
                fields[key[len(prefix):]] = dict(archive_samples=len(x), diagnostic_native_prefix_samples=current_count,native_boundary_tick=boundary,
                    compared_samples=count, shape_dtype_match=same,
                    exact_compared_bytes=same and x[:count].tobytes()==y[:count].tobytes(),
                    max_abs_difference=float(np.max(np.abs(x[:count].astype(float)-y[:count].astype(float)))) if count and same else None)
            old_row, new_row = reference['contexts'][world], current['contexts'][world]
            rows.append(dict(context=world, fields=fields,
                archived_categories={k:old_row[k] for k in ('productive','accepted_contact')},
                new_categories={k:new_row[k] for k in ('productive','accepted_contact')}))
    return dict(applicable=True, fixed_pre200_protocol_verified=True, unchanged_input_keys=list(keys),
        interpretation='eligible deterministic protocol comparator; numerical realization differs may occur; no archived byte-equivalence or causal prefix-change claim',
        contexts=rows)


def audit_pair(full_dir, half_dir):
    from scripts.z1_nail_load_replay import digest
    full_dir, half_dir = Path(full_dir), Path(half_dir)
    receipts = [json.loads((path/'complete.json').read_text()) for path in (full_dir,half_dir)]
    a, b = [item['identity'] for item in receipts]
    if (a['action_mode'] != 'full' or b['action_mode'] != 'half_position'
            or a['seed_index'] != b['seed_index'] or a['action_noise_seed'] != b['action_noise_seed']
            or receipts[0]['input_sha256'] != receipts[1]['input_sha256']
            or receipts[0]['actor_state_sha256'] != receipts[1]['actor_state_sha256']):
        raise ValueError('pair identity differs')
    paths = [path/'action-evidence.npz' for path in (full_dir,half_dir)]
    if any(digest(path) != receipt['action_evidence_sha256'] for path,receipt in zip(paths,receipts)):
        raise ValueError('pair action evidence hash differs')
    with np.load(paths[0],allow_pickle=False) as x, np.load(paths[1],allow_pickle=False) as y:
        for data in (x,y):
            shape=data['z'].shape
            if len(shape)!=3 or shape[0]==0 or shape[1:]!=(32,13):
                raise ValueError('paired noise requires nonempty T x32x13 tape')
            if not np.array_equal(data['global_policy_step'],np.broadcast_to(np.arange(shape[0])[:,None],(shape[0],32))):
                raise ValueError('paired global policy steps differ')
            for key in ('mean','learned_std','effective_std','additive_noise','raw_action','wrapper_clipped','activity_mask'):
                if data[key].shape!=shape or not np.isfinite(data[key]).all():
                    raise ValueError('invalid paired action evidence: '+key)
            if not (np.array_equal(data['additive_noise'],data['effective_std']*data['z'])
                    and np.array_equal(data['raw_action'],data['mean']+data['additive_noise'])
                    and np.array_equal(data['wrapper_clipped'],np.clip(data['raw_action'],-1,1))):
                raise ValueError('paired sample/noise/clipping arithmetic differs')
        n = min(len(x['z']),len(y['z']))
        if not (np.array_equal(x['z'][:n],y['z'][:n])
                and np.array_equal(x['learned_std'][:n],y['learned_std'][:n])
                and np.array_equal(x['effective_std'],x['learned_std'])
                and np.array_equal(y['effective_std'][:,:,6:],y['learned_std'][:,:,6:])
                and np.array_equal(y['effective_std'][:,:,:6],y['learned_std'][:,:,:6]*.5)):
            raise ValueError('paired z or position-only std scale differs')
        return dict(status='PASS', shared_global_policy_steps=n, worlds_per_step=32, channels_per_step=13,
            action_seed=a['action_noise_seed'], complete_step_counts=[len(x['z']),len(y['z'])],
            exact_z=True, unchanged_gain_speed_std=True, exactly_half_position_std=True,
            scope='same globalstep/context standardizednoise; means/observations/actions may diverge after firststep')


def validate_result(directory, *, setting=None, seed_index=None, action_mode=None, receipt=None):
    """Outcome-neutral completion admission for campaign orchestration."""
    from scripts.z1_nail_load_replay import digest
    from scripts.z1_safety_diagnostics import diagnostic_identity
    directory=Path(directory)
    complete=json.loads((directory/'complete.json').read_text()) if receipt is None else receipt
    if (complete['status']!='collected_new_realization' or complete['contexts']!=32
            or complete['actor_state_unchanged'] is not True
            or complete['context_binding']['exact_all_arrays'] is not True):
        raise ValueError('diagnostic completion/invariant gate differs')
    identity=complete['identity']
    if setting is not None and identity!=diagnostic_identity(setting,seed_index,action_mode):
        raise ValueError('diagnostic matrix identity differs')
    for name,expected in complete['evidence_sha256'].items():
        if digest(directory/name)!=expected:
            raise ValueError('diagnostic evidence changed: '+name)
    metrics=json.loads((directory/'diagnostic-metrics.json').read_text())
    if (metrics['identity']!=identity or metrics['attempts']!=32
            or [row['context'] for row in metrics['contexts']]!=list(range(32))):
        raise ValueError('diagnostic contexts/identity differ')
    for row in metrics['contexts']:
        if row['instrument_errors_max_abs']['native_projection_error']!=0:
            raise ValueError('native projection is not exact')
        for phase in row['phases'].values():
            for signal in ('velocity','load'):
                if len(phase[signal]['max_ratio_per_joint'])!=6:
                    raise ValueError('missing joint evidence')
    with np.load(directory/'action-evidence.npz',allow_pickle=False) as actions, np.load(directory/'policy-evidence.npz',allow_pickle=False) as policy:
        if (len(actions['z'])==0 or actions['z'].shape[1:]!=(32,13)
                or not np.array_equal(actions['wrapper_clipped'],policy['actual_manager_action'])):
            raise ValueError('actual clipped actions differ or tape is empty')
        learned=np.clip(np.asarray(complete['learned_std_parameter'],dtype=actions['learned_std'].dtype),*complete['std_range'])
        expected=np.broadcast_to(learned,actions['learned_std'].shape)
        if not np.array_equal(actions['learned_std'],expected):
            raise ValueError('recorded learned std differs from loaded frozen parameter')
        effective=expected.copy()
        if identity['action_mode']=='half_position': effective[:,:,:6]*=.5
        if not np.array_equal(actions['effective_std'],effective):
            raise ValueError('effective std differs from requested mode')
        if identity['action_mode']=='mean' and (np.any(actions['z']) or not np.array_equal(actions['mean'],actions['raw_action'])):
            raise ValueError('mean diagnostic sampled action noise')
    return dict(status='PASS',contexts=32,evidence_sha256=complete['evidence_sha256'],
        outcome_selection='none; completion of requested contact window is an outcome, not an admission gate')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full',type=Path,required=True)
    parser.add_argument('--half',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    from scripts.z1_nail_load_replay import write_json
    write_json(args.output,audit_pair(args.full,args.half))


if __name__ == '__main__': main()
