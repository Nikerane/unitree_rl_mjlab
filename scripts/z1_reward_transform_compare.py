"""Validate all six paired runs and summarize physical evidence without return ranking."""
import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import fmean, stdev

MODES = ('preserve_negative', 'reference_clipped')
CHECKPOINTS = (99, 199, 499)
FORCE_FIELDS = ('axial_positive_ns', 'axial_signed_ns', 'transverse_magnitude_ns', 'peak_positive_axial_force_n')
PHASES = ('whole', 'precontact', 'contact_0_50ms', 'contact_50_200ms')
BINDINGS = ('bank_sha256', 'physical_context_sha256', 'initial_observation_sha256',
            'noise_schedule_sha256', 'evaluator_source_sha256')
HASHES = ('actor', 'critic', 'actor_shared_non_std', 'shared_critic43', 'actor_normalizer',
          'critic_normalizer', 'collection_torch_rng', 'collection_python_rng', 'collection_numpy_rng', 'collection_cuda_rng')


def need(condition, message):
    if not condition:
        raise ValueError(message)


def flat(value, prefix=''):
    if isinstance(value, dict):
        return {k:v for name, child in value.items() for k,v in flat(child, prefix+name+'.').items()}
    if isinstance(value, list):
        return {k:v for i, child in enumerate(value) for k,v in flat(child, prefix+str(i)+'.').items()}
    return {prefix[:-1]:value} if value is None or type(value) in (int, float) else {}


def load(path):
    value = json.loads(path.read_text())
    need(all(v is None or math.isfinite(v) for v in flat(value).values()), f'nonfinite evidence: {path}')
    return value


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def hashes(value, keys):
    need(all(isinstance(value.get(k), str) and re.fullmatch('[0-9a-f]{64}', value[k]) for k in keys),
         'missing or invalid evidence fingerprint')


def normalized(value, *, recipe=False):
    value = deepcopy(value)
    del value['cell']['reward_transform']
    if recipe:
        del value['agent']['algorithm']['cat_reward_transform']
    return value


def mean(values):
    return fmean(values) if values else None


def physical(evaluation):
    rows = evaluation['contexts']
    need(len(rows) == 32 and sorted(r['context'] for r in rows) == list(range(32)), '32 unique matched contexts required')
    for row in rows:
        status = ('UNKNOWN_NO_CONTACT' if not row['accepted_contact'] else 'OBSERVED_200MS'
                  if row['force_windows']['200ms']['complete'] else 'UNKNOWN_INCOMPLETE_200MS')
        need(row['contact_safety_status'] == status and row['accepted_contact'] == (row['onset_index'] is not None),
             'contact status contradicts onset/coverage')
        need(row['native_terminal'] == (row['censor_reason'] is None), 'terminal/censor status mismatch')
    result = {name:dict(count=sum(r[name] for r in rows), attempts=32, fraction=sum(r[name] for r in rows)/32)
              for name in ('productive', 'exact_30mm_attained', 'accepted_contact')}
    native = [r['native_measurements']['native'] for r in rows]
    result['native_impulse'] = dict(attempts=32, finalized_attempts=sum(r['finalized'] for r in native),
        mean_all_attempts_ns=mean([r['delivered_impulse_ns'] for r in native]),
        mean_finalized_ns=mean([r['delivered_impulse_ns'] for r in native if r['finalized']]))
    result['force_windows'] = {}
    for window in ('50ms', '200ms'):
        items = [r['force_windows'][window] for r in rows]
        need(all(r['required_samples'] == round(int(window[:-2])*.001/evaluation['physics_dt_s'])
                 and 0 <= r['observed_samples'] <= r['required_samples']
                 and r['complete'] == (r['observed_samples'] == r['required_samples']) for r in items), 'inconsistent force coverage')
        need(all((item['observed_samples'] > 0) == row['accepted_contact'] and
                 all((item[key] is not None) == row['accepted_contact'] for key in FORCE_FIELDS)
                 for row,item in zip(rows,items)), 'force coverage contradicts accepted contact')
        complete = [r for r in items if r['complete']]
        observed = [r for r in items if r['axial_positive_ns'] is not None]
        result['force_windows'][window] = dict(attempts=32, complete_attempts=len(complete),
            observed_attempts=len(observed), observed_axial_positive_integral_sum_ns=sum(r['axial_positive_ns'] for r in observed) if observed else None,
            mean_all_attempts_axial_positive_ns=mean([r['axial_positive_ns'] for r in observed]) if len(observed)==32 else None,
            mean_observed_contact_axial_positive_ns=mean([r['axial_positive_ns'] for r in observed]),
            **{'mean_complete_'+key:mean([r[key] for r in complete]) for key in
               FORCE_FIELDS})
    rms = [r['nearest_path_rms_m'] for r in rows if r['nearest_path_rms_m'] is not None]
    result.update(nearest_path_rms_m=mean(rms), path_observed_attempts=len(rms),
        unknown_whole_episode_attempts=sum(not r['native_terminal'] for r in rows),
        unknown_contact_200ms_attempts=sum(r['contact_safety_status'] != 'OBSERVED_200MS' for r in rows),
        no_contact_attempts=sum(r['contact_safety_status'] == 'UNKNOWN_NO_CONTACT' for r in rows),
        incomplete_contact_200ms_attempts=sum(r['contact_safety_status'] == 'UNKNOWN_INCOMPLETE_200MS' for r in rows))
    result['violations'] = {}
    for phase in PHASES:
        result['violations'][phase] = {}
        for signal in ('velocity', 'load'):
            items = [r['phases'][phase][signal] for r in rows]
            n = sum(r['observed_samples'] for r in items)
            exposed = sum(r['observed_samples'] > 0 for r in items)
            need(all(r['caps'] == items[0]['caps'] and len(r['caps']) == 6 for r in items), 'joint caps differ')
            totals = lambda key:[sum(r[key][j] for r in items) for j in range(6)]
            incidence, samples = totals('exceeded_per_joint'), totals('samples_per_joint')
            result['violations'][phase][signal] = dict(attempts=32, observed_samples=n,
                caps=items[0]['caps'], exposed_attempts=exposed, attempts_with_exceedance_per_joint=incidence,
                observed_exceedance_per_attempt_fraction=[v/32 for v in incidence],
                exposed_attempt_fraction_per_joint=[v/exposed if exposed else None for v in incidence],
                total_exceedance_samples_per_joint=samples, sample_fraction_per_joint=[v/n if n else None for v in samples],
                total_duration_s_per_joint=totals('duration_s_per_joint'), total_events_per_joint=totals('events_per_joint'),
                peak_excess_per_joint=[max((r['peak_excess_per_joint'][j] for r in items if r['observed_samples']), default=None) for j in range(6)],
                total_integrated_excess_per_joint=totals('integrated_excess_per_joint'))
    return result


def training(path, mode):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    need(len(rows) == 500, '500 complete telemetry updates required')
    diagnostics = []
    for i, row in enumerate(rows):
        need(row['schema'] == 'z1_reward_transform_trace_v1' and row['update'] == i
             and row['cat_reward_transform'] == mode and row['join_verified'] is True
             and (row['num_envs'], row['rollout_steps'], row['samples']) == (1024,24,24576), 'invalid training telemetry budget/join')
        values = {k:row[k] for k in ('raw_net_negative_fraction','reference_unclipped_negative_fraction','actually_clipped_fraction')}
        values.update({'delta.mean':row['delta']['mean'], **{'reward.'+k+'.mean':v['mean'] for k,v in row['reward'].items()}})
        need(all(math.isfinite(v) for v in values.values()), 'nonfinite training telemetry')
        need(all(0 <= values[k] <= 1 for k in values if k.endswith('fraction')), 'invalid telemetry fraction')
        need(row['actually_clipped_fraction'] == (0. if mode == MODES[0] else row['reference_unclipped_negative_fraction']), 'clipping evidence differs from treatment')
        diagnostics.append(values)
    return dict(updates=500, samples=12288000, diagnostics={k:dict(mean=fmean(r[k] for r in diagnostics),
        min=min(r[k] for r in diagnostics), max=max(r[k] for r in diagnostics), last=diagnostics[-1][k]) for k in diagnostics[0]})


def paired_summary(differences):
    valid = [v for v in differences if v is not None]
    return dict(seed_differences=differences, known_seed_pairs=len(valid),
        signs=['UNKNOWN' if v is None else 'positive' if v>0 else 'negative' if v<0 else 'zero' for v in differences],
        mean=fmean(valid) if len(valid)==3 else None, descriptive_sd=stdev(valid) if len(valid)==3 else None)


def common_force(contexts):
    result = {}
    for checkpoint in CHECKPOINTS:
        result[str(checkpoint+1)] = {}
        for window in ('50ms','200ms'):
            seeds = []
            for seed in range(3):
                left, right = ({r['context']:r['force_windows'][window] for r in contexts[mode,seed,checkpoint]} for mode in MODES)
                ids = sorted(i for i in left if left[i]['complete'] and right[i]['complete'])
                differences = {key:[left[i][key]-right[i][key] for i in ids] for key in FORCE_FIELDS}
                seeds.append(dict(seed_index=seed,context_ids=ids,common_complete_count=len(ids),
                    context_differences=differences,mean_context_differences={k:mean(v) for k,v in differences.items()}))
            result[str(checkpoint+1)][window] = dict(seeds=seeds,seed_summary={key:paired_summary(
                [row['mean_context_differences'][key] for row in seeds]) for key in FORCE_FIELDS})
    return result


def compare(root):
    root = Path(root)
    runs, evaluations, traces, metrics, contexts = {}, [], [], {}, {}
    bank_hash = sha(root/'evaluation-bank.npz')
    bindings = contract = None
    for mode in MODES:
        for seed in range(3):
            run = root/'runs'/f'{mode}-s{seed}'
            recipe, initial, complete = (load(run/name) for name in ('recipe.json','initial-state.json','training-complete.json'))
            cell, agent = recipe['cell'], recipe['agent']
            need(cell['index'] == seed and cell['reward_transform'] == mode and cell['reference_id'] == 'D22'
                 and cell['setting'] == 'independent' and cell['scope'] == 'paired_transform_ablation', 'run identity mismatch')
            need((cell['updates'],cell['rollout_steps'],cell['worlds']) == (500,24,1024)
                 and (agent['max_iterations'],agent['num_steps_per_env']) == (500,24) and agent['resume'] is False
                 and agent['algorithm']['cat_reward_transform'] == mode and agent['seed'] == cell['seed'], 'recipe budget/treatment mismatch')
            need(initial['cell'] == cell and complete['cell'] == cell and initial['actual_counter'] == 0
                 and initial['phase'] == 'BEFORE_UPDATE_0_AND_FIRST_ROLLOUT'
                 and initial['model_initialization_seed'] == initial['collection_seed'] == cell['seed'], 'initial evidence identity mismatch')
            hashes(initial['hashes'], HASHES)
            hashes(initial['initial_trainable_parameter_hashes'], ('actor','critic'))
            hashes(initial['initial_observations'], ('actor_sha256','critic_sha256','critic_shared43_sha256'))
            need(initial['initial_observations']['actor_shape'] == [1024,43]
                 and initial['initial_observations']['critic_shape'] == [1024,47], 'initial observation shapes differ')
            need((complete['completed_updates'],complete['common_step_counter'],complete['transitions']) == (500,12000,12288000)
                 and complete['no_resume'] is True and complete['finite_checkpoint'] is True, 'training budget/completion differs')
            contract = initial['contract'] if contract is None else contract
            need(initial['contract'] == contract, 'physical contracts differ')
            checkpoint_hashes = {str(k):sha(run/'train'/f'model_{k}.pt') for k in ('initial',*CHECKPOINTS)}
            need(complete['final_checkpoint_sha256'] == checkpoint_hashes['499'], 'final checkpoint hash mismatch')
            runs[mode,seed] = (recipe, initial)
            traces.append(dict(transform=mode,seed_index=seed,seed=cell['seed'],**training(run/'reward-transform.jsonl', mode)))
            for checkpoint in CHECKPOINTS:
                evidence = load(run/f'evaluation-model_{checkpoint}.json')
                need(evidence['schema'] == 'z1_paired_reward_transform_eval_v1' and evidence['cat_reward_transform'] == mode
                     and evidence['reference_id'] == 'D22' and evidence['worlds'] == evidence['summary']['attempts'] == 32
                     and evidence['completed_updates'] == checkpoint+1
                     and evidence['saved_common_step_counter'] == (checkpoint+1)*24, 'evaluation identity/budget mismatch')
                need(evidence['checkpoint_sha256'] == checkpoint_hashes[str(checkpoint)]
                     and evidence['impact_speed_contract'] == contract, 'evaluation checkpoint/contract mismatch')
                hashes(evidence, (*BINDINGS,'physics_trace_sha256'))
                need(bank_hash == evidence['bank_sha256'] and sha(run/f'physics-model_{checkpoint}.npz') ==
                     evidence['physics_trace_sha256'], 'local bank/physics artifact digest mismatch')
                binding = {k:evidence[k] for k in (*BINDINGS,'device','reset_seed','physics_dt_s','policy_dt_s',
                                                   'maximum_policy_steps','joint_names','load_signal_semantics')}
                bindings = binding if bindings is None else bindings
                need(binding == bindings, 'matched bank/source/noise/measurement binding mismatch')
                outcomes = physical(evidence)
                contexts[mode,seed,checkpoint] = evidence['contexts']
                metrics[mode,seed,checkpoint] = flat(outcomes)
                evaluations.append(dict(transform=mode,seed_index=seed,seed=cell['seed'],completed_updates=checkpoint+1,
                    checkpoint_sha256=checkpoint_hashes[str(checkpoint)],**outcomes))
    for seed in range(3):
        left, right = (runs[mode,seed] for mode in MODES)
        need(normalized(left[0],recipe=True) == normalized(right[0],recipe=True), 'paired recipes differ beyond reward transform')
        need(normalized(left[1]) == normalized(right[1]), 'paired full initial states differ')
    need(len({runs[MODES[0],i][0]['cell']['seed'] for i in range(3)}) == 3, 'three distinct training seeds required')
    paired = {}
    for checkpoint in CHECKPOINTS:
        paired[str(checkpoint+1)] = {}
        for key in metrics[MODES[0],0,checkpoint]:
            if (key.startswith('force_windows.') and ('.mean_complete_' in key or '.mean_observed_contact_' in key)) or key == 'native_impulse.mean_finalized_ns':
                continue  # Arm-specific conditional means are descriptive marginals, not matched-context contrasts.
            differences = [None if any(metrics[m,i,checkpoint][key] is None for m in MODES) else
                           metrics[MODES[0],i,checkpoint][key]-metrics[MODES[1],i,checkpoint][key] for i in range(3)]
            paired[str(checkpoint+1)][key] = paired_summary(differences)
    return dict(schema='z1_reward_transform_comparison_v1',matched_bindings=bindings,contract=contract,
        initial_pairing_verified=True, raw_artifact_digests_verified=True, common_complete_force=common_force(contexts), training=traces,evaluations=evaluations,paired=paired,
        interpretation='Preserve minus reference differences across three training seeds; fixed bank contexts are not independent replicates. No equivalence or significance claim; transformed returns are not ranked. UNKNOWN denotes missing coverage, never safety. Per-attempt exceedance is observed incidence, not contact safety; exposed-attempt fractions exclude zero-exposure contexts.')


def markdown(report):
    fmt = lambda v:'UNKNOWN' if v is None else f'{v:.4g}'
    lines = [report['interpretation'], '', 'Native impulse averages include all 32 attempts (finalized coverage shown); 30mm is a reference attainment criterion; independent integrals below are arm-specific conditional means over complete windows (coverage shown), not paired-context contrasts. Path RMS is the mean of available attempt RMS values. All per-joint phase-specific incidence, sample fractions, peak and integrated excess, plus paired differences, are in comparison.json.', '',
        '| Transform | Seed | Updates | Productive /32 | 30mm /32 | Contact /32 | Native N s (finalized/32) | 50ms N s (n/32) | 200ms N s (n/32) | Path RMS m | UNKNOWN whole/contact |',
        '|---|---:|---:|---:|---:|---:|---:|---|---|---:|---|']
    for row in report['evaluations']:
        windows = row['force_windows']
        lines.append('| '+ ' | '.join([row['transform'],str(row['seed']),str(row['completed_updates']),
            *(str(row[k]['count']) for k in ('productive','exact_30mm_attained','accepted_contact')),
            f"{fmt(row['native_impulse']['mean_all_attempts_ns'])} ({row['native_impulse']['finalized_attempts']}/32)",
            *(f"{fmt(windows[w]['mean_complete_axial_positive_ns'])} ({windows[w]['complete_attempts']}/32)" for w in ('50ms','200ms')),
            fmt(row['nearest_path_rms_m']),f"{row['unknown_whole_episode_attempts']}/{row['unknown_contact_200ms_attempts']}"])+' |')
    lines += ['', 'Paired differences are preserve_negative minus reference_clipped; SD is descriptive across three seed differences.', '',
        '| Updates | Metric | Seed differences | Mean | SD |', '|---:|---|---|---:|---:|']
    for checkpoint, metrics in report['paired'].items():
        for key in ('productive.fraction','exact_30mm_attained.fraction','accepted_contact.fraction',
                    'native_impulse.mean_all_attempts_ns','nearest_path_rms_m'):
            row = metrics[key]
            lines.append(f"| {checkpoint} | {key} | {', '.join(map(fmt,row['seed_differences']))} | {fmt(row['mean'])} | {fmt(row['descriptive_sd'])} |")
    lines += ['', 'Independent force contrasts use the intersection of the SAME complete context IDs per seed. Each seed contributes one mean; contexts are not statistical replicates.', '',
        '| Updates | Window | Common counts s0,s1,s2 | Axial N s differences s0,s1,s2 | Seed mean | Descriptive SD |', '|---:|---|---|---|---:|---:|']
    for checkpoint, windows in report['common_complete_force'].items():
        for window, result in windows.items():
            row = result['seed_summary']['axial_positive_ns']
            lines.append(f"| {checkpoint} | {window} | {', '.join(str(s['common_complete_count']) for s in result['seeds'])} | {', '.join(map(fmt,row['seed_differences']))} | {fmt(row['mean'])} | {fmt(row['descriptive_sd'])} |")
    lines += ['', 'Training diagnostics (500 updates; 12,288,000 transitions per run; diagnostic only):', '',
        '| Transform | Seed | Raw negative | Reference would clip | Actually clipped | Mean delta |','|---|---:|---:|---:|---:|---:|']
    for row in report['training']:
        lines.append('| '+ ' | '.join([row['transform'],str(row['seed']),*(fmt(row['diagnostics'][k]['mean']) for k in
            ('raw_net_negative_fraction','reference_unclipped_negative_fraction','actually_clipped_fraction','delta.mean'))])+' |')
    return '\n'.join(lines)+'\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study_root', type=Path)
    args = parser.parse_args(argv)
    report = compare(args.study_root)
    for name, body in (('comparison.json',json.dumps(report,indent=2,allow_nan=False)+'\n'),('comparison.md',markdown(report))):
        with (args.study_root/name).open('x') as stream:
            stream.write(body)


if __name__ == '__main__':
    main()
