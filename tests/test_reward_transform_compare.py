"""Fail-closed evidence comparisons, without simulator or checkpoint execution."""
from copy import deepcopy
import hashlib
import importlib
import json
from pathlib import Path

import pytest

MODES = ('preserve_negative', 'reference_clipped')


def module():
    name = 'scripts.z1_reward_transform_compare'
    assert importlib.util.find_spec(name) is not None, 'paired comparison is missing'
    return importlib.import_module(name)


def write(path, value):
    path.write_text(json.dumps(value, allow_nan=False))


def digest(value):
    return hashlib.sha256(value).hexdigest()


def fixture(root):
    (root/'evaluation-bank.npz').write_bytes(b'prospective bank bytes')
    for mode in MODES:
        for seed in range(3):
            run = root / 'runs' / f'{mode}-s{seed}'
            (run / 'train').mkdir(parents=True)
            cell = dict(index=seed, seed=101+seed, reward_transform=mode, updates=500,
                worlds=1024, rollout_steps=24, reference_id='D22', setting='independent', scope='paired_transform_ablation')
            contract = dict(human_reference={'reference_id':'D22'}, speed_bounds_mps=[1.,1.5])
            write(run/'recipe.json', dict(schema='z1_reward_transform_recipe_v1', cell=cell, startup_ramp_s=0.,
                agent=dict(seed=101+seed,max_iterations=500,num_steps_per_env=24,resume=False,
                    algorithm={'cat_reward_transform':mode}), reward_weights={'task':1.}))
            hashes = {key:digest(f'{seed}-{key}'.encode()) for key in ('actor','critic','actor_shared_non_std',
                'shared_critic43','actor_normalizer','critic_normalizer','collection_torch_rng',
                'collection_python_rng','collection_numpy_rng','collection_cuda_rng')}
            observations = dict(actor_shape=[1024,43],critic_shape=[1024,47],
                actor_sha256=digest(b'actor'),critic_sha256=digest(b'critic'),critic_shared43_sha256=digest(b'shared'))
            write(run/'initial-state.json',dict(schema='z1_exploration038_initial_v1',cell=cell,
                phase='BEFORE_UPDATE_0_AND_FIRST_ROLLOUT',actual_counter=0,contract=contract,hashes=hashes,
                initial_observations=observations, initial_trainable_parameter_hashes={'actor':digest(b'a'),'critic':digest(b'c')},
                model_initialization_seed=101+seed,collection_seed=101+seed))
            for ckpt in ('initial',99,199,499):
                (run/'train'/f'model_{ckpt}.pt').write_bytes(f'{mode}-{seed}-{ckpt}'.encode())
            write(run/'training-complete.json',dict(schema='z1_reward_transform_complete_v1',cell=cell,
                completed_updates=500,common_step_counter=12000,transitions=12288000,
                final_checkpoint_sha256=digest((run/'train/model_499.pt').read_bytes()),finite_checkpoint=True,no_resume=True))
            trace = dict(schema='z1_reward_transform_trace_v1',cat_reward_transform=mode,num_envs=1024,
                rollout_steps=24,samples=24576,join_verified=True,raw_net_negative_fraction=.8,
                reference_unclipped_negative_fraction=.75,actually_clipped_fraction=0. if mode==MODES[0] else .75,
                delta={'mean':.2},reward={'raw':{'mean':-.1},'positive':{'mean':.2},
                    'negative_raw_minus_positive':{'mean':-.3},'negative_producer_sum':{'mean':-.3},
                    'selected_before_bootstrap':{'mean':-.14 if mode==MODES[0] else .02}})
            (run/'reward-transform.jsonl').write_text(''.join(json.dumps(dict(trace,update=i))+'\n' for i in range(500)))
            for ckpt in (99,199,499):
                signal = dict(observed_samples=10,exceeded_per_joint=[True]+[False]*5,
                    samples_per_joint=[2]+[0]*5,sample_fraction_per_joint=[.2]+[0.]*5,
                    duration_s_per_joint=[.0005]+[0.]*5,events_per_joint=[1]+[0]*5,
                    peak_per_joint=[2.]+[.5]*5,peak_excess_per_joint=[1.]+[0.]*5,
                    integrated_excess_per_joint=[.001]+[0.]*5,caps=[1.]*6)
                rows = []
                for i in range(32):
                    impulse = 2. if mode==MODES[0] else 1.
                    windows = {f'{ms}ms':dict(complete=i<31 and (ms!=200 or i<30),observed_samples=ms*4 if i<30 else (200 if i==30 else 0),
                        required_samples=ms*4,axial_positive_ns=impulse if i<31 else None,
                        axial_signed_ns=impulse if i<31 else None,transverse_magnitude_ns=.1 if i<31 else None,
                        peak_positive_axial_force_n=10. if i<31 else None) for ms in (10,50,200)}
                    rows.append(dict(context=i,onset_index=0 if i<31 else None,native_terminal=i!=30,censor_reason=None if i!=30 else 'evaluation_budget_5s',
                        productive=i<(16 if mode==MODES[0] else 8),exact_30mm_attained=i<4,accepted_contact=i<31,
                        native_measurements={'native':{'delivered_impulse_ns':impulse if i<31 else 0.,'finalized':i<31}},
                        nearest_path_rms_m=.002 if mode==MODES[0] else .004,
                        contact_safety_status='OBSERVED_200MS' if i<30 else ('UNKNOWN_INCOMPLETE_200MS' if i==30 else 'UNKNOWN_NO_CONTACT'),
                        force_windows=windows,phases={p:dict(observed_samples=10,velocity=deepcopy(signal),load=deepcopy(signal))
                            for p in ('whole','precontact','contact_0_50ms','contact_50_200ms')}))
                evaluation = dict(schema='z1_paired_reward_transform_eval_v1',cat_reward_transform=mode,reference_id='D22',
                    completed_updates=ckpt+1,saved_common_step_counter=(ckpt+1)*24,worlds=32,device='cuda:0',reset_seed=123,
                    checkpoint_sha256=digest((run/'train'/f'model_{ckpt}.pt').read_bytes()),impact_speed_contract=contract,
                    physics_dt_s=.00025,policy_dt_s=.02,maximum_policy_steps=250,contexts=rows,
                    summary={'attempts':32},joint_names=[f'joint{i}' for i in range(1,7)],load_signal_semantics='peak held')
                for key in ('bank_sha256','physical_context_sha256','initial_observation_sha256','noise_schedule_sha256','evaluator_source_sha256'):
                    evaluation[key] = digest(key.encode())
                evaluation['bank_sha256']=digest((root/'evaluation-bank.npz').read_bytes())
                raw=run/f'physics-model_{ckpt}.npz';raw.write_bytes(f'raw-{mode}-{seed}-{ckpt}'.encode())
                evaluation['physics_trace_sha256']=digest(raw.read_bytes())
                write(run/f'evaluation-model_{ckpt}.json',evaluation)
    return root


def test_all_physical_rows_and_paired_seed_statistics_keep_coverage_and_windows_separate(tmp_path):
    root = fixture(tmp_path)
    report = module().compare(root)
    assert len(report['evaluations']) == 18 and len(report['training']) == 6
    row = report['evaluations'][0]
    assert row['productive']['count'] == 16 and row['productive']['attempts'] == 32
    assert row['native_impulse']['mean_all_attempts_ns'] == pytest.approx(31*2/32)
    assert row['force_windows']['50ms']['mean_complete_axial_positive_ns'] == 2.
    assert row['force_windows']['50ms']['complete_attempts'] == 31
    assert row['force_windows']['200ms']['complete_attempts'] == 30
    assert row['unknown_whole_episode_attempts'] == 1 and row['unknown_contact_200ms_attempts'] == 2
    violation = row['violations']['whole']['velocity']
    assert violation['observed_exceedance_per_attempt_fraction'][0] == 1.
    assert violation['sample_fraction_per_joint'][0] == .2
    assert violation['peak_excess_per_joint'][0] == 1.
    assert violation['total_integrated_excess_per_joint'][0] == pytest.approx(.032)
    paired = report['paired']['100']['productive.fraction']
    assert paired['seed_differences'] == [.25,.25,.25]
    assert paired['mean'] == .25 and paired['descriptive_sd'] == 0.
    assert paired['signs'] == ['positive']*3
    assert report['training'][0]['diagnostics']['actually_clipped_fraction']['mean'] == 0.
    rendered = module().markdown(report)
    assert 'UNKNOWN' in rendered and 'preserve_negative' in rendered and 'reference_clipped' in rendered
    assert 'significance' in rendered and 'not ranked' in rendered


@pytest.mark.parametrize('mutation', ['missing_run','missing_eval','initial_hash','observation','trainable',
    'recipe','contract','bank','source','noise','checkpoint','budget','trace','duplicate_context'])
def test_incomplete_or_unpaired_evidence_is_rejected(tmp_path, mutation):
    root = fixture(tmp_path)
    run = root/'runs/reference_clipped-s1'
    if mutation == 'missing_run':
        (run/'recipe.json').unlink()
    elif mutation == 'missing_eval':
        (run/'evaluation-model_199.json').unlink()
    elif mutation == 'checkpoint':
        (run/'train/model_199.pt').write_bytes(b'changed checkpoint')
    elif mutation == 'trace':
        path=run/'reward-transform.jsonl';path.write_text('\n'.join(path.read_text().splitlines()[:-1])+'\n')
    else:
        name = 'initial-state.json' if mutation in ('initial_hash','observation','trainable','contract') else (
            'recipe.json' if mutation=='recipe' else 'training-complete.json' if mutation=='budget' else 'evaluation-model_199.json')
        path=run/name;row=json.loads(path.read_text())
        if mutation=='initial_hash':row['hashes']['actor']=digest(b'changed')
        elif mutation=='observation':row['initial_observations']['critic_sha256']=digest(b'changed')
        elif mutation=='trainable':row['initial_trainable_parameter_hashes']['actor']=digest(b'changed')
        elif mutation=='contract':row['contract']['speed_bounds_mps']=[0.,2.]
        elif mutation=='recipe':row['reward_weights']['task']=2.
        elif mutation=='budget':row['transitions']-=1
        elif mutation=='duplicate_context':row['contexts'][-1]['context']=0
        else:row[{'bank':'bank_sha256','source':'evaluator_source_sha256','noise':'noise_schedule_sha256'}[mutation]]=digest(b'changed')
        write(path,row)
    with pytest.raises((ValueError,FileNotFoundError)):
        module().compare(root)


def test_no_contact_is_unknown_and_excluded_from_contact_exposure_denominator(tmp_path):
    root = fixture(tmp_path)
    for mode in MODES:
        for seed in range(3):
            for checkpoint in (99,199,499):
                path=root/'runs'/f'{mode}-s{seed}'/f'evaluation-model_{checkpoint}.json'
                value=json.loads(path.read_text())
                for signal in ('velocity','load'):
                    item=value['contexts'][-1]['phases']['contact_0_50ms'][signal]
                    item.update(observed_samples=0,exceeded_per_joint=[False]*6,samples_per_joint=[0]*6,
                        duration_s_per_joint=[0.]*6,events_per_joint=[0]*6,peak_excess_per_joint=[None]*6,
                        integrated_excess_per_joint=[0.]*6)
                write(path,value)
    report=module().compare(root)
    row=report['evaluations'][0]
    exposure=row['violations']['contact_0_50ms']['velocity']
    assert exposure['exposed_attempts']==31
    assert exposure['observed_exceedance_per_attempt_fraction'][0]==31/32
    assert exposure['exposed_attempt_fraction_per_joint'][0]==1.
    assert row['force_windows']['50ms']['mean_all_attempts_axial_positive_ns'] is None
    assert row['force_windows']['50ms']['mean_observed_contact_axial_positive_ns']==2.
    assert row['no_contact_attempts']==1 and row['incomplete_contact_200ms_attempts']==1


def test_a_seed_without_complete_force_window_stays_unknown_in_paired_mean(tmp_path):
    root=fixture(tmp_path)
    path=root/'runs/reference_clipped-s0/evaluation-model_499.json'
    row=json.loads(path.read_text())
    for context in row['contexts']:
        if context['accepted_contact']:
            context['force_windows']['200ms'].update(complete=False,observed_samples=200)
            context['contact_safety_status']='UNKNOWN_INCOMPLETE_200MS'
    write(path,row)
    pair=module().compare(root)['common_complete_force']['500']['200ms']['seed_summary']['axial_positive_ns']
    assert pair['seed_differences']==[None,1.,1.]
    assert pair['known_seed_pairs']==2 and pair['mean'] is None and pair['descriptive_sd'] is None


def test_inconsistent_complete_force_coverage_is_rejected(tmp_path):
    root=fixture(tmp_path)
    path=root/'runs/preserve_negative-s0/evaluation-model_99.json'
    row=json.loads(path.read_text())
    row['contexts'][0]['force_windows']['200ms']['observed_samples']=1
    write(path,row)
    with pytest.raises(ValueError,match='coverage'):
        module().compare(root)


def test_zero_contact_observations_do_not_become_zero_force(tmp_path):
    root=fixture(tmp_path)
    row=json.loads((root/'runs/preserve_negative-s0/evaluation-model_99.json').read_text())
    for context in row['contexts']:
        context.update(accepted_contact=False,onset_index=None,contact_safety_status='UNKNOWN_NO_CONTACT')
        for window in ('50ms','200ms'):
            context['force_windows'][window].update(complete=False,observed_samples=0,axial_positive_ns=None,
                axial_signed_ns=None,transverse_magnitude_ns=None,peak_positive_axial_force_n=None)
    force=module().physical(row)['force_windows']['200ms']
    assert force['observed_attempts']==0
    assert force['observed_axial_positive_integral_sum_ns'] is None
    assert force['mean_all_attempts_axial_positive_ns'] is None
    assert force['mean_observed_contact_axial_positive_ns'] is None


def test_cli_writes_both_reports_only_after_complete_validation(tmp_path):
    root=fixture(tmp_path)
    module().main([str(root)])
    report=json.loads((root/'comparison.json').read_text())
    assert len(report['evaluations'])==18
    assert (root/'comparison.md').read_text()==module().markdown(report)
    original=(root/'comparison.json').read_bytes()
    with pytest.raises(FileExistsError):
        module().main([str(root)])
    assert (root/'comparison.json').read_bytes()==original


@pytest.mark.parametrize('artifact', ['bank','physics'])
@pytest.mark.parametrize('damage', ['missing','corrupt'])
def test_actual_local_raw_evidence_must_exist_and_match_digest(tmp_path, artifact, damage):
    root=fixture(tmp_path)
    path=root/'evaluation-bank.npz' if artifact=='bank' else root/'runs/reference_clipped-s1/physics-model_199.npz'
    if damage=='missing':path.unlink()
    else:path.write_bytes(b'corrupted artifact')
    with pytest.raises((ValueError,FileNotFoundError)):
        module().compare(root)


@pytest.mark.parametrize('common', [False,True])
def test_force_contrast_uses_same_complete_context_ids_not_arm_marginals(tmp_path, common):
    root=fixture(tmp_path)
    for mode,cohort in ((MODES[0],{0,1}), (MODES[1],{1,2} if common else {2,3})):
        path=root/'runs'/f'{mode}-s0'/'evaluation-model_99.json'
        row=json.loads(path.read_text())
        for context in row['contexts']:
            i=context['context']; complete=i in cohort
            context.update(accepted_contact=True,onset_index=0,
                contact_safety_status='OBSERVED_200MS' if complete else 'UNKNOWN_INCOMPLETE_200MS')
            for window in ('50ms','200ms'):
                item=context['force_windows'][window]
                item.update(complete=complete,observed_samples=item['required_samples'] if complete else 1,
                    axial_positive_ns=({0:10.,1:2.}.get(i,0.) if mode==MODES[0] else {1:1.,2:100.}.get(i,0.)),
                    axial_signed_ns=1.,transverse_magnitude_ns=.1,peak_positive_axial_force_n=10.)
        write(path,row)
    report=module().compare(root)
    for window in ('50ms','200ms'):
        result=report['common_complete_force']['100'][window]
        assert result['seeds'][0]['common_complete_count']==int(common)
        assert result['seeds'][0]['context_ids']==([1] if common else [])
        assert result['seeds'][0]['mean_context_differences']['axial_positive_ns']==(1. if common else None)
        assert result['seed_summary']['axial_positive_ns']['seed_differences']==([1.,1.,1.] if common else [None,1.,1.])
        assert f'force_windows.{window}.mean_complete_axial_positive_ns' not in report['paired']['100']


@pytest.mark.parametrize('damage',['coverage_label','absent_onset','censor_reason','no_contact_with_force','contact_without_force'])
def test_context_status_cannot_contradict_physical_coverage(tmp_path,damage):
    root=fixture(tmp_path)
    path=root/'runs/preserve_negative-s0/evaluation-model_99.json'
    row=json.loads(path.read_text())
    if damage=='coverage_label':row['contexts'][-1]['contact_safety_status']='OBSERVED_200MS'
    elif damage=='absent_onset':row['contexts'][0]['onset_index']=None
    elif damage=='no_contact_with_force':row['contexts'][0].update(accepted_contact=False,onset_index=None,contact_safety_status='UNKNOWN_NO_CONTACT')
    elif damage=='contact_without_force':
        row['contexts'][0]['force_windows']['200ms'].update(complete=False,observed_samples=0)
        row['contexts'][0]['contact_safety_status']='UNKNOWN_INCOMPLETE_200MS'
    else:row['contexts'][0]['censor_reason']='evaluation_budget_5s'
    write(path,row)
    with pytest.raises(ValueError):module().compare(root)
