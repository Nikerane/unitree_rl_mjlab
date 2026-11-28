"""B-only sampled-action500ms recovery diagnostic; no training or physics changes.

Composes the qualified diagnostic recorder/noise/horizon with the factorial
checkpoint loader and original-bank adapter. Historical diagnostic APIs stay closed.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import torch
from scripts.z1_safety_diagnostics import (diagnostic_identity as old_identity,
    DiagnosticHorizon, diagnostic_runner, make_recorder, make_policy_recorder,
    save_samples, tensor_state_digest)


def diagnostic_identity(seed_index, action_mode='full'):
    if type(seed_index) is not int or seed_index not in (0,1,2):
        raise ValueError('B sampled500 requires seed index0..2')
    if action_mode not in ('full','mean'):
        raise ValueError('B500 supports only full sampled or mean actions')
    value=old_identity('S05',seed_index,'mean')
    value.update(schema='z1_b_sampled500_v1',setting='B',
        protocol='B_sampled500_restored_v1',action_mode='full',
        training_seed=2026110201+seed_index,cat_normalizers='restored',
        horizon_implementation='qualified recovery500_mean_v1 stopping/bookkeeping only; sampler independently full')
    if action_mode == 'mean':
        value.update(schema='z1_b_mean500_v1',protocol='B_mean500_restored_v1',
            action_mode='mean',horizon_implementation='qualified recovery500_mean_v1 stopping/bookkeeping; actor mean without action sampling')
    return value


def validate_inputs(args, checkpoint, bank, reference):
    from scripts.z1_nail_load_replay import digest
    from src.tasks.hammer.rl.safety_factorial_campaign import identity
    if (digest(checkpoint)!=args.checkpoint_sha256 or digest(bank)!=args.bank_sha256
            or reference['checkpoint_sha256']!=args.checkpoint_sha256
            or reference['bank_sha256']!=args.bank_sha256
            or reference['completed_updates']!=200
            or reference.get('safety_factorial')!=identity('B')
            or reference['physics_trace_sha256']!=digest(reference['physics_trace'])
            or reference.get('ordinary_cat_state',{}).get('mode')!='restored'
            or reference.get('ordinary_cat_state',{}).get('restored_exact') is not True):
        raise ValueError('frozen B200 reference/checkpoint/bank identity differs')


def geometry_recorder(base, output):
    """Export the actual anchored ordered reader geometry, once, without writes."""
    class GeometryEvidence(base):
        def __call__(self, env):
            result=super().__call__(env)
            if not getattr(self,'geometry_recorded',False):
                from scripts.z1_nail_load_replay import write_json
                reader=env._strike_reference
                write_json(output/'reference-geometry.json',dict(
                    reference_id='U22',coordinate_frame='world; reference_points_relative_m must be added to each nail_anchor_world_m',
                    reference_points_relative_m=reader._points.detach().cpu().tolist(),
                    nail_anchor_world_m=reader._nail.detach().cpu().tolist(),
                    total_length_m=float(reader._total_length),approach_length_m=float(reader._approach_length),
                    cumulative_distance_m=reader._cumulative.detach().cpu().tolist(),
                    axis_tolerance_m=float(reader.axis_tol)))
                self.geometry_recorded=True
            return result
    return GeometryEvidence


def run(args):
    from mjlab.managers.metrics_manager import MetricsTermCfg
    from mjlab.tasks import registry
    from scripts import z1_reward_transform_eval as evaluator
    from scripts import z1_safety_factorial as entry
    from scripts import z1_safety_factorial_eval as binding_entry
    from scripts.z1_nail_load_replay import (digest, write_json, compare_bank, payment_exposure)
    from scripts.z1_safety_diagnostics_metrics import summarize_diagnostic, compare_prefix
    from src.tasks.hammer.mdp import strike_evaluation
    from src.tasks.hammer.mdp.constraint_load_diagnostic import ConstraintLoadDiagnostic

    identity = diagnostic_identity(args.seed_index, getattr(args,'action_mode','full'))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    checkpoint, bank, reference_path = (getattr(args, key).resolve() for key in
        ('checkpoint', 'bank', 'reference_evaluation'))
    expected = dict(checkpoint=args.checkpoint_sha256, bank=args.bank_sha256)
    observed = dict(checkpoint=digest(checkpoint), bank=digest(bank))
    reference = json.loads(reference_path.read_text())
    try:
        validate_inputs(args, checkpoint, bank, reference)
    except Exception as error:
        write_json(output/'failed.json', dict(reason='frozen input identity differs', observed=observed, error=str(error)))
        raise
    state = dict(env=None, observer=None, finished=None, contact_pairs={}, action_samples=[],
        policy_samples=[], context=None, original_terminal_seen=None)
    source_files = [Path(__file__), Path(evaluator.__file__), Path(__import__(
        ConstraintLoadDiagnostic.__module__, fromlist=['']).__file__), Path(__import__(
        compare_bank.__module__, fromlist=['']).__file__), Path(__import__(
        summarize_diagnostic.__module__, fromlist=['']).__file__)]
    write_json(output/'started.json', dict(identity=identity, inputs=observed,
        reference_evaluation=str(reference_path), reference_evaluation_sha256=digest(reference_path),
        sources={str(p):digest(p) for p in source_files},
        cat_state='restored ordinary training CaT normalizers; native adaptation after restoration'))
    originals = {name:getattr(evaluator, name) for name in ('_recorder_class', '_noise_contract', 'bind_bank')}
    original_build, original_protocol = entry.build_config, strike_evaluation.MeasurementProtocol
    original_bind = binding_entry.bind_original_bank


    def configure(*a, **kw):
        task, cfg = original_build(*a, **kw)
        state['gamma'], state['clip_actions'] = cfg.agent.algorithm.gamma, cfg.agent.clip_actions
        cfg.env.metrics['safety_diagnostic_policy'] = MetricsTermCfg(func=make_policy_recorder(state), reduce='last')
        return task, cfg

    def noise_contract(env, *a, **kw):
        metadata = originals['_noise_contract'](env, *a, **kw)
        order = list(env.metrics_manager.cfg)
        if not order.index('cat_soft') < order.index('split_impulse_accounting') < order.index('safety_diagnostic_policy'):
            raise ValueError('policy evidence ordering differs')
        state['env'] = env
        state['observer'] = ConstraintLoadDiagnostic(env)
        state['finished'] = torch.zeros(32, dtype=torch.bool, device=env.device)
        state['original_terminal_seen'] = torch.zeros_like(state['finished'])
        state['geom_names'] = {i:env.sim.mj_model.geom(i).name for i in range(env.sim.mj_model.ngeom)}
        if list(state['geom_names'].values()).count('terrain') != 1:
            raise ValueError('ground-contact inventory requires exactly one verified terrain geom')
        state['velocity_cap'] = float(env.metrics_manager.cfg['cat_soft'].func._limit)
        state['load_caps'] = list(env.metrics_manager.cfg['cat_soft'].params['imp_limit'])
        return metadata

    def bind(path, arrays, metadata, cell, baseline_evaluator, *, controller_ids=None):
        if cell != 'B': raise ValueError('only B is authorized')
        state['context'] = original_bind(path, arrays, metadata, cell, baseline_evaluator,
            controller_ids=controller_ids)
        if state['context']['exact_all_arrays'] is not True:
            raise ValueError('B requires every original bank array byte-identical')
        write_json(output/'context-binding.json', state['context'])
        return state['context']

    def protocol(env, requested):
        if requested != 'native' or state['context'] is None:
            raise ValueError('explicit diagnostic protocol only at validated frozen evaluation seam')
        return DiagnosticHorizon(env, 'recovery500_mean_v1')

    try:
        entry.build_config = configure
        evaluator._recorder_class = lambda: geometry_recorder(
            make_recorder(originals['_recorder_class'](), state, output), output)
        evaluator._noise_contract = noise_contract
        binding_entry.bind_original_bank = bind
        strike_evaluation.MeasurementProtocol = protocol
        with diagnostic_runner(registry, state, identity):
            result = evaluator.evaluate(checkpoint, output/'evaluation', bank, args.device,
                safety_factorial_cell='B', cat_normalizers='restored')
        if tensor_state_digest(state['actor']) != state['actor_before']:
            raise ValueError('actor or observation normalization state changed during diagnostic')
        if result['completed_updates'] != 200 or result['worlds'] != 32:
            raise ValueError('wrong checkpoint update count/context count')
        for name in ('action', 'policy'):
            save_samples(output/(name+'-evidence.npz'), state[name+'_samples'])
        exposure = payment_exposure(state['policy_samples'], state['gamma'])
        exposure['semantics'] = ('restored ordinary training CaT with native adaptation; positive impulse component only, '
            'not full return/GAE/PPO objective')
        write_json(output/'payment-exposure.json', exposure)
        write_json(output/'contact-pairs.json', dict(semantics='active constraint-pair occurrence only, not force attribution',
            pairs=list(state['contact_pairs'].values())))
        analysis = summarize_diagnostic(result, state['policy_samples'], identity,
            state['velocity_cap'], state['load_caps'])
        prefix = compare_prefix(reference,result,state['policy_samples']) if identity['action_mode']=='mean' else dict(
            applicable=False, reason='sampled actions intentionally differ; no outcome/category parity gate')
        write_json(output/'diagnostic-metrics.json', analysis)
        write_json(output/'archived-prefix-comparison.json', prefix)
        result.update(measurement=identity['protocol']+'; explicit diagnostic horizon; new realization',
            safety_diagnostic_identity=identity,
            native_profile_semantics='saved200ms B checkpoint; recovery overrides stopping and zero-weight031 bookkeeping to500ms; split payments stay50/200ms; '+('full saved Gaussian actions' if identity['action_mode']=='full' else 'actor mean actions, no sampled action noise')+'; ordinary CaT restored')
        if result.get('ordinary_cat_state',{}).get('mode') != 'restored':
            raise ValueError('ordinary training CaT state was not restored')
        result['summary']['diagnostic_terminals'] = result['summary'].pop('native_terminals')
        result['summary']['original_200ms_window_unknown'] = result['summary'].pop('unknown_contact_safety')
        result['summary']['original_evaluator_phase_violations'] = result['summary'].pop('violations')
        result['summary']['requested_window_complete'] = analysis['requested_window_complete']
        result['summary']['requested_safety_unknown'] = 32-analysis['requested_window_complete']
        for row, diagnostic_row in zip(result['contexts'],analysis['contexts']):
            row['depth_attainment_observation_horizon_s'] = .5
            row['depth_031_semantics'] = 'diagnostic500ms zero-weight bookkeeping; not original200ms completion credit'
            row['original_200ms_window_status'] = row.pop('contact_safety_status')
            row['requested_safety_status'] = diagnostic_row['requested_safety_status']
            row['requested_window_complete'] = diagnostic_row['requested_window_complete']
            row['original_collector_measurements'] = row.pop('native_measurements')
            row['diagnostic_terminal'] = row.pop('native_terminal')
            row['diagnostic_terminal_episode_axial_impulse_ns'] = row.pop('full_episode_axial_impulse_ns')
        result_path = output/'evaluation'/('evaluation-'+checkpoint.stem+'.json')
        result_path.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
        receipt = dict(status='collected_new_realization', identity=identity, contexts=32,
            context_binding=state['context'], actor_state_sha256=state['actor_before'], actor_state_unchanged=True,
            learned_std_parameter=state['learned_std_parameter'], std_range=state['std_range'],
            observer_metadata=state['observer'].metadata,
            action_log_density_semantics='masked unbounded Gaussian density at RAW sample; never density of clipped action',
            input_sha256=observed, result_sha256=digest(result_path),
            action_evidence_sha256=digest(output/'action-evidence.npz'),
            policy_evidence_sha256=digest(output/'policy-evidence.npz'),
            tail_budget_gate='PASS; no extra earned/payout/unpaid after original terminal boundary',
            outcome_selection='none; misses/early terminations/incomplete windows retained')
        evidence_names=('reference-geometry.json','diagnostic-metrics.json','action-evidence.npz','policy-evidence.npz',
            'contact-pairs.json','payment-exposure.json','archived-prefix-comparison.json',
            'evaluation/evaluation-'+checkpoint.stem+'.json','evaluation/physics-'+checkpoint.stem+'.npz')
        receipt['evidence_sha256']={name:digest(output/name) for name in evidence_names}
        from scripts.z1_safety_diagnostics_metrics import validate_result
        validate_result(output,receipt=receipt)
        if receipt['identity'] != diagnostic_identity(args.seed_index, identity['action_mode']):
            raise ValueError('B sampled500 identity changed')
        write_json(output/'complete.json', receipt)
        return receipt
    except Exception as error:
        for name in ('action', 'policy'):
            if not (output/(name+'-evidence.npz')).exists():
                save_samples(output/('partial-'+name+'-evidence.npz'), state[name+'_samples'])
        if not (output/'failed.json').exists():
            write_json(output/'failed.json', dict(error_type=type(error).__name__, error=str(error), identity=identity))
        raise
    finally:
        entry.build_config, strike_evaluation.MeasurementProtocol = original_build, original_protocol
        binding_entry.bind_original_bank = original_bind
        for name, value in originals.items(): setattr(evaluator, name, value)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','bank','reference-evaluation','output'):
        parser.add_argument('--'+key,type=Path,required=True)
    for key in ('checkpoint-sha256','bank-sha256'):
        parser.add_argument('--'+key,required=True)
    parser.add_argument('--seed-index',type=int,choices=(0,1,2),required=True)
    parser.add_argument('--action-mode',choices=('full','mean'),default='full')
    parser.add_argument('--device',default='cuda:0')
    print(json.dumps(run(parser.parse_args()),indent=2))


if __name__=='__main__': main()
