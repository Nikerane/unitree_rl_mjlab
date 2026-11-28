"""Explicit frozen-policy recovery and paired-exploration diagnostics; no training."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path

import numpy as np
import torch


def diagnostic_identity(setting, seed_index, action_mode):
    if setting not in ('S04', 'S05') or seed_index not in (0, 1, 2):
        raise ValueError('diagnostic setting/seed index outside approved matrix')
    if action_mode not in ('mean', 'full', 'half_position') or (setting != 'S05' and action_mode != 'mean'):
        raise ValueError('diagnostic action mode outside approved matrix')
    identity = dict(schema='z1_safety_diagnostics_v1', setting=setting, seed_index=seed_index,
        protocol='recovery500_mean_v1' if action_mode == 'mean' else 'exploration200_paired_v1',
        action_mode=action_mode, horizon_s=.5 if action_mode == 'mean' else .2,
        action_noise_seed=2026111701+seed_index, position_std_scale=.5 if action_mode == 'half_position' else 1.,
        action_noise_generator='private CPU torch.Generator;32x13 every global50Hz step',
        trajectory_contract='new_realization; no outcome selection or archived waveform parity claim',
        reward_deadlines_s=[.05, .2], reward_budget='unchanged single productive first-J50 budget',
        original_profile_horizon_s=.2, episode_budget_s=5., worlds=32, updates=200,
        physics_dt_s=.00025, policy_dt_s=.02, pd_dt_s=.002, startup_ramp_s=0.,
        training=False, model_changes=[], cap_changes=[], contact_force_safety_threshold_n=None)
    if action_mode == 'mean':
        identity['zero_weight_depth_observer'] = dict(original_boundary_s=.2, diagnostic_boundary_s=.5,
            scope='031 completion bookkeeping only; both reward weights remain zero; no actor/critic or split-budget input')
    return identity


class PairedGaussianNoise:
    """Private standard-normal tape; full channel draws keep pairing independent of resets."""
    def __init__(self, mode, seed):
        if mode not in ('mean', 'full', 'half_position'):
            raise ValueError('unknown action mode')
        self.mode = mode
        self.generator = torch.Generator(device='cpu').manual_seed(seed)

    def sample(self, mean, learned_std, mask, clip):
        if mean.shape != (32, 13) or learned_std.shape != mean.shape or mask.shape != mean.shape:
            raise ValueError('expected32x13 Gaussian and likelihood mask')
        if not (torch.isfinite(mean).all() and torch.isfinite(learned_std).all() and (learned_std > 0).all()):
            raise ValueError('invalid Gaussian parameters')
        if not torch.all((mask == 0) | (mask == 1)) or clip != 1.:
            raise ValueError('original binary likelihood mask/action clip differs')
        effective = learned_std.clone()
        if self.mode == 'half_position':
            effective[:, :6] *= .5
        z = (torch.zeros_like(mean) if self.mode == 'mean' else
             torch.randn(mean.shape, generator=self.generator, device='cpu', dtype=torch.float32).to(mean))
        noise = effective*z
        raw = mean+noise
        values = dict(mean=mean, learned_std=learned_std, effective_std=effective, activity_mask=mask,
            z=z, additive_noise=noise, raw_action=raw, wrapper_clipped=raw.clamp(-clip, clip),
            original_raw_log_density=(torch.distributions.Normal(mean, learned_std).log_prob(raw)*mask).sum(-1),
            effective_raw_log_density=(torch.distributions.Normal(mean, effective).log_prob(raw)*mask).sum(-1))
        return raw, values


class DiagnosticHorizon:
    """A named evaluation-only override after original contract validation; never relax old API."""
    def __init__(self, env, protocol):
        if protocol not in ('recovery500_mean_v1', 'exploration200_paired_v1'):
            raise ValueError('unknown explicit diagnostic protocol')
        self.env, self.protocol = env, protocol

    def __enter__(self):
        from src.tasks.hammer.mdp.spline_horizon import horizon_window_complete
        manager = self.env.termination_manager
        self.cfg = manager._term_cfgs[manager._term_names.index('nail_driven')]
        if (self.cfg.func is not horizon_window_complete or self.cfg.params != {'window_s': .2}
                or self.cfg.time_out is not False or self.env.physics_dt != .00025
                or self.env.step_dt != .02 or self.env.cfg.episode_length_s != 5.):
            raise ValueError('diagnostic requires exact original200ms termination and clocks')
        self.original = self.cfg.func
        self.depth_ledger = None
        if self.protocol == 'recovery500_mean_v1':
            self._extend_zero_weight_depth_observer()
        def stopping(env, **params):
            native = self.original(env, **params)
            env._strike_evaluation.success_termination(native)
            if self.protocol == 'exploration200_paired_v1':
                return native
            tracker = env._hammer_first_strike
            onset = torch.round(tracker.first_contact_time_s.double()/env.physics_dt).long()
            return tracker.started & ((tracker._substep_count-onset) >= 2000)
        self.cfg.func = stopping
        return self

    def _extend_zero_weight_depth_observer(self):
        from src.tasks.hammer.config.z1.spline_exploration038_cfg import ExplorationDepthObserver038
        from src.tasks.hammer.mdp.depth_credit031 import DepthCreditLedger031
        from src.tasks.hammer.mdp.depth_reward031 import depth_progress_reward031, depth_completion_reward031
        from src.tasks.hammer.mdp.spline_credit_deadline import elapsed_contact_ticks
        env = self.env
        owner = getattr(env, '_z1_depth_credit031', None)
        if (type(owner) is not ExplorationDepthObserver038 or owner._env is not env
                or type(owner.ledger) is not DepthCreditLedger031
                or 'collect' in owner.ledger.__dict__):
            raise ValueError('recovery requires the exact original zero-weight depth observer')
        for name, function in (('native_depth_progress031', depth_progress_reward031),
                               ('native_depth_completion031', depth_completion_reward031)):
            for term in (env.cfg.rewards[name], env.reward_manager.get_term_cfg(name)):
                if term.weight != 0. or term.func is not function:
                    raise ValueError('recovery may extend only exact zero-weight depth readers')
        original_collect = owner.ledger.collect
        def collect(*, horizon_complete, native_reset):
            elapsed = elapsed_contact_ticks(env)
            started = env._hammer_first_strike.started
            if not torch.equal(horizon_complete, started & (elapsed >= 800)):
                raise ValueError('zero-weight observer incoming original200 horizon differs')
            if not torch.equal(native_reset, env.reset_buf):
                raise ValueError('zero-weight observer actual reset mask differs')
            return original_collect(horizon_complete=started & (elapsed >= 2000), native_reset=native_reset)
        # Only this diagnostic instance changes. Native observer sampling/cache,
        # split reward ledger and original module/class methods remain untouched.
        owner.ledger.collect = collect
        self.depth_ledger = owner.ledger

    def __exit__(self, *exc):
        self.cfg.func = self.original
        if self.depth_ledger is not None:
            del self.depth_ledger.collect


def check_tail_ledger(previous_original_terminal, ledger, active):
    tail = previous_original_terminal & active
    for name in ('earned', 'early_paid', 'reserve_paid', 'discarded', 'unpaid', 'raw_impulse_payout'):
        if bool(torch.count_nonzero(ledger[name][tail])):
            raise ValueError('new impulse budget/payment in diagnostic tail: '+name)


def contact_masks(pairs, geom_names, worlds):
    masks = {key: np.zeros(worlds, dtype=bool) for key in
             ('ground_contact', 'any_constraint_contact', 'target_constraint_contact', 'other_constraint_contact')}
    for world, a, b, _ in pairs:
        names = {geom_names[a], geom_names[b]}
        target = any(name and name.split('/')[-1] == 'nail_head' for name in names) and any(
            name and name.split('/')[-1].startswith('hammer_head') for name in names)
        masks['any_constraint_contact'][world] = True
        masks['target_constraint_contact' if target else 'other_constraint_contact'][world] = True
        if 'terrain' in names:
            masks['ground_contact'][world] = True
    return masks


def tensor_state_digest(actor):
    from scripts.z1_reward_transform_eval import array_digest
    return array_digest({k: v.detach().cpu().numpy() for k, v in actor.state_dict().items()})


@contextmanager
def diagnostic_runner(registry, state, identity):
    original = registry.load_runner_cls
    def factory(*args, **kwargs):
        Base = original(*args, **kwargs)
        class Runner(Base):
            def get_inference_policy(self, *a, **kw):
                actor = super().get_inference_policy(*a, **kw)
                from src.tasks.hammer.rl.reward_exploration038 import ExplorationGaussian038
                distribution = actor.distribution
                if (actor.training or type(distribution) is not ExplorationGaussian038
                        or distribution.mode != 'independent' or distribution.fixed_nominal is not False
                        or distribution.std_type != 'scalar' or distribution.std_param.shape != (13,)
                        or not distribution.std_param.requires_grad):
                    raise ValueError('diagnostics require original eval-mode scalar Gaussian actor')
                state['actor'] = actor
                state['actor_before'] = tensor_state_digest(actor)
                state['learned_std_parameter'] = distribution.std_param.detach().cpu().tolist()
                state['std_range'] = list(distribution.std_range)
                sampler = PairedGaussianNoise(identity['action_mode'], identity['action_noise_seed'])
                def policy(obs):
                    if state.get('context') is None:
                        raise RuntimeError('policy called before exact frozen bank binding')
                    mean = actor(obs)
                    distribution.update(mean)
                    raw, evidence = sampler.sample(mean, distribution.std,
                        distribution.activity_mask, state['clip_actions'])
                    evidence.update(active=~state['finished'],
                        global_policy_step=torch.full((32,), len(state['action_samples']), device=mean.device),
                        episode_tick=state['env']._hammer_first_strike._substep_count)
                    from scripts.z1_nail_load_replay import flatten_tensors
                    sample = flatten_tensors(evidence)
                    sample.update(flatten_tensors(dict(obs), 'observation'))
                    state['action_samples'].append(sample)
                    state['expected_action'] = evidence['wrapper_clipped'].detach().clone()
                    return raw
                return policy
        return Runner
    registry.load_runner_cls = factory
    try:
        yield
    finally:
        registry.load_runner_cls = original


def make_recorder(base, state, output):
    from scripts.z1_nail_load_replay import (flatten_tensors, preserve_failure_packet,
        active_contact_pairs, accumulate_contact_pairs)
    class Evidence(base):
        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            state['collector'] = self
        def reset(self, env_ids):
            super().reset(env_ids)
            if state.get('observer') is not None:
                state['observer'].reset(env_ids)
            if state.get('finished') is not None:
                state['finished'][slice(None) if env_ids is None else env_ids] = True
        def __call__(self, env):
            result = super().__call__(env)
            try:
                diagnostic = state['observer'].sample(env)
            except Exception as error:
                preserve_failure_packet(env, output, error)
                raise
            import warp as wp
            data = env.sim.wp_data
            def cpu(value): return wp.to_torch(value).detach().cpu().numpy()
            pairs = active_contact_pairs(nacon=int(cpu(data.nacon)[0]), geom=cpu(data.contact.geom),
                world=cpu(data.contact.worldid), contact_type=cpu(data.contact.type),
                addresses=cpu(data.contact.efc_address), nefc=cpu(data.nefc), row_type=cpu(data.efc.type))
            accumulate_contact_pairs(state['contact_pairs'], pairs,
                self.samples[-1]['tick'], (~state['finished']).cpu().numpy(), state['geom_names'])
            self.samples[-1].update(contact_masks(pairs, state['geom_names'], env.num_envs))
            controller = env._sampled_pd500
            values = {name:getattr(controller, name) for name in
                ('requested_joint_position', 'applied_joint_position', 'applied_kp', 'applied_kd')}
            values.update({name:getattr(controller, name)[:, controller.ids] for name in
                ('requested_torque', 'torque', 'saturated')})
            values['executed_q'] = env.sim.data.qpos[:, controller.qids[controller.ids]]
            self.samples[-1].update(flatten_tensors(values, 'controller'))
            self.samples[-1].update(flatten_tensors(diagnostic, 'diagnostic'))
            if not torch.equal(env.action_manager.action, state['expected_action']):
                raise ValueError('actual action-manager input differs from wrapper clipping')
            return result
    return Evidence


def make_policy_recorder(state):
    from mjlab.managers.manager_base import ManagerTermBase
    from scripts.z1_nail_load_replay import flatten_tensors
    from src.tasks.hammer.mdp.spline_horizon import horizon_window_complete
    class PolicyEvidence(ManagerTermBase):
        def __init__(self, cfg, env): super().__init__(env)
        def reset(self, env_ids): pass
        def __call__(self, env):
            if state['context'] is None:
                return torch.zeros(env.num_envs, device=env.device)
            active = ~state['finished']
            original_horizon = horizon_window_complete(env, .2)
            other = torch.zeros_like(original_horizon)
            for name, value in env.termination_manager._term_dones.items():
                if name != 'nail_driven': other |= value
            original_terminal = original_horizon | other
            check_tail_ledger(state['original_terminal_seen'], env._split_impulse.step, active)
            state['original_terminal_seen'] |= original_terminal & active
            hook = env.metrics_manager.cfg['cat_soft'].func
            telemetry = hook.constraint_telemetry()
            if not torch.equal(telemetry['delta'], env.extras['cat_delta']):
                raise ValueError('CaT recorder does not match current native delta')
            values = dict(tick=env._hammer_first_strike._substep_count, active=active,
                original_horizon_200ms=original_horizon, original_terminal=original_terminal,
                original_other_terminal=other, actual_terminal=env.reset_buf,
                termination_predicates=env.termination_manager._term_dones,
                delta=env.extras['cat_delta'], r_positive=env.extras['cat_r_pos'],
                true_done=env.reset_buf, raw_reward=env.reward_buf, ledger=env._split_impulse.step,
                ledger_cumulative={key:getattr(env._split_impulse,key) for key in
                    ('earned','early_paid','reserve_paid','discarded','unpaid_credit','post_cat_paid')},
                load_cmax=hook._imp_cmax.expand(env.num_envs, -1),
                velocity_cmax=hook._cat.running_maxes['joint_velocity_excess'].expand(env.num_envs,-1),
                load_margin=hook._cat.raw_constraints['joint_impulse_excess'],
                velocity_margin=hook._cat.raw_constraints['joint_velocity_excess'],
                delta_load=telemetry['delta_impulse_per_joint'], delta_velocity=telemetry['delta_velocity_per_joint'],
                actual_manager_action=env.action_manager.action)
            if 'collect' in env._z1_depth_credit031.ledger.__dict__:
                values['depth_observer_diagnostic500'] = env._z1_depth_credit031.last_snapshot
            state['policy_samples'].append(flatten_tensors(values))
            return torch.zeros(env.num_envs, device=env.device)

    return PolicyEvidence


def save_samples(path, samples):
    if samples:
        with path.open('xb') as stream:
            np.savez_compressed(stream, **{k:np.stack([s[k] for s in samples]) for k in samples[0]})


def run(args):
    from mjlab.managers.metrics_manager import MetricsTermCfg
    from mjlab.tasks import registry
    from scripts import z1_reward_transform_eval_frozen_split as evaluator
    from scripts import z1_reward_transform as entry
    from scripts.z1_nail_load_replay import (digest, write_json, compare_bank, payment_exposure)
    from scripts.z1_safety_diagnostics_metrics import summarize_diagnostic, compare_prefix
    from src.tasks.hammer.mdp import strike_evaluation
    from src.tasks.hammer.mdp.constraint_load_diagnostic import ConstraintLoadDiagnostic

    identity = diagnostic_identity(args.setting, args.seed_index, args.action_mode)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    checkpoint, bank, reference_path = (getattr(args, key).resolve() for key in
        ('checkpoint', 'bank', 'reference_evaluation'))
    expected = dict(checkpoint=args.checkpoint_sha256, bank=args.bank_sha256)
    observed = dict(checkpoint=digest(checkpoint), bank=digest(bank))
    reference = json.loads(reference_path.read_text())
    if (observed != expected or reference['checkpoint_sha256'] != expected['checkpoint']
            or reference['bank_sha256'] != expected['bank'] or reference['completed_updates'] != 200
            or reference['split_impulse_campaign']['setting_id'] != args.setting
            or reference['evaluator_source_sha256'] != digest(evaluator.__file__)
            or reference['physics_trace_sha256'] != digest(reference['physics_trace'])):
        write_json(output/'failed.json', dict(reason='frozen input identity differs', observed=observed))
        raise ValueError('frozen input identity differs')
    state = dict(env=None, observer=None, finished=None, contact_pairs={}, action_samples=[],
        policy_samples=[], context=None, original_terminal_seen=None)
    source_files = [Path(__file__), Path(evaluator.__file__), Path(__import__(
        ConstraintLoadDiagnostic.__module__, fromlist=['']).__file__), Path(__import__(
        compare_bank.__module__, fromlist=['']).__file__), Path(__import__(
        summarize_diagnostic.__module__, fromlist=['']).__file__)]
    write_json(output/'started.json', dict(identity=identity, inputs=observed,
        reference_evaluation=str(reference_path), reference_evaluation_sha256=digest(reference_path),
        sources={str(p):digest(p) for p in source_files},
        cat_state='fresh evaluation normalizers, never restored training state'))
    originals = {name:getattr(evaluator, name) for name in ('_recorder_class', '_noise_contract', 'bind_bank')}
    original_build, original_protocol = entry.build_config, strike_evaluation.MeasurementProtocol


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

    def bind(path, arrays, metadata, *, create):
        if create: raise ValueError('diagnostics require original immutable bank')
        state['context'] = compare_bank(path, arrays, metadata)
        write_json(output/'context-binding.json', state['context'])
        return dict(bank_sha256=digest(path), physical_context_sha256=evaluator.array_digest(
            {k:v for k,v in arrays.items() if not k.startswith('obs.')}), initial_observation_sha256=evaluator.array_digest(
            {k:v for k,v in arrays.items() if k.startswith('obs.')}))

    def protocol(env, requested):
        if requested != 'native' or state['context'] is None:
            raise ValueError('explicit diagnostic protocol only at validated frozen evaluation seam')
        return DiagnosticHorizon(env, identity['protocol'])

    try:
        entry.build_config = configure
        evaluator._recorder_class = lambda:make_recorder(originals['_recorder_class'](), state, output)
        evaluator._noise_contract, evaluator.bind_bank = noise_contract, bind
        strike_evaluation.MeasurementProtocol = protocol
        with diagnostic_runner(registry, state, identity):
            result = evaluator.evaluate(checkpoint, output/'evaluation', bank, args.device,
                split_impulse_setting=args.setting)
        if tensor_state_digest(state['actor']) != state['actor_before']:
            raise ValueError('actor or observation normalization state changed during diagnostic')
        if result['completed_updates'] != 200 or result['worlds'] != 32:
            raise ValueError('wrong checkpoint update count/context count')
        for name in ('action', 'policy'):
            save_samples(output/(name+'-evidence.npz'), state[name+'_samples'])
        write_json(output/'payment-exposure.json', payment_exposure(state['policy_samples'], state['gamma']))
        write_json(output/'contact-pairs.json', dict(semantics='active constraint-pair occurrence only, not force attribution',
            pairs=list(state['contact_pairs'].values())))
        analysis = summarize_diagnostic(result, state['policy_samples'], identity,
            state['velocity_cap'], state['load_caps'])
        prefix = compare_prefix(reference, result, state['policy_samples']) if args.action_mode == 'mean' else dict(
            applicable=False, reason='sampled actions intentionally differ; no outcome/category parity gate')
        write_json(output/'diagnostic-metrics.json', analysis)
        write_json(output/'archived-prefix-comparison.json', prefix)
        result.update(measurement=identity['protocol']+'; explicit diagnostic horizon; new realization',
            safety_diagnostic_identity=identity,
            native_profile_semantics=('saved200ms training/checkpoint identity; recovery overrides stopping and zero-weight031 completion bookkeeping to500ms; actual split reward stays50/200ms'
                if args.action_mode == 'mean' else 'original200ms stopping and observer semantics unchanged'))
        result['summary']['diagnostic_terminals'] = result['summary'].pop('native_terminals')
        result['summary']['original_200ms_window_unknown'] = result['summary'].pop('unknown_contact_safety')
        result['summary']['original_evaluator_phase_violations'] = result['summary'].pop('violations')
        result['summary']['requested_window_complete'] = analysis['requested_window_complete']
        result['summary']['requested_safety_unknown'] = 32-analysis['requested_window_complete']
        for row, diagnostic_row in zip(result['contexts'],analysis['contexts']):
            if args.action_mode == 'mean':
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
        evidence_names=('diagnostic-metrics.json','action-evidence.npz','policy-evidence.npz',
            'contact-pairs.json','payment-exposure.json','archived-prefix-comparison.json',
            'evaluation/evaluation-'+checkpoint.stem+'.json','evaluation/physics-'+checkpoint.stem+'.npz')
        receipt['evidence_sha256']={name:digest(output/name) for name in evidence_names}
        from scripts.z1_safety_diagnostics_metrics import validate_result
        validate_result(output,setting=args.setting,seed_index=args.seed_index,action_mode=args.action_mode,receipt=receipt)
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
        for name, value in originals.items(): setattr(evaluator, name, value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint', 'bank', 'reference-evaluation', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    for key in ('checkpoint-sha256', 'bank-sha256'):
        parser.add_argument('--'+key, required=True)
    parser.add_argument('--setting', choices=('S04','S05'), required=True)
    parser.add_argument('--seed-index', type=int, choices=(0,1,2), required=True)
    parser.add_argument('--action-mode', choices=('mean','full','half_position'), required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    print(json.dumps(run(args), indent=2))


if __name__ == '__main__':
    main()
