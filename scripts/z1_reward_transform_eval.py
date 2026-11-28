"""D22 paired reward-transform evaluation with immutable contexts and 4 kHz evidence.

The bank stores naturally realized reset states; replay regenerates and verifies
all bytes before the first action. No state overlay or dynamics change is used.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
import hashlib
import inspect
import json
import os
from pathlib import Path

import numpy as np
import torch

WORLDS, RESET_SEED, MAX_STEPS = 32, 2026110701, 250
TRANSFORMS = ('preserve_negative', 'reference_clipped')
MODEL_FIELDS = ('body_mass', 'body_inertia', 'body_ipos', 'body_iquat', 'body_pos',
    'body_quat', 'body_gravcomp', 'dof_damping', 'dof_frictionloss', 'dof_armature',
    'jnt_stiffness', 'jnt_range', 'jnt_axis', 'jnt_pos', 'jnt_solref', 'jnt_solimp',
    'geom_size', 'geom_pos', 'geom_quat', 'geom_friction', 'geom_solref', 'geom_solimp',
    'geom_margin', 'geom_gap', 'geom_contype', 'geom_conaffinity', 'actuator_gainprm',
    'actuator_biasprm', 'actuator_gear', 'actuator_forcerange', 'actuator_ctrlrange')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def array_digest(arrays):
    digest = hashlib.sha256()
    for key, value in sorted(arrays.items()):
        value = np.ascontiguousarray(value)
        digest.update(canonical([key, str(value.dtype), list(value.shape)]).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def bind_bank(path, arrays, metadata, *, create):
    """Create once, or require exact realized physical/observation/noise agreement."""
    path = Path(path)
    encoded = canonical(metadata)
    for value in arrays.values():
        if not np.isfinite(value).all():
            raise ValueError('bank contains nonfinite state')
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as stream:
            np.savez_compressed(stream, __metadata__=np.array(encoded), **arrays)
    with np.load(path, allow_pickle=False) as saved:
        if str(saved['__metadata__']) != encoded or set(saved.files) != set(arrays) | {'__metadata__'}:
            raise ValueError('bank metadata, backend, noise schedule or fields differ')
        for name, value in arrays.items():
            old = saved[name]
            if old.dtype != value.dtype or old.shape != value.shape or old.tobytes() != value.tobytes():
                raise ValueError('bank realized state differs: ' + name)
    return dict(bank_sha256=sha(path), physical_context_sha256=array_digest(
        {k:v for k,v in arrays.items() if not k.startswith('obs.')}),
        initial_observation_sha256=array_digest({k:v for k,v in arrays.items() if k.startswith('obs.')}))


def verify_archived_bank_equivalence(path, arrays, metadata, *, reward_grid=False, split_impulse=False):
    """Compare natural reset realization and noise; retain honest current source hashes."""
    with np.load(path,allow_pickle=False) as saved:
        old = json.loads(str(saved['__metadata__']))
        compared = json.loads(canonical(metadata))
        reader_change = None
        if reward_grid and split_impulse:raise ValueError('bank cannot mix campaign readers')
        if reward_grid or split_impulse:
            from src.tasks.hammer.mdp.spline_credit_deadline import CREDIT_EVENT_FIELDS
            original_reader = 'src.tasks.hammer.mdp.spline_split_event036.split_event_observation'
            grid_reader = ('src.tasks.hammer.mdp.split_impulse.event_observation' if split_impulse else
                           'src.tasks.hammer.mdp.reward_grid.event_observation')
            for field in CREDIT_EVENT_FIELDS:
                previous = old['observation_config']['critic']['terms'][field]
                current = compared['observation_config']['critic']['terms'][field]
                if previous['func'] != original_reader or current['func'] != grid_reader:
                    raise ValueError('grid bank requires the declared historical-to-grid event reader change')
                current['func'] = original_reader
            reader_change = dict(fields=list(CREDIT_EVENT_FIELDS),
                archived=original_reader,current=grid_reader,
                scope='initial_reset_only_all_raw_observation_arrays_exact')
        descriptive = {'source_sha256','schema','context_semantics','context_reference_ids'}
        # JSON round trips native tuples (notably observation_term_order) as lists.
        # Compare the same canonical serialized contract used by bind_bank.
        if (canonical({k:v for k,v in old.items() if k not in descriptive})
                != canonical({k:v for k,v in compared.items() if k not in descriptive})):
            raise ValueError('archived bank reset, observation or noise contract differs')
        if set(saved.files) != set(arrays) | {'__metadata__'}:
            raise ValueError('archived bank state fields differ')
        for name,value in arrays.items():
            previous = saved[name]
            if previous.dtype != value.dtype or previous.shape != value.shape or previous.tobytes() != value.tobytes():
                raise ValueError('archived bank realized state differs: '+name)
    result = dict(archived_bank_sha256=sha(path),exact_all_arrays=True,
        exact_reset_observation_noise_contract=not (reward_grid or split_impulse),
        archived_source_sha256=old.get('source_sha256'),current_source_sha256=metadata.get('source_sha256'))
    if reader_change is not None:
        result.update(declared_event_reader_change=reader_change,
            exact_reset_noise_and_observation_config_except_declared_reader=True)
    return result


class ScheduledObservations:
    """Isolate existing batched observation noise from native auto-reset RNG use."""
    def __init__(self, env, original, seeds):
        self.env, self.original, self.seeds = env, original, seeds
        self.origin, self.calls = env.common_step_counter, 0
        self.devices = ([torch.device(env.device).index or 0]
                        if torch.device(env.device).type == 'cuda' else [])

    def __call__(self, update_history=False):
        if not update_history:
            # Native cached reads neither consume a seed nor modify history.
            return self.original(update_history=False)
        step = self.env.common_step_counter - self.origin
        if step != self.calls or step >= len(self.seeds):
            raise ValueError('observation compute order differs from one reset plus one per control step')
        with torch.random.fork_rng(devices=self.devices):
            torch.random.default_generator.manual_seed(self.seeds[step])
            for device in self.devices:
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(self.seeds[step])
            result = self.original(update_history=True)
        self.calls += 1
        return result


def violation_summary(values, caps, dt):
    values = np.asarray(values, dtype=float)
    caps = np.broadcast_to(np.asarray(caps, dtype=float), (6,))
    if values.ndim != 2 or values.shape[1] != 6 or not np.isfinite(values).all() or not (caps > 0).all():
        raise ValueError('finite six-joint signal and positive caps required')
    excess = np.maximum(values - caps, 0.)
    bad = values > caps
    starts = bad & ~np.vstack((np.zeros((1,6), dtype=bool), bad[:-1])) if len(values) else bad
    return dict(observed_samples=len(values), caps=caps.tolist(), exceeded_per_joint=bad.any(0).tolist(),
        samples_per_joint=bad.sum(0).tolist(), sample_fraction_per_joint=(bad.mean(0).tolist() if len(values) else [None]*6),
        duration_s_per_joint=(bad.sum(0)*dt).tolist(), events_per_joint=starts.sum(0).tolist(),
        peak_per_joint=(values.max(0).tolist() if len(values) else [None]*6),
        peak_excess_per_joint=(excess.max(0).tolist() if len(values) else [None]*6),
        integrated_excess_per_joint=(excess.sum(0)*dt).tolist())


def summarize_trace(trace, dt, velocity_cap, load_caps):
    n = len(trace['qvel'])
    started = np.flatnonzero(trace['started'])
    onset = int(started[0]) if len(started) else None
    if onset is not None and not np.all(trace['started'][onset:]):
        raise ValueError('first episode onset is not latched')
    relative = np.arange(n) - onset if onset is not None else np.full(n, -1)
    phases = {'whole':np.ones(n, dtype=bool), 'precontact':relative < 0,
        'contact_0_50ms':(relative >= 0) & (relative < round(.05/dt)),
        'contact_50_200ms':(relative >= round(.05/dt)) & (relative < round(.2/dt))}
    result = dict(onset_index=onset, phases={})
    for name, mask in phases.items():
        result['phases'][name] = dict(observed_samples=int(mask.sum()),
            velocity=violation_summary(np.abs(trace['qvel'][mask]), np.repeat(velocity_cap,6), dt),
            load=violation_summary(trace['load'][mask],load_caps,dt))
    force = trace['force_world'].astype(float)
    axis = trace['axis'].astype(float)
    signed = (force*axis).sum(-1)
    transverse = np.linalg.norm(force-signed[:,None]*axis,axis=-1)
    force_values = np.column_stack((np.maximum(signed,0),signed,transverse))
    force_values[~trace['contact'].astype(bool)] = 0
    windows = {}
    for duration in (.01,.05,.2):
        required = round(duration/dt)
        values = force_values[onset:onset+required] if onset is not None else force_values[:0]
        complete = len(values) == required
        impulse = (values.sum(0)*dt).tolist() if onset is not None else [None]*3
        windows[f'{round(duration*1000)}ms'] = dict(complete=complete, observed_samples=len(values),
            required_samples=required, axial_positive_ns=impulse[0], axial_signed_ns=impulse[1],
            transverse_magnitude_ns=impulse[2], peak_positive_axial_force_n=float(values[:,0].max()) if len(values) else None)
    result['force_windows'] = windows
    result['contact_safety_status'] = ('UNKNOWN_NO_CONTACT' if onset is None else
        'UNKNOWN_INCOMPLETE_200MS' if not windows['200ms']['complete'] else 'OBSERVED_200MS')
    return result


def aggregate_violations(rows):
    result = {}
    for phase in rows[0]['phases']:
        result[phase] = {}
        for signal in ('velocity', 'load'):
            items = [row['phases'][phase][signal] for row in rows]
            observed = sum(item['observed_samples'] for item in items)
            incidence = np.array([item['exceeded_per_joint'] for item in items]).sum(0)
            samples = np.array([item['samples_per_joint'] for item in items]).sum(0)
            result[phase][signal] = dict(attempts=len(rows), observed_samples=observed,
                attempts_with_exceedance_per_joint=incidence.tolist(),
                attempt_fraction_per_joint=(incidence/len(rows)).tolist(),
                sample_fraction_per_joint=(samples/observed).tolist() if observed else [None]*6,
                total_exceedance_samples_per_joint=samples.tolist())
            for source, destination in (('duration_s_per_joint','total_duration_s_per_joint'),
                    ('events_per_joint','total_events_per_joint'),
                    ('integrated_excess_per_joint','total_integrated_excess_per_joint')):
                result[phase][signal][destination] = np.array([item[source] for item in items]).sum(0).tolist()
    return result


def _description(value):
    """Stable descriptions of observation/reset config, including function identities."""
    if is_dataclass(value): return _description(asdict(value))
    if isinstance(value, dict): return {str(k):_description(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)): return [_description(v) for v in value]
    if isinstance(value, slice): return {'slice':[value.start,value.stop,value.step]}
    if callable(value): return value.__module__ + '.' + value.__qualname__
    if value is None or isinstance(value,(str,int,float,bool)): return value
    raise TypeError('unrecognized bank configuration value: '+str(type(value)))


def cpu_array(value):
    """Copy a tensor or mjlab TorchArray proxy without retaining shared storage."""
    value = value.detach()
    if not isinstance(value, torch.Tensor): raise TypeError("native tensor state required")
    return value.cpu().contiguous().numpy().copy()


def _bank_state(env, obs):
    arrays = {}
    def put(name,value):
        arrays[name] = cpu_array(value)
    for name in ('qpos','qvel','act','ctrl','qacc_warmstart'):
        value = getattr(env.sim.data,name,None)
        if value is not None: put('data.'+name,value)
    for name in MODEL_FIELDS:
        value = getattr(env.sim.model,name,None)
        if value is not None: put('model.'+name,value)
    for name in ('timestep','gravity'):
        put('opt.'+name,getattr(env.sim.model.opt,name))
    controller = env._sampled_pd500
    for name in ('reset_joint_position','requested_joint_position','applied_joint_position','kp','kd'):
        put('controller.'+name,getattr(controller,name))
    put('robot.encoder_bias',env.scene['robot'].data.encoder_bias)
    for name,value in obs.items(): put('obs.'+name,value)
    return arrays


def _noise_contract(env, seeds, reference_id='D22', *, demo_campaign=False):
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.observation_manager import ObservationManager
    import mujoco, mujoco_warp, warp
    sources = {'environment':sha(inspect.getfile(ManagerBasedRlEnv)),
               'observation_manager':sha(inspect.getfile(ObservationManager)),
               'evaluator':sha(__file__)}
    def capture_sources(value):
        if is_dataclass(value):
            for field in value.__dataclass_fields__: capture_sources(getattr(value,field))
        elif isinstance(value,dict):
            for child in value.values(): capture_sources(child)
        elif isinstance(value,(list,tuple)):
            for child in value: capture_sources(child)
        elif callable(value):
            source = inspect.getsourcefile(value)
            if source: sources[value.__module__+'.'+value.__qualname__] = sha(source)
    capture_sources(env.cfg.observations)
    capture_sources(env.cfg.events)
    # Config includes exact group/term order, native noise distributions and sizes.
    groups = [(name,list(names)) for name,names in env.observation_manager._group_obs_term_names.items()]
    metadata = dict(schema='z1_d22_matched_bank_v1', backend=str(env.device), worlds=WORLDS,
        reset_seed=RESET_SEED, reference_id=reference_id, physics_dt_s=env.physics_dt, policy_dt_s=env.step_dt,
        noise_seeds=seeds, observation_term_order=groups,
        observation_config=_description(env.cfg.observations), events=_description(env.cfg.events),
        source_sha256=sources, torch_version=torch.__version__,
        simulator_versions=dict(mujoco=mujoco.__version__,mujoco_warp=mujoco_warp.__version__,warp=warp.__version__),
        noise_semantics='native batched compute; seed indexed by reset=0 then relative control step; fork restores external RNG',
        context_semantics='32 natural D22 resets; physical poses may repeat; no perturbation or IID-generalization claim')
    if demo_campaign:
        metadata.update(schema='z1_demo_matched_bank_v1',context_reference_ids=context_layout(reference_id),
            context_semantics=('16 natural resets per reference, even U22/odd U20; exploratory mixed'
                if '+' in reference_id else f'32 natural {reference_id} resets; physical poses may repeat; no IID-generalization claim'))
    return metadata


def context_layout(reference_id, worlds=WORLDS):
    from src.tasks.hammer.mdp.human_reference import path_ids
    paths = path_ids(reference_id)
    if worlds != 32:
        raise ValueError('demonstration evaluation requires32 contexts')
    return [paths[i % len(paths)] for i in range(worlds)]


def reference_geometry(ref, head):
    """Read geometry from each world's actual ordered reader, without advancing it."""
    def single(reader):
        count = len(reader._lengths) - (1 if reader.overshoot else 0)
        local = (head - reader._nail)[:,None] - reader._points[:count]
        vector = reader._vectors[:count]
        fraction = ((local*vector).sum(-1)/reader._lengths[:count].square()).clamp(0,1)
        distance = torch.linalg.vector_norm(local-fraction[...,None]*vector,dim=-1).amin(-1)
        coverage = reader._distance / reader._approach_length
        phase = torch.full((len(head),),reader.apex_fraction,device=head.device) * reader._approach_length / reader._total_length
        apex = (head-reader.waypoint(phase)).norm(dim=-1)
        return distance, coverage, apex
    readers = getattr(ref,'readers',(ref,))
    parts = [single(reader) for reader in readers]
    if len(parts) == 1:
        return parts[0]
    return tuple(torch.where(ref.path_id == 0,a,b) for a,b in zip(*parts))


def _recorder_class():
    from mjlab.managers.manager_base import ManagerTermBase
    class PhysicsEvidence(ManagerTermBase):
        def __init__(self,cfg,env):
            super().__init__(env)
            self.samples=[]
            env._paired_physics_evidence=self
        def reset(self,env_ids): pass
        def __call__(self,env):
            tracker=env._hammer_first_strike
            robot_cfg=env.metrics_manager.cfg['cat_soft'].params['robot_cfg']
            robot=env.scene[robot_cfg.name]
            ref=env._strike_reference
            head=tracker._robot.data.site_pos_w[:,tracker._site_ids].squeeze(1)
            distance, coverage, apex = reference_geometry(ref,head)
            values=dict(tick=tracker._substep_count, started=tracker.started,
                onset_s=tracker.first_contact_time_s, force_world=tracker._impulse_sensor.data.force.sum(-2),
                axis=tracker._axis.expand(env.num_envs,3), contact=(tracker._contact_sensor.data.found>0).any(-1),
                raw_depth=tracker._nail.data.joint_pos[:,tracker._joint_ids].squeeze(1),
                nail_velocity=tracker._nail.data.joint_vel[:,tracker._joint_ids].squeeze(1),
                qvel=robot.data.joint_vel[:,robot_cfg.joint_ids], load=env._hammer_substep_impulse.impulse,
                head=head, nearest_path_error=distance, committed_progress=coverage, apex_distance=apex)
            clock = getattr(env, '_u22_reference_clock', None)
            if clock is not None:
                from src.tasks.hammer.mdp.u22_timing import nominal_distance
                seconds = tracker._substep_count * env.physics_dt
                phase = nominal_distance(seconds, ref._approach_length) / ref._total_length
                values['nominal_tracking_error'] = (head - ref.waypoint(phase)).norm(dim=-1)
                values['apex_distance'] = (head - ref.waypoint(
                    torch.full_like(phase, ref.apex_fraction) * ref._approach_length / ref._total_length
                )).norm(dim=-1)
                values['reference_clock_s'] = (clock.time_s if clock.mode == 'adaptive'
                                               else env.episode_length_buf * env.step_dt)
                values['reference_clock_rate'] = clock.last_rate
            self.samples.append({k:v.detach().cpu().numpy().copy() for k,v in values.items()})
            return torch.zeros(env.num_envs,device=env.device)
    return PhysicsEvidence


def evaluate(checkpoint, run_dir, bank, device, *, create_bank=False, u22_timing=None,
             u22_lookahead_mode=None, baseline_evaluator=None, demo_reference=None,
             demo_progress_weight=None, equivalence_bank=None, reward_grid_setting=None, split_impulse_setting=None,
             safety_factorial_cell=None,cat_normalizers='restored'):
    import warp
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.metrics_manager import MetricsTermCfg
    from mjlab.tasks.registry import load_runner_cls
    from scripts.z1_exploration038 import build_train_config
    from src.tasks.hammer.rl import u22_lookahead, demo_progress_campaign as demo, reward_grid_campaign as grid, split_impulse_campaign as split
    from src.tasks.hammer.mdp.strike_evaluation import configure_strike_evaluation, evaluation_snapshot, MeasurementProtocol, LOAD_SIGNAL_SEMANTICS
    from src.tasks.hammer.rl.impact_speed_contract import build_impact_speed_metadata, validate_impact_speed_metadata
    from src.tasks.hammer.rl.impact_speed_wrapper import (configure_impact_speed_experiment,
        configure_impact_speed_controller,install_impact_speed_controller,wrap_impact_speed_env)
    warp.config.use_precompiled_headers=False
    if os.environ.get('Z1_STUDY_CACHE'): warp.config.kernel_cache_dir=os.environ['Z1_STUDY_CACHE']
    checkpoint,run_dir,bank=Path(checkpoint).resolve(),Path(run_dir).resolve(),Path(bank).resolve()
    run_dir.mkdir(parents=True,exist_ok=True)
    destination=run_dir/f'evaluation-{checkpoint.stem}.json'
    raw_path=run_dir/f'physics-{checkpoint.stem}.npz'
    if destination.exists() or raw_path.exists(): raise FileExistsError('evaluation evidence already exists')
    if create_bank and bank.exists(): raise FileExistsError('prospective bank already exists')
    if not create_bank and not bank.is_file(): raise FileNotFoundError(bank)
    checkpoint_sha=sha(checkpoint)
    payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
    infos=payload['infos']
    transform=infos.get('cat_reward_transform','preserve_negative')
    if transform not in TRANSFORMS: raise ValueError('unknown saved CaT reward transform')
    saved_counter=infos['env_state']['common_step_counter']
    if (demo_reference is None) != (demo_progress_weight is None):
        raise ValueError('demo evaluation requires reference and progress weight together')
    if demo_reference and (u22_timing or u22_lookahead_mode or baseline_evaluator or transform != 'preserve_negative'):
        raise ValueError('demo evaluation cannot mix historical timing/lookahead treatments')
    if demo_reference == 'U22' and create_bank and equivalence_bank is None:
        raise ValueError('new U22 demo bank requires explicit archived-bank equivalence')
    if reward_grid_setting and (demo_reference or demo_progress_weight is not None or u22_timing
            or u22_lookahead_mode or baseline_evaluator or transform != 'preserve_negative'):
        raise ValueError('reward grid evaluation cannot mix treatments')
    if reward_grid_setting and create_bank and equivalence_bank is None:
        raise ValueError('reward grid bank requires explicit archived-bank equivalence')
    if split_impulse_setting and (reward_grid_setting or demo_reference or demo_progress_weight is not None
            or u22_timing or u22_lookahead_mode or baseline_evaluator or transform != 'preserve_negative'):
        raise ValueError('split impulse evaluation cannot mix treatments')
    if split_impulse_setting and create_bank and equivalence_bank is None:
        raise ValueError('split impulse bank requires explicit archived-bank equivalence')
    if safety_factorial_cell is not None:
        from src.tasks.hammer.rl import safety_factorial_campaign as factorial
        if (create_bank or u22_timing or u22_lookahead_mode or baseline_evaluator or demo_reference
                or demo_progress_weight is not None or equivalence_bank or reward_grid_setting or split_impulse_setting
                or transform!='preserve_negative' or cat_normalizers not in ('restored','fresh')):
            raise ValueError('factorial evaluation requires its closed profile and original bank')
        marker=factorial.identity(safety_factorial_cell)
        if factorial.validate_metadata(infos['impact_speed_contract'])!=marker:
            raise ValueError('factorial evaluator cell differs from checkpoint')
    elif cat_normalizers!='restored':
        raise ValueError('explicit ordinary normalizers require a factorial profile')
    reference_id = demo_reference or ('U22' if u22_timing or reward_grid_setting or split_impulse_setting or safety_factorial_cell else 'D22')
    if safety_factorial_cell is not None:
        from scripts.z1_safety_factorial import build_config
        task,cfg=build_config(safety_factorial_cell,0)
    elif demo_reference or reward_grid_setting or split_impulse_setting:
        from scripts.z1_reward_transform import build_config
        task,cfg=build_config(0,transform,reference_id=reference_id,demo_progress_weight=demo_progress_weight,reward_grid_setting=reward_grid_setting,split_impulse_setting=split_impulse_setting)
    else:
        task,cfg=build_train_config(0,reference_id=reference_id)
    cfg.env.scene.num_envs=WORLDS
    cfg.env.seed=cfg.agent.seed=RESET_SEED
    configure_impact_speed_experiment(cfg.env,bounds=cfg.speed_bounds,cost=cfg.speed_cost,mode=cfg.speed_mode)
    gain_mode=cfg.sampled_pd500_gain_mode if safety_factorial_cell else 'variable'
    configure_impact_speed_controller(cfg.env,sampled_pd500=True,gain_mode=gain_mode)
    configure_strike_evaluation(cfg.env)
    recorder=_recorder_class()
    if safety_factorial_cell:
        from scripts.z1_safety_factorial_eval import motor_recorder
        recorder=motor_recorder(recorder)
    cfg.env.metrics['paired_physics_evidence']=MetricsTermCfg(func=recorder,per_substep=True,reduce='last')
    env=ManagerBasedRlEnv(cfg.env,device=device)
    original_reset=original_compute=None
    try:
        install_impact_speed_controller(env,sampled_pd500=True,gain_mode=gain_mode,startup_ramp_s=0.)
        if u22_timing:
            from src.tasks.hammer.mdp.u22_timing import install_u22_timing
            install_u22_timing(env, u22_timing)
        wrapped=wrap_impact_speed_env(env,clip_actions=cfg.agent.clip_actions)
        agent_cfg=asdict(cfg.agent)
        agent_cfg['algorithm']['cat_reward_transform']=transform
        runner=load_runner_cls(task)(wrapped,agent_cfg,device=device)
        if u22_timing == 'adaptive':
            runner.alg.actor.use_selector_as_clock = True
        if u22_lookahead_mode is not None:
            if create_bank or baseline_evaluator is None:
                raise ValueError('lookahead ablation requires the archived U22 bank and evaluator source')
            u22_lookahead.install(runner, u22_lookahead_mode)
        if safety_factorial_cell:
            from src.tasks.hammer.rl.safety_factorial_state import checkpoint_state
            with checkpoint_state(runner,safety_factorial_cell,evaluation_mode=cat_normalizers):
                loaded=runner.load(str(checkpoint),load_cfg={'actor':True},strict=True,map_location=device)
        else:
            loaded=runner.load(str(checkpoint),load_cfg={'actor':True},strict=True,map_location=device)
        contract=build_impact_speed_metadata(env,wrapped.clip_actions)
        validate_impact_speed_metadata(loaded['impact_speed_contract'],contract)
        if env._sampled_pd500.startup_ramp_s != 0. or env.common_step_counter != saved_counter:
            raise ValueError('zero-ramp controller or saved transition counter differs')
        if loaded.get('cat_reward_transform','preserve_negative') != transform:
            raise ValueError('loaded reward transform differs')
        policy=runner.get_inference_policy(device=device)
        seeds=[int.from_bytes(hashlib.sha256(f'paired-{reference_id.lower()}-noise:{RESET_SEED}:{i}'.encode()).digest()[:8],'big')%(2**63-1) for i in range(MAX_STEPS+1)]
        original_compute=env.observation_manager.compute
        schedule=ScheduledObservations(env,original_compute,seeds)
        env.observation_manager.compute=schedule
        env.seed(RESET_SEED)
        obs,_=wrapped.reset()
        arrays=_bank_state(env,obs)
        metadata=_noise_contract(env,seeds,reference_id,demo_campaign=bool(demo_reference or reward_grid_setting or split_impulse_setting or safety_factorial_cell))
        equivalence = (verify_archived_bank_equivalence(equivalence_bank,arrays,metadata,
                           reward_grid=reward_grid_setting is not None,split_impulse=split_impulse_setting is not None)
                       if equivalence_bank is not None else None)
        if u22_lookahead_mode is not None:
            # The ablation only changes actor normalization and a reward weight.
            # Validate against the archived producer hash, then require every reset
            # and raw observation array to match the original bank byte for byte.
            metadata['source_sha256']['evaluator'] = sha(baseline_evaluator)
        if safety_factorial_cell:
            from scripts.z1_safety_factorial_eval import bind_original_bank
            binding=bind_original_bank(bank,arrays,metadata,safety_factorial_cell,
                Path(__file__).with_name('z1_reward_transform_eval_frozen_split.py'),
                controller_ids=env._sampled_pd500.ids.cpu().tolist())
            from src.tasks.hammer.rl.safety_factorial_state import _runner_parts,export_state,state_digest
            _,hook,profile,joints=_runner_parts(runner,safety_factorial_cell)
            after=state_digest(export_state(hook,profile,joints,saved_counter if cat_normalizers=='restored' else 0))
            evidence=runner.safety_factorial_state_evidence
            if after!=evidence['before_first_reset_state_sha256']:
                raise ValueError('native physical reset changed ordinary CaT normalizers')
            evidence['after_first_reset_state_sha256']=after
        else:
            binding=bind_bank(bank,arrays,metadata,create=create_bank)
        collector=env._paired_physics_evidence
        collector.samples.clear()
        rows=[None]*WORLDS
        ended=[None]*WORLDS
        velocity_cap=float(env.metrics_manager.cfg['cat_soft'].func._limit)
        load_caps=env.metrics_manager.cfg['cat_soft'].params['imp_limit']
        def capture(i,native,evidence):
            if rows[i] is not None: return
            tracker,owner=env._hammer_first_strike,env._z1_depth_credit031
            if split_impulse_setting or safety_factorial_cell:
                evidence[i]['split_impulse'] = env._split_impulse.records()[i]
            ended[i]=len(collector.samples)
            rows[i]=dict(context=i,native_terminal=native,censor_reason=None if native else 'evaluation_budget_5s',
                accepted_contact=bool(tracker.started[i]),productive=bool(tracker.productive[i]),
                exact_30mm_attained=int(owner.first_attainment_tick[i])>=0,
                impact_speed_mps=float(tracker.v_precontact[i]),native_measurements=evidence[i])
        original_reset=env._reset_idx
        def reset_idx(ids):
            evidence=evaluation_snapshot(env)
            for i in range(WORLDS) if ids is None else ids.cpu().tolist(): capture(i,True,evidence)
            return original_reset(ids)
        env._reset_idx=reset_idx
        with torch.inference_mode(),MeasurementProtocol(env,'native'):
            for step in range(MAX_STEPS):
                if any(not bool(torch.isfinite(value).all()) for value in obs.values()): raise ValueError('nonfinite observations')
                raw=policy(obs)
                if raw.shape != (WORLDS,13) or not bool(torch.isfinite(raw).all()): raise ValueError('invalid deterministic policy action')
                obs,_,_,_=wrapped.step(raw)
                if schedule.calls != step+2: raise ValueError('unexpected observation computation cadence')
                if all(row is not None for row in rows): break
        evidence=evaluation_snapshot(env)
        for i in range(WORLDS): capture(i,False,evidence)
        stacked={k:np.stack([sample[k] for sample in collector.samples]) for k in collector.samples[0]}
        raw_arrays={}
        for i,row in enumerate(rows):
            if demo_reference or reward_grid_setting or split_impulse_setting or safety_factorial_cell:
                row['reference_id'] = context_layout(reference_id)[i]
            trace={k:v[:ended[i],i] for k,v in stacked.items()}
            if not np.array_equal(trace['tick'],np.arange(1,ended[i]+1)):
                raise ValueError('noncontiguous first-episode physics ticks')
            if any(not np.isfinite(v).all() for v in trace.values()): raise ValueError('nonfinite physics evidence')
            row.update(summarize_trace(trace,env.physics_dt,velocity_cap,load_caps))
            if split_impulse_setting or safety_factorial_cell:
                contact = trace['contact'].astype(bool)
                axial = np.maximum((trace['force_world']*trace['axis']).sum(-1),0.)
                observed = float(axial[contact].sum()*env.physics_dt)
                row['observed_episode_axial_impulse_ns'] = observed
                row['full_episode_axial_impulse_ns'] = observed if row['native_terminal'] else None
                row['recontacts'] = max(0,int(np.count_nonzero(contact & ~np.r_[False,contact[:-1]]))-1)

            before=~trace['started']
            row['nearest_path_rms_m']=float(np.sqrt(np.mean(trace['nearest_path_error'][before]**2))) if before.any() else None
            row['nearest_path_max_m']=float(np.max(trace['nearest_path_error'][before])) if before.any() else None
            row['raw_peak_depth_m']=float(trace['raw_depth'].max())
            if demo_reference or reward_grid_setting or split_impulse_setting or safety_factorial_cell:
                contacts = np.flatnonzero(trace['contact'])
                end = int(contacts[0]) if len(contacts) else len(trace['head'])
                apex = trace['apex_distance'][:end]
                row['geometry'] = dict(apex_visited=bool(len(apex) and apex.min() <= .01),
                    closest_apex_m=float(apex.min()) if len(apex) else None,
                    ordered_precontact_coverage=float(trace['committed_progress'][:end].max()) if end else None,
                    geometric_precontact_rms_m=float(np.sqrt(np.mean(trace['nearest_path_error'][:end]**2))) if end else None)
            if u22_timing:
                contacts = np.flatnonzero(trace['contact'])
                end = int(contacts[0]) if len(contacts) else len(trace['head'])
                apex = trace['apex_distance'][:end]
                timed_error = trace['nominal_tracking_error'][:end]
                force = np.maximum((trace['force_world'] * trace['axis']).sum(-1), 0.)
                row['timing'] = dict(
                    physical_first_contact_s=(end + 1) * env.physics_dt if len(contacts) else None,
                    apex_visited=bool(len(apex) and apex.min() <= .01),
                    closest_apex_m=float(apex.min()) if len(apex) else None,
                    geometric_precontact_rms_m=float(np.sqrt(np.mean(trace['nearest_path_error'][:end]**2))) if end else None,
                    ordered_precontact_coverage=float(trace['committed_progress'][:end].max()) if end else None,
                    nominal_tracking_precontact_rms_m=float(np.sqrt(np.mean(timed_error**2))) if end else None,
                    full_episode_axial_impulse_ns=float(force[trace['contact'].astype(bool)].sum() * env.physics_dt))
            for name,value in trace.items(): raw_arrays[f'context_{i:02d}.{name}']=value
        with raw_path.open('xb') as stream: np.savez_compressed(stream,**raw_arrays)
        if sha(checkpoint)!=checkpoint_sha: raise ValueError('checkpoint changed during evaluation')
        result=dict(schema='z1_paired_reward_transform_eval_v1',reference_id=reference_id,cat_reward_transform=transform,
            checkpoint=str(checkpoint),checkpoint_sha256=checkpoint_sha,saved_common_step_counter=saved_counter,
            completed_updates=saved_counter//24,device=str(env.device),worlds=WORLDS,reset_seed=RESET_SEED,
            bank=str(bank),**binding,noise_schedule_sha256=hashlib.sha256(canonical(seeds).encode()).hexdigest(),
            observation_compute_calls=schedule.calls,noise_clock_origin=schedule.origin,
            physics_dt_s=env.physics_dt,policy_dt_s=env.step_dt,maximum_policy_steps=MAX_STEPS,
            impact_speed_contract=contract,physics_trace=str(raw_path),physics_trace_sha256=sha(raw_path),
            evaluator_source_sha256=sha(__file__),load_signal_semantics=LOAD_SIGNAL_SEMANTICS,
            units=dict(force_world='N',raw_depth='m',nail_velocity='m/s',qvel='rad/s',load='N m s',tick='physics sample'),
            measurement='first native episodes; deterministic actor; saved per-step native observation noise; no window extension',
            joint_names=['joint'+str(i) for i in range(1,7)],
            summary=dict(attempts=WORLDS,native_terminals=sum(r['native_terminal'] for r in rows),productive=sum(r['productive'] for r in rows),
                exact_30mm_attained=sum(r['exact_30mm_attained'] for r in rows),
                unknown_contact_safety=sum(r['contact_safety_status']!='OBSERVED_200MS' for r in rows),
                violations=aggregate_violations(rows)),contexts=rows)
        if safety_factorial_cell:
            result[factorial.MARKER]=marker
            result['ordinary_cat_state']=runner.safety_factorial_state_evidence
            result['motor_evidence']=dict(control_ids=env._sampled_pd500.ids.cpu().tolist(),
                joint_names=['joint'+str(i) for i in range(1,7)],
                sample='post-sim substep; controller request/applied held until next500Hz motor update',
                units=dict(requested_torque='N m',torque='N m',saturated='boolean',
                    applied_kp='N m/rad',applied_kd='N m s/rad',
                    requested_joint_position='rad',applied_joint_position='rad'))
            result['context_reference_ids']=context_layout(reference_id)
        if split_impulse_setting:
            result[split.MARKER] = split.identity(split_impulse_setting)
            result['archived_bank_equivalence'] = equivalence
            result['context_reference_ids'] = context_layout(reference_id)
        if reward_grid_setting:
            result[grid.MARKER] = grid.identity(reward_grid_setting)
            result['archived_bank_equivalence'] = equivalence
            result['context_reference_ids'] = context_layout(reference_id)
        if demo_reference:
            result[demo.MARKER] = demo.identity(reference_id,demo_progress_weight)
            result['archived_bank_equivalence'] = equivalence
            result['context_reference_ids'] = context_layout(reference_id)
            result['summary_by_reference'] = {path:dict(
                attempts=sum(r['reference_id']==path for r in rows),
                native_terminals=sum(r['native_terminal'] for r in rows if r['reference_id']==path),
                productive=sum(r['productive'] for r in rows if r['reference_id']==path),
                exact_30mm_attained=sum(r['exact_30mm_attained'] for r in rows if r['reference_id']==path),
                violations=aggregate_violations([r for r in rows if r['reference_id']==path]))
                for path in dict.fromkeys(context_layout(reference_id))}
        with destination.open('x') as stream: json.dump(result,stream,indent=2,allow_nan=False)
        print(canonical(dict(output=str(destination),bank_binding=binding,summary=result['summary'])),flush=True)
        return result
    finally:
        if original_reset is not None: env._reset_idx=original_reset
        if original_compute is not None: env.observation_manager.compute=original_compute
        env.close()


def main():
    from src.tasks.hammer.rl.u22_lookahead import MODES
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',required=True,type=Path)
    parser.add_argument('--run-dir',required=True,type=Path)
    parser.add_argument('--bank',required=True,type=Path)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--create-bank',action='store_true')
    parser.add_argument('--u22-timing',choices=('path','fixed','adaptive'))
    parser.add_argument('--u22-lookahead',choices=MODES)
    parser.add_argument('--baseline-evaluator',type=Path)
    from src.tasks.hammer.rl import demo_progress_campaign as demo
    parser.add_argument('--demo-reference',choices=demo.REFERENCES)
    parser.add_argument('--demo-progress-weight',type=float,choices=demo.PROGRESS_WEIGHTS)
    parser.add_argument('--equivalence-bank',type=Path)
    from src.tasks.hammer.rl import reward_grid_campaign as grid, split_impulse_campaign as split
    parser.add_argument('--reward-grid-setting',choices=grid.SETTINGS)
    parser.add_argument('--split-impulse-setting',choices=split.SETTINGS)
    args=parser.parse_args()
    evaluate(args.checkpoint,args.run_dir,args.bank,args.device,create_bank=args.create_bank,
             u22_timing=args.u22_timing,u22_lookahead_mode=args.u22_lookahead,
             baseline_evaluator=args.baseline_evaluator,demo_reference=args.demo_reference,
             demo_progress_weight=args.demo_progress_weight,equivalence_bank=args.equivalence_bank,
             reward_grid_setting=args.reward_grid_setting,split_impulse_setting=args.split_impulse_setting)


if __name__=='__main__': main()
