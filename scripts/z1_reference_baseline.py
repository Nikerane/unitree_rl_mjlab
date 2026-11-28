"""Execute a declared U22 joint reference through the unchanged frozen evaluator.

This is a scripted comparator, not original human timing, training, or a new plant.
The companion design fixes the endpoint hold and exact twofold time scaling.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import traceback

import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


class ReferenceTape:
    """Pure geometric/joint interpolation with a prescribed, held-endpoint clock."""

    def __init__(self, points, joints, *, time_scale=1.):
        self.points, self.joints = np.array(points, dtype=float), np.array(joints, dtype=float)
        if (self.points.ndim != 2 or self.points.shape[1] != 3 or len(self.points) < 2
                or self.joints.shape != (len(self.points), 6)
                or not np.isfinite(self.points).all() or not np.isfinite(self.joints).all()):
            raise ValueError('finite matching Cartesian (N,3) and joint (N,6) tape required')
        if isinstance(time_scale, bool) or time_scale not in (1., 2.):
            raise ValueError('time_scale must be the declared nominal1 or slower2')
        self.time_scale = float(time_scale)
        self.duration_s, self.terminal_arc_speed_m_s = .54 * time_scale, 1.1 / time_scale
        self.lengths = np.linalg.norm(np.diff(self.points, axis=0), axis=1)
        if not (self.lengths > 0).all():
            raise ValueError('consecutive path points must be distinct')
        self.arc = np.r_[0., self.lengths.cumsum()]
        if 3 * self.arc[-1] < 1.1 * .54:
            raise ValueError('declared nominal cubic would not be monotone for this path')

    def at_distance(self, distance):
        distance = np.clip(np.asarray(distance, dtype=float), 0., self.arc[-1])
        segment = np.searchsorted(self.arc[1:], distance, side='right').clip(0, len(self.lengths)-1)
        fraction = (distance - self.arc[segment]) / self.lengths[segment]
        q = self.joints[segment] + fraction[..., None] * np.diff(self.joints, axis=0)[segment]
        head = self.points[segment] + fraction[..., None] * np.diff(self.points, axis=0)[segment]
        # Preserve endpoint bytes rather than depending on cancellation arithmetic.
        q = np.where((distance >= self.arc[-1])[..., None], self.joints[-1], q)
        head = np.where((distance >= self.arc[-1])[..., None], self.points[-1], head)
        return head, q, segment

    def sample(self, times):
        times = np.asarray(times, dtype=float)
        if not np.isfinite(times).all() or (times < 0).any():
            raise ValueError('reference times must be finite and nonnegative')
        # Calculate in nominal time so the slower condition is exactly s(t/2).
        u = np.clip((times / self.time_scale) / .54, 0., 1.)
        a, b = 3 * self.arc[-1] - 1.1 * .54, 1.1 * .54 - 2 * self.arc[-1]
        distance = np.clip((a + b * u) * u**2, 0., self.arc[-1])
        holding = times >= self.duration_s
        distance = np.where(holding, self.arc[-1], distance)
        speed = np.where(holding, 0., (2 * a * u + 3 * b * u**2) / .54 / self.time_scale)
        head, q, segment = self.at_distance(distance)
        qdot = np.diff(self.joints, axis=0)[segment] / self.lengths[segment, None] * speed[..., None]
        return dict(distance_m=distance, head_m=head, q_rad=q, qdot_rad_s=qdot,
                    arc_speed_m_s=speed, endpoint_hold=holding)


def inverse_position_action(q, offset, scale, physical_clip):
    """Invert the existing absolute-position action; never silently clip a target."""
    q, offset, scale, clip = map(np.asarray, (q, offset, scale, physical_clip))
    if (q.ndim != 2 or q.shape[1] != 6 or clip.shape != (6, 2)
            or not all(np.isfinite(x).all() for x in (q, offset, scale, clip))
            or not (scale > 0).all() or not (clip[:, 1] > clip[:, 0]).all()):
        raise ValueError('finite six-joint action mapping and positive scale required')
    raw = (q - offset) / scale
    if (np.abs(raw) > 1).any() or (q < clip[:, 0]).any() or (q > clip[:, 1]).any():
        raise ValueError('reference target requires raw-action or physical command clipping')
    return np.column_stack((raw, np.zeros((len(q), 7))))


def load_witness(path, expected_sha256, spec, *, time_scale=1.):
    digest = sha(path)
    if digest != expected_sha256:
        raise ValueError('witness SHA-256 differs')
    with np.load(path, allow_pickle=False) as saved:
        points, joints = saved['demo22_points'], saved['demo22_current_commands_q']
        if (not np.array_equal(points, np.asarray(spec['points_m']))
                or not np.array_equal(joints[0], np.asarray(spec['start_q_rad']))
                or not np.array_equal(saved['demo22_source_frames'], spec['source_frames'])):
            raise ValueError('witness geometry, reset or source-frame identity differs')
        identity = dict(witness_sha256=digest, source_frames=spec['source_frames'],
            archived_max_knot_error_m=float(saved['demo22_current_commands_error_m'].max()),
            archived_max_segment_error_m=float(saved['demo22_current_commands_dense_segment_error_m'].max()),
            joint_realization='archived backward position-only IK; tiny neighboring-q regularization; no orientation constraint')
        return ReferenceTape(points, joints, time_scale=time_scale), identity


def hold_summary(trace, dt, duration, velocity_cap, load_caps):
    from scripts.z1_reward_transform_eval import violation_summary
    hold = trace['reference_endpoint_hold'].astype(bool)
    force = np.maximum((trace['force_world'] * trace['axis']).sum(-1), 0.)
    contact = trace['contact'].astype(bool)
    return dict(commanded_endpoint_applied=bool(hold.any()),
        continuous_schedule_endpoint_observed=len(hold) * dt >= duration,
        endpoint_hold_samples=int(hold.sum()), endpoint_hold_duration_s=float(hold.sum() * dt),
        endpoint_hold_contact_samples=int((hold & contact).sum()),
        endpoint_hold_axial_impulse_ns=float(force[hold & contact].sum() * dt),
        endpoint_hold_peak_axial_force_n=float(force[hold & contact].max(initial=0)),
        endpoint_hold_velocity=violation_summary(np.abs(trace['qvel'][hold]), velocity_cap, dt),
        endpoint_hold_load=violation_summary(trace['load'][hold], load_caps, dt),
        contact_force_safety_status='UNSPECIFIED_THRESHOLD')


@contextmanager
def scripted_runner(registry, policy):
    """Replace only inference; keep original loading/eval setup and restore always."""
    original = registry.load_runner_cls

    def load(task):
        base = original(task)

        class ReferenceRunner(base):
            def get_inference_policy(self, *args, **kwargs):
                super().get_inference_policy(*args, **kwargs)  # preserve original eval-mode setup
                return policy

            def learn(self, *args, **kwargs):
                raise RuntimeError('reference baseline forbids training')

        return ReferenceRunner

    registry.load_runner_cls = load
    try:
        yield
    finally:
        registry.load_runner_cls = original


def scratch_fk(model, initial_qpos, qids, site_id, joints):
    """Kinematics in private MjData only; never integrate or write live state."""
    import mujoco
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = np.array(initial_qpos, copy=True)
    output = []
    for q in joints:
        scratch.qpos[qids] = q
        mujoco.mj_kinematics(model, scratch)
        output.append(scratch.site_xpos[site_id].copy())
    return np.asarray(output)


def check_realization(actual, ideal, *, tolerance_m=.001):
    errors = np.linalg.norm(np.asarray(actual) - np.asarray(ideal), axis=-1)
    if not np.isfinite(errors).all() or errors.max() > tolerance_m:
        raise ValueError('joint interpolation geometric realization exceeds declared tolerance')
    return dict(samples=len(errors), maximum_m=float(errors.max()),
                rms_m=float(np.sqrt(np.mean(errors**2))), tolerance_m=tolerance_m,
                meaning='sampled kinematic realization gate, not physical safety or dynamic tracking')


def prepare_runtime(env, tape, output):
    """Fail-closed live mapping and private FK preflight, before any action."""
    import torch
    import mujoco
    from scripts.z1_reward_transform_eval import cpu_array, MAX_STEPS, array_digest
    from src.tasks.hammer.config.z1.joint_position_contract import PHYSICAL_CLIP_RAD
    from src.tasks.hammer.mdp.sampled_pd500 import ARM_KP, ARM_KD
    from src.tasks.hammer.mdp.u22_timing import nominal_distance

    controller, model = env._sampled_pd500, env.sim.mj_model
    controller.validate_physics()
    if (env.num_envs != 32 or env.physics_dt != .00025 or env.step_dt != .02
            or controller.gain_mode != 'variable' or controller.startup_ramp_s != 0.):
        raise ValueError('frozen worlds/controller/clocks/ramp differ')
    qids = cpu_array(controller.qids[controller.ids]).tolist()
    sites = [i for i in range(model.nsite)
             if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, i) or '').split('/')[-1] == 'hammer_head_site']
    if len(sites) != 1:
        raise ValueError('unique compiled hammer-head site required')
    qpos = cpu_array(env.sim.data.qpos)
    reset = cpu_array(controller.reset_joint_position)
    if not np.array_equal(reset, np.broadcast_to(tape.joints[0].astype(reset.dtype), reset.shape)):
        raise ValueError('live reset differs from archived witness start')
    if not np.array_equal(qpos[:, qids], reset):
        raise ValueError('live integrated q differs from original reset before first action')
    anchors = cpu_array(env._strike_reference._nail)
    if not np.allclose(anchors, tape.points[-1], rtol=0, atol=1e-7):
        raise ValueError('live per-context reference anchor differs from witness registration')
    kinematic_arrays = {}
    for name in ('body_pos', 'body_quat', 'jnt_pos', 'jnt_axis', 'site_pos', 'site_quat'):
        actual = cpu_array(getattr(env.sim.model, name))
        expected = np.asarray(getattr(model, name), dtype=actual.dtype)
        if actual.shape == expected.shape:
            same = np.array_equal(actual, expected)
        else:
            same = (actual.shape[0] in (1, env.num_envs)
                    and actual.shape[1:] == expected.shape
                    and np.array_equal(actual, np.broadcast_to(expected, actual.shape)))
        if not same:
            raise ValueError('live per-context kinematics differ from scratch template: ' + name)
        kinematic_arrays[name] = actual
    position = env.action_manager.get_term('joint_position')
    encoder_bias = cpu_array(env.scene['robot'].data.encoder_bias[:, position.target_ids])
    if np.any(encoder_bias != 0):
        raise ValueError('archived reference inverse mapping requires the frozen zero encoder bias')
    offset, scale = cpu_array(position._offset), cpu_array(position._scale)
    if offset.ndim == 2:
        if not np.array_equal(offset, np.broadcast_to(offset[:1], offset.shape)):
            raise ValueError('per-world action offset differs')
        offset = offset[0]
    if scale.ndim == 2:
        if not np.array_equal(scale, np.broadcast_to(scale[:1], scale.shape)):
            raise ValueError('per-world action scale differs')
        scale = scale[0]
    # Every target, plus dense segment subdivisions, is checked before dynamics.
    command_times = np.arange(MAX_STEPS + 1) * env.step_dt
    commands = tape.sample(command_times)
    action = inverse_position_action(commands['q_rad'], offset, scale, np.array(PHYSICAL_CLIP_RAD))
    commanded_q = action[:, :6].astype(np.float32) * scale + offset
    if not np.allclose(commanded_q, commands['q_rad'], rtol=0, atol=2e-7):
        raise ValueError('float32 inverse action mapping changes target')
    # Validate the actual processed-action clipping tensor as well as the frozen contract.
    clipping = cpu_array(position._clip)
    if not np.array_equal(clipping, np.broadcast_to(np.array(PHYSICAL_CLIP_RAD, dtype=clipping.dtype), clipping.shape)):
        raise ValueError('live physical command clip differs')
    distance = np.unique(np.concatenate([np.linspace(a, b, 33) for a, b in zip(tape.arc[:-1], tape.arc[1:])]))
    ideal_dense, q_dense, _ = tape.at_distance(distance)
    fk_dense = scratch_fk(model, qpos[0], qids, sites[0], q_dense)
    fk_commands = scratch_fk(model, qpos[0], qids, sites[0], commanded_q)
    realization = dict(dense=check_realization(fk_dense, ideal_dense),
                       commands=check_realization(fk_commands, commands['head_m']))
    seconds = np.arange(MAX_STEPS * 80 + 1) * env.physics_dt
    continuous = tape.sample(seconds)
    torch_time = torch.tensor(seconds / tape.time_scale, dtype=torch.float64)
    expected_distance = nominal_distance(torch_time, torch.tensor(tape.arc[-1], dtype=torch.float64)).numpy()
    if not np.allclose(expected_distance, continuous['distance_m'], rtol=0, atol=2e-15):
        raise ValueError('chosen schedule differs from existing U22 nominal clock')
    qdot_command = np.vstack((np.zeros((1, 6)), np.diff(commands['q_rad'], axis=0) / env.step_dt))
    arrays = dict(command_times_s=command_times, raw_action=action.astype(np.float32),
        command_q_rad=commands['q_rad'], command_ideal_head_m=commands['head_m'],
        command_fk_head_m=fk_commands, command_difference_velocity_rad_s=qdot_command,
        command_endpoint_hold=commands['endpoint_hold'], physics_times_s=seconds,
        **{'planned_' + key: value for key, value in continuous.items()})
    with (output / 'planned-reference.npz').open('xb') as stream:
        np.savez_compressed(stream, **arrays)
    metadata = dict(realization=realization, kinematic_model_sha256=array_digest(kinematic_arrays),
        maximum_absolute_raw_action=float(np.abs(action).max()),
        maximum_command_difference_velocity_rad_s=np.abs(qdot_command).max(0).tolist(),
        maximum_sampled_planned_qdot_rad_s=np.abs(continuous['qdot_rad_s']).max(0).tolist(),
        planned_derivative_maximum_sampling_hz=4000,
        action_offset_rad=offset.tolist(), action_scale_rad=scale.tolist(),
        physical_clip_rad=clipping[0].tolist() if clipping.ndim == 3 else clipping.tolist(),
        velocity_constraint_cap_rad_s=float(env.metrics_manager.cfg['cat_soft'].func._limit),
        native_joint_load_caps_nms=list(env.metrics_manager.cfg['cat_soft'].params['imp_limit']),
        contact_force_safety_threshold_n=None,
        kp=list(ARM_KP), kd=list(ARM_KD), startup_ramp_s=0.,
        physics_dt_s=env.physics_dt, policy_dt_s=env.step_dt, pd_dt_s=.002,
        effort_limits_nm=cpu_array(controller.limits[controller.ids]).tolist(),
        qpos_ids=qids, compiled_site_id=sites[0], original_timing=False,
        original_reset_and_anchors_verified=True, zero_encoder_bias_verified=True, no_live_state_writes=True,
        commanded_reader_followthrough_m=0., endpoint_rule='hold final q until native terminal',
        schedule_duration_s=tape.duration_s, terminal_left_arc_speed_m_s=tape.terminal_arc_speed_m_s,
        command_time_convention='current time at start of20ms interval; initial q held for first20ms',
        derivative_convention='right segment at interior knots; zero on endpoint hold; left endpoint speed separately declared',
        kinematics_convention='native recorder site sample corresponds to preceding integration boundary; qpos/qvel are integrated end-boundary values')
    write_json(output / 'preflight.json', metadata)
    return {key: torch.as_tensor(value, device=env.device) for key, value in arrays.items()}, metadata


def reference_metrics(trace, result, tape):
    dt, caps = result['physics_dt_s'], result['contexts'][0]['phases']['whole']['load']['caps']
    velocity_cap = result['contexts'][0]['phases']['whole']['velocity']['caps'][0]
    physical = np.flatnonzero(trace['contact'])
    prephysical = np.arange(len(trace['contact'])) < (physical[0] if len(physical) else len(trace['contact']))

    def error(actual, planned, mask):
        values = np.linalg.norm(actual[mask] - planned[mask], axis=-1)
        return dict(samples=len(values), rms=float(np.sqrt(np.mean(values**2))) if len(values) else None,
                    maximum=float(values.max()) if len(values) else None)

    return dict(**hold_summary(trace, dt, tape.duration_s, velocity_cap, caps),
        timed_head_precontact_m=error(trace['head'], trace['reference_planned_head_m'], prephysical),
        held_fk_head_precontact_m=error(trace['head'], trace['reference_held_fk_head_m'], prephysical),
        timed_q_precontact_rad=error(trace['executed_qpos'], trace['reference_planned_q_rad'], prephysical),
        held_q_precontact_rad=error(trace['executed_qpos'], trace['reference_held_q_rad'], prephysical),
        executed_prephysical_windup_m=(float(trace['head'][prephysical, 2].max() - tape.points[0, 2])
                                       if prephysical.any() else None),
        planned_windup_m=float(tape.points[:, 2].max() - tape.points[0, 2]),
        maximum_executed_qvel_rad_s=np.abs(trace['qvel']).max(0).tolist(),
        maximum_observed_sampled_planned_qdot_rad_s=np.abs(trace['reference_planned_qdot_rad_s']).max(0).tolist(),
        maximum_observed_command_difference_velocity_rad_s=np.abs(trace['reference_command_difference_velocity_rad_s']).max(0).tolist(),
        precontact_boundary='first physical sensor found flag, not accepted-event latch',
        planned_derivative_maximum_sampling_hz=round(1 / dt),
        semantics='native horizon; timing errors use declared native site/q sample clocks; no original-human-timing claim')


def reference_values(table, command, tick, executed_q):
    """Align held inputs, native stale sites, and integrated q at the sample seam."""
    site_tick = tick - 1
    return dict(executed_qpos=executed_q,
        reference_planned_head_m=table['planned_head_m'][site_tick],
        reference_planned_time_s=table['physics_times_s'][tick],
        reference_site_time_s=table['physics_times_s'][site_tick],
        reference_planned_q_rad=table['planned_q_rad'][tick],
        reference_planned_qdot_rad_s=table['planned_qdot_rad_s'][tick],
        reference_planned_arc_distance_m=table['planned_distance_m'][tick],
        reference_held_q_rad=table['command_q_rad'][command],
        reference_held_ideal_head_m=table['command_ideal_head_m'][command],
        reference_held_fk_head_m=table['command_fk_head_m'][command],
        reference_raw_action=table['raw_action'][command],
        reference_command_difference_velocity_rad_s=table['command_difference_velocity_rad_s'][command],
        reference_endpoint_hold=table['command_endpoint_hold'][command])


def make_reference_recorder(base, state, output):
    """Build the original recorder extension with the native manager reset API."""
    import torch
    from scripts.z1_nail_load_replay import flatten_tensors, preserve_failure_packet, observe_contact_pairs

    class ReferenceEvidence(base):
        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            state['collector'] = self

        def reset(self, env_ids):
            super().reset(env_ids)
            if state['observer'] is not None:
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
            if state.get('finished') is not None:
                observe_contact_pairs(env, state['contact_pairs'], ~state['finished'], state['geom_names'])
            table, command = state['table'], state['command_step']
            tick = env._hammer_first_strike._substep_count.long()
            controller = env._sampled_pd500
            values = reference_values(table, command, tick,
                env.sim.data.qpos[:, controller.qids[controller.ids]])
            for name in ('requested_joint_position', 'applied_joint_position', 'applied_kp', 'applied_kd'):
                values['controller_' + name] = getattr(controller, name)
            for name in ('requested_torque', 'torque', 'saturated'):
                values['controller_' + name] = getattr(controller, name)[:, controller.ids]
            self.samples[-1].update(flatten_tensors(values))
            self.samples[-1].update(flatten_tensors(diagnostic, 'diagnostic'))
            if int(tick.max()) % 80 == 1:
                intended = values['reference_held_q_rad'].to(controller.requested_joint_position.dtype)
                if not torch.allclose(controller.requested_joint_position, intended, rtol=0, atol=2e-7):
                    raise ValueError('executed requested position differs from declared reference command')
                for name, expected_gains in (('applied_kp', state['preflight']['kp']), ('applied_kd', state['preflight']['kd'])):
                    actual = getattr(controller, name)
                    if not torch.equal(actual, actual.new_tensor(expected_gains).expand_as(actual)):
                        raise ValueError('nominal fixed reference gains changed')
            return result
    return ReferenceEvidence


def run(args):
    import torch
    from mjlab.tasks import registry
    from scripts import z1_reward_transform_eval as evaluator
    from scripts.z1_nail_load_replay import compare_bank, depth_budget
    from src.tasks.hammer.mdp.constraint_load_diagnostic import ConstraintLoadDiagnostic
    from src.tasks.hammer.mdp.human_reference import reference_spec, DATA_PATH

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    paths = dict(checkpoint=args.checkpoint.resolve(), bank=args.bank.resolve(),
                 reference_evaluation=args.reference_evaluation.resolve(), witness=args.witness.resolve(),
                 geometry=DATA_PATH)
    expected = {name: getattr(args, name + '_sha256') for name in paths}
    observed = {name: sha(path) for name, path in paths.items()}
    if observed != expected:
        write_json(output / 'failed.json', dict(reason='input SHA-256 differs', expected=expected, observed=observed))
        raise ValueError('input SHA-256 differs')
    reference = json.loads(paths['reference_evaluation'].read_text())
    if (reference['checkpoint_sha256'] != expected['checkpoint']
            or reference['bank_sha256'] != expected['bank']
            or reference['evaluator_source_sha256'] != sha(evaluator.__file__)
            or reference['split_impulse_campaign']['setting_id'] != 'S04'
            or reference['reference_id'] != 'U22' or reference['worlds'] != 32):
        raise ValueError('frozen S04 comparator/evaluator identity differs')
    tape, witness_identity = load_witness(paths['witness'], expected['witness'], reference_spec('U22'), time_scale=args.time_scale)
    originals = {name: getattr(evaluator, name) for name in ('_recorder_class', '_noise_contract', 'bind_bank')}
    state = dict(env=None, table=None, observer=None, collector=None, finished=None, contact_pairs={})
    source_files = [Path(__file__), Path(evaluator.__file__),
                    Path(__import__(ConstraintLoadDiagnostic.__module__, fromlist=['']).__file__),
                    Path(__import__(compare_bank.__module__, fromlist=['']).__file__)]
    write_json(output / 'started.json', dict(schema='z1_u22_reference_baseline_v1',
        driver='scripted archived joint witness through original sampled controller; loaded actor never executed',
        setting_carrier='S04', training=False, model_changes=[], time_scale=args.time_scale,
        original_timing=False, witness=witness_identity, inputs={k: str(v) for k, v in paths.items()},
        input_sha256=observed, source_sha256={str(path): sha(path) for path in source_files},
        actor_trace_parity='not applicable: intentionally different controller commands',
        context_parity='every original bank array and metadata byte identity required'))

    def policy(obs):
        del obs  # matched observation/noise generation remains active; scripted commands ignore it
        env, table = state['env'], state['table']
        if env is None or table is None or state.get('context') is None:
            raise RuntimeError('reference policy called before all matched-context/preflight gates')
        step = env.episode_length_buf.long()
        if bool(((step < 0) | (step >= len(table['raw_action']))).any()):
            raise ValueError('reference command clock exceeds bounded table')
        state['command_step'] = step.clone()
        return table['raw_action'][step].clone()

    def recorder_class():
        return make_reference_recorder(originals['_recorder_class'](), state, output)

    def noise_contract(env, *a, **kw):
        metadata = originals['_noise_contract'](env, *a, **kw)
        state['env'] = env
        state['table'], state['preflight'] = prepare_runtime(env, tape, output)
        state['observer'] = ConstraintLoadDiagnostic(env)
        state['finished'] = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        state['geom_names'] = {i: env.sim.mj_model.geom(i).name for i in range(env.sim.mj_model.ngeom)}
        return metadata

    def bind(path, arrays, metadata, *, create):
        if create:
            raise ValueError('reference comparator must use the archived immutable bank')
        state['context'] = compare_bank(path, arrays, metadata)
        write_json(output / 'context-binding.json', state['context'])
        return dict(bank_sha256=sha(path), physical_context_sha256=evaluator.array_digest(
            {k: v for k, v in arrays.items() if not k.startswith('obs.')}),
            initial_observation_sha256=evaluator.array_digest({k: v for k, v in arrays.items() if k.startswith('obs.')}))

    try:
        evaluator._recorder_class, evaluator._noise_contract, evaluator.bind_bank = recorder_class, noise_contract, bind
        with scripted_runner(registry, policy):
            result = evaluator.evaluate(paths['checkpoint'], output / 'evaluation', paths['bank'],
                                        args.device, split_impulse_setting='S04')
        result.update(measurement='first native episodes; scripted U22 joint reference; original matched observation noise; no window extension',
                      action_producer='scripted reference; checkpoint actor unused', reference_time_scale=args.time_scale,
                      checkpoint_role='frozen environment contract/counter carrier only')
        extra = []
        with np.load(result['physics_trace'], allow_pickle=False) as raw:
            for row in result['contexts']:
                prefix = f"context_{row['context']:02d}."
                trace = {key[len(prefix):]: raw[key] for key in raw.files if key.startswith(prefix)}
                row['reference_execution'] = reference_metrics(trace, result, tape)
                extra.append(dict(context=row['context'], **depth_budget(trace, result['physics_dt_s'])))
        # This is our newly created output, not an archived evaluation; make the driver identity explicit.
        destination = output / 'evaluation' / ('evaluation-' + paths['checkpoint'].stem + '.json')
        destination.write_text(json.dumps(result, indent=2, allow_nan=False))
        if observed != {name: sha(path) for name, path in paths.items()}:
            raise ValueError('frozen baseline inputs changed during execution')
        write_json(output / 'complete.json', dict(schema='z1_u22_reference_baseline_v1', status='complete',
            time_scale=args.time_scale, input_sha256=observed, context_binding=state['context'],
            preflight=state['preflight'], diagnostic_metadata=state['observer'].metadata,
            evaluation_summary=result['summary'], depth_budgets=extra,
            contact_pair_inventory=dict(pairs=list(state['contact_pairs'].values()),
                semantics='active constraint-contact occurrence in first native episodes; names/counts only, not force attribution'),
            artifacts={str(path.relative_to(output)): sha(path) for path in output.rglob('*') if path.is_file()},
            limitations=['chosen timing, not original demonstration timing',
                         'endpoint holding may cause pressing; no commanded extra20mm followthrough',
                         'native horizon only; no recovery beyond termination',
                         'matched contexts may repeat; no32-independent-replications claim',
                         'contact-force safety threshold unspecified',
                         'load benefit requires comparable achieved impulse; slowing is not evidence of learning benefit']))
        return output
    except BaseException as error:
        collector = state['collector']
        if collector is not None and collector.samples:
            common = set.intersection(*(set(row) for row in collector.samples))
            with (output / 'partial-vector-physics.npz').open('xb') as stream:
                np.savez_compressed(stream, **{key: np.stack([row[key] for row in collector.samples]) for key in common})
        if not (output / 'failed.json').exists():
            write_json(output / 'failed.json', dict(error=str(error), traceback=traceback.format_exc(),
                contact_pair_inventory=list(state['contact_pairs'].values())))
        raise
    finally:
        for name, original in originals.items():
            setattr(evaluator, name, original)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'bank', 'reference-evaluation', 'witness'):
        parser.add_argument('--' + name, type=Path, required=True)
        parser.add_argument('--' + name + '-sha256', required=True)
    parser.add_argument('--geometry-sha256', required=True)
    parser.add_argument('--time-scale', type=float, choices=(1., 2.), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    print(run(parser.parse_args()), flush=True)


if __name__ == '__main__':
    main()
