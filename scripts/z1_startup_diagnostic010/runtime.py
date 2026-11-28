"""Closed-loop startup recording. Physical imports occur only in the factory.

This module does not grant admission. The finite worker consumes the approval,
verifies file closure/allocation, and claims a case before calling run_case.
"""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

from .observer import Recorder, attach_native_seams
from .trace_contract import check_array, need, validate_common


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def write_once(path, value, cap):
    body = encoded(value)
    need(len(body) <= cap, 'serialized artifact exceeds admitted cap')
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'wb') as stream:
        stream.write(body)
        stream.flush()
        os.fsync(stream.fileno())
    return {'path': str(path), 'sha256': hashlib.sha256(body).hexdigest(), 'size': len(body)}


def counters(sample):
    return {'physics': sample, 'pd': (sample + 7) // 8, 'policy': (sample + 79) // 80}


def nail_site_pose(tracker):
    """The entity also contains a fixed block; its root is not the nail pose."""
    return tracker._nail.data.site_pose_w[:, tracker._nail_site_ids].squeeze(1)


def run_case(intent, *, runtime_factory=None):
    """One already-admitted first-episode vector prefix; never retries.

    An injected factory is a pure test seam. It is never selectable by the CLI.
    Off/on use this same loop, reset and lightweight boundary observer.
    """
    case, release = intent['case'], intent['release']
    need(case in release['cases'], 'case differs from closed release')
    output = Path(case['output'])
    need(output.is_dir() and not output.is_symlink(), 'worker-provisioned fresh output required')
    runtime = None
    try:
        runtime = (runtime_factory or _build_runtime)(intent)
        obs = runtime.reset_once()
        initial = runtime.state()
        check_array(initial['qpos'], (32, 6))
        check_array(initial['qvel'], (32, 6))
        reset_info = runtime.reset_evidence(obs)
        rng_start = runtime.rng_evidence()
        common = dict(reset_physical_hash=digest(initial),
                      reset_noise_hash=digest(runtime.observation_arrays(obs)),
                      bank_hash=release['bank_refs']['bank']['sha256'],
                      reset_controller_counters=runtime.actual_counters(),
                      policy_boundaries=[], ending_state=None,
                      starting_rng=digest(rng_start), final_rng=None)
        need(common['reset_controller_counters'] == counters(0), 'controller not at reset clock')
        recorder = Recorder() if case['dense'] else None
        if recorder is not None:
            recorder.reset(initial)
        last_flags = None
        with runtime.observe(recorder):
            for step in range(10):
                # These are the values already returned by native reset/step.
                consumed = runtime.observation_arrays(obs)['actor']
                raw = runtime.infer_once(obs)
                raw_rows, clipped_rows = runtime.action_arrays(raw)
                if recorder is not None:
                    recorder.policy(consumed, raw_rows, clipped_rows)
                runtime.expect_action(clipped_rows)
                obs = runtime.step_once(raw)
                boundary = runtime.boundary()
                expected = (step + 1) * 80
                need(boundary['sample'] == expected and boundary['counters'] == counters(expected),
                     'actual native physics/PD/policy clocks differ')
                check_array(boundary['qpos'], (32, 6))
                check_array(boundary['qvel'], (32, 6))
                row = dict(boundary, actor_input=consumed, raw_action=raw_rows,
                           clipped_action=clipped_rows)
                common['policy_boundaries'].append(row)
                write_once(output / ('step-%02d.json' % step),
                           dict(sample=boundary['sample'], counters=boundary['counters'],
                                flags=boundary['flags']), 65536)
                last_flags = boundary['flags']
                if any(last_flags['reset']):
                    break  # Never integrate a second episode after native autoreset.
        common['ending_state'] = {key: deepcopy(common['policy_boundaries'][-1][key])
                                  for key in ('sample', 'qpos', 'qvel', 'counters', 'flags')}
        rng_final = runtime.rng_evidence()
        common['final_rng'] = digest(rng_final)
        validate_common(common)
        native = any(last_flags['reset'])
        reason = 'native' if native else 'horizon'
        if recorder is not None:
            trace = recorder.finish(reason, common)
        else:
            trace = None
        counts = runtime.accounting()
        steps = len(common['policy_boundaries'])
        expected_counts = dict(science_first_starts=32, policy_calls=steps,
                               vector_integrations=80 * steps, world_integrations=32 * 80 * steps,
                               pd_updates=10 * steps, constructor_world_contexts=32,
                               explicit_reset_world_contexts=32, extra_forward_calls=0)
        need(all(type(counts.get(k)) is int and counts[k] == v for k, v in expected_counts.items()),
             'actual call/reset accounting differs')
        need(type(counts['native_autoreset_world_contexts']) is int
             and counts['native_autoreset_world_contexts'] == sum(last_flags['reset']),
             'unaccounted native reset contexts')
        runtime.verify_unchanged()
        reset_record = dict(state=initial, bank=reset_info, rng_start=rng_start,
                            rng_final=rng_final, producer=runtime.producer_metadata())
        refs = {'reset': write_once(output / 'reset.json', reset_record, 2 * 1024**2),
                'common': write_once(output / 'common.json', common, 8 * 1024**2)}
        if trace is not None:
            recorder.write(output / 'trace.json', 128 * 1024**2)
            body = (output / 'trace.json').read_bytes()
            refs['trace'] = dict(path=str(output / 'trace.json'),
                                 sha256=hashlib.sha256(body).hexdigest(), size=len(body))
        result = dict(schema='z1_startup_case013', status='COMPUTATION_COMPLETE_REVIEW_REQUIRED',
                      case_id=case['case_id'], dense=case['dense'], policy=release['policies'][case['policy_index']],
                      bank=release['bank_refs']['bank'], seed=case['seed'], counts=counts,
                      manifest_sha256=digest(release),
                      reason=reason, censored=common['ending_state']['sample'] < 800,
                      artifacts=refs, scientific_qualification='NOT_ESTABLISHED_BY_SOFTWARE')
        # The admitted child writes case-result.json after this function returns
        # and after close/immutability checks have succeeded.
        return result
    finally:
        if runtime is not None:
            runtime.close()


def _build_runtime(intent):
    """Only called by an admitted, freshly claimed Slurm child."""
    # Neither construction nor imports in this function are pure qualification.
    import random
    import numpy as np
    import torch
    import warp as wp
    # Set before mjlab/scene construction initializes or compiles Warp kernels.
    wp.config.kernel_cache_dir=str(Path(intent['case']['private'])/'cache'/'warp')
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
    import src.tasks  # noqa: F401 -- frozen task registration, never current checkout
    from src.tasks.hammer.rl.impact_speed_contract import (
        build_impact_speed_metadata, validate_impact_speed_metadata, validate_impact_speed_models,
    )
    from src.tasks.hammer.rl.impact_speed_wrapper import (
        configure_impact_speed_experiment, configure_impact_speed_controller,
        install_impact_speed_controller, wrap_impact_speed_env,
    )
    release, case = intent['release'], intent['case']
    metadata = release['metadata']['manifest_content']
    frozen_root = Path(release['frozen_source_root'])
    for name, module in list(sys.modules.items()):
        origin = getattr(module, '__file__', None)
        if name == 'src' or name.startswith('src.'):
            need(origin is not None and Path(origin).resolve().is_relative_to(frozen_root),
                 'scientific module escaped frozen training source: ' + name)
    for name, expected in metadata['runtime_roles'].items():
        # Role labels mjlab_runner/rsl_runner denote a file, not an import name.
        if name in ('mjlab', 'torch', 'mujoco', 'mujoco_warp', 'rsl_rl'):
            module = sys.modules.get(name)
            need(module is not None and Path(module.__file__).resolve() == Path(expected).resolve(),
                 'runtime import origin differs: ' + name)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    contract_ref = release['bank_refs']['contracts']
    records = json.loads(Path(contract_ref['path']).read_text())
    record = records[case['policy_index']]
    policy_ref = release['policies'][case['policy_index']]
    need(record['checkpoint_path'] == policy_ref['path']
         and record['checkpoint_sha256'] == policy_ref['sha256'], 'checkpoint/contract join differs')
    cfg, agent = load_env_cfg(record['task'], play=False), load_rl_cfg(record['task'])
    configure_impact_speed_experiment(cfg, bounds=(1., 1.5), cost=.8493676, mode='policy')
    configure_impact_speed_controller(cfg, sampled_pd500=True, gain_mode='variable')
    need(set(cfg.terminations) == {'nail_driven', 'time_out'}, 'unexpected termination set')
    end, timeout = cfg.terminations['nail_driven'], cfg.terminations['time_out']
    need(end.func.__module__ == 'src.tasks.hammer.mdp.spline_horizon'
         and end.func.__name__ == 'horizon_window_complete' and end.params == {'window_s': .2}
         and end.time_out is False and timeout.time_out is True and cfg.episode_length_s == 20.,
         'native termination recipe differs')
    cfg.scene.num_envs, cfg.seed = 32, case['seed']
    env = ManagerBasedRlEnv(cfg, device='cpu')
    try:
        install_impact_speed_controller(env, sampled_pd500=True, gain_mode='variable')
        adapter = NativeRuntime(env, intent, torch, np, random)
        wrapped = wrap_impact_speed_env(env, agent.clip_actions)  # Existing setup reset: 32 contexts.
        adapter.wrapped = wrapped
        need(adapter.reset_contexts == 32, 'unexpected constructor/wrapper reset contexts')
        runner = load_runner_cls(record['task'])(wrapped, asdict(agent), device='cpu')
        adapter.runner = runner
        saved = runner.load(policy_ref['path'], load_cfg={'actor': True}, strict=True, map_location='cpu')
        contract = build_impact_speed_metadata(env, wrapped.clip_actions)
        validate_impact_speed_metadata(record['impact_speed_contract'], contract)
        validate_impact_speed_metadata((saved or {}).get('impact_speed_contract'), contract)
        validate_impact_speed_models(runner.alg.actor, runner.alg.critic, contract)
        need(env.common_step_counter == 2400 and wrapped.clip_actions == 1.,
             'loaded clock/action clip differs')
        adapter.contract = contract
        adapter.policy = runner.get_inference_policy(device='cpu')
        need(not adapter.policy.training and not adapter.policy.obs_normalizer.training,
             'evaluation mode and frozen normalization required')
        adapter.before_model = adapter.model_digest()
        spec = importlib.util.spec_from_file_location('_z1_startup_bank013', release['bank_refs']['adapter']['path'])
        bank = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bank)
        adapter.bank = bank
        return adapter
    except BaseException:
        if 'adapter' in locals():
            adapter.close()
        else:
            env.close()
        raise


class NativeRuntime:
    """Read-only adapter at existing native producer seams, never a controller."""
    def __init__(self, env, intent, torch, numpy, random):
        self.env, self.intent = env, intent
        self.torch, self.numpy, self.random = torch, numpy, random
        self.controller = env._sampled_pd500
        self.reset_contexts = self.native_resets = self.calls = self.samples = 0
        self.pre_native = None
        self.held = None
        self.expected_action = None
        self.previous_started = None
        self.bank_evidence = None
        self.closed = False
        self._reset_original = self.controller.original_reset_idx
        def counted_reset(ids=None):
            count = 32 if ids is None else len(ids)
            before = self.reset_contexts
            phase = 'wrapper_setup' if before == 0 else 'bank_initial' if before == 32 else 'native'
            event = dict(phase=phase, world_contexts=count,
                         world_ids=list(range(32)) if ids is None else self.array(ids))
            output = Path(self.intent['case']['output'])
            write_once(output / ('reset-%03d-attempt.json' % before), event, 65536)
            self.reset_contexts += count
            result = self._reset_original(ids)
            write_once(output / ('reset-%03d-complete.json' % before), event, 65536)
            return result
        self.controller.original_reset_idx = counted_reset

    def array(self, value):
        return value.detach().cpu().tolist()

    def state(self):
        c, d = self.controller, self.env.sim.data
        return {'qpos': self.array(d.qpos[:, c.qids][:, c.ids]),
                'qvel': self.array(d.qvel[:, c.vids][:, c.ids])}

    def actual_counters(self):
        return {'physics': self.controller.count, 'pd': self.controller.updates, 'policy': self.calls}

    def observation_arrays(self, obs):
        need(set(obs.keys()) == {'actor', 'critic'}, 'unexpected observation groups')
        result = {k: self.array(obs[k]) for k in ('actor', 'critic')}
        for rows in result.values():
            check_array(rows, (32, 43))
        return result

    def reset_once(self):
        ref = self.intent['release']['bank_refs']['bank']
        self.env.seed(self.intent['case']['seed'])
        with self.bank.create_context(self.env, ref['path'], ref['sha256']):
            obs, _ = self.wrapped.reset()
            self.bank_evidence = self.bank.verify_reset(self.env, obs, ref['path'], ref['sha256'])
        need(self.reset_contexts == 64, 'unexpected setup reset count')
        self.previous_started = self.env._hammer_first_strike.started.detach().clone()
        return obs

    def reset_evidence(self, obs):
        need(self.bank_evidence is not None, 'no realized native reset proof')
        return self.bank_evidence

    def infer_once(self, obs):
        need(self.calls < 10 and self.samples == self.calls * 80, 'extra policy call')
        with self.torch.inference_mode():
            action = self.policy(obs, stochastic_output=False)
        need(tuple(action.shape) == (32, 13) and bool(self.torch.isfinite(action).all()),
             'invalid deterministic actor action')
        self.calls += 1
        return action

    def action_arrays(self, raw):
        return self.array(raw), self.array(raw.clamp(-1., 1.))

    def expect_action(self, clipped):
        self.expected_action = clipped

    def step_once(self, raw):
        need(self.pre_native is None, 'refusing integration after a native end')
        with self.torch.inference_mode():
            obs, _, _, _ = self.wrapped.step(raw)
        return obs

    def flags(self):
        manager = self.env.termination_manager
        flags = {k: self.array(manager.get_term(k)) for k in ('time_out', 'nail_driven')}
        flags['reset'] = [a or b for a, b in zip(flags['time_out'], flags['nail_driven'])]
        need(self.array(self.env.reset_time_outs) == flags['time_out']
             and self.array(self.env.reset_terminated) == flags['nail_driven']
             and self.array(self.env.reset_buf) == flags['reset'], 'native aggregate cause mismatch')
        return flags

    def boundary(self):
        if self.pre_native is not None:
            return deepcopy(self.pre_native)
        return dict(sample=self.samples, **self.state(), counters=self.actual_counters(), flags=self.flags())

    @contextmanager
    def observe(self, recorder):
        c, env, torch = self.controller, self.env, self.torch
        def before(source):
            need(c.count == self.samples and c.updates == self.samples // 8 + 1,
                 'pre-integration PD clock differs')
            if self.samples % 80 == 0:
                need(self.array(env.action_manager.action) == self.expected_action,
                     'actual processed action differs from recorded clipping')
            if recorder is not None:
                live_target = env.sim.data.ctrl[:, c.ids]
                self.current_target = self.array(live_target)
                if self.samples % 8 == 0:
                    q = env.sim.data.qpos[:, c.qids][:, c.ids]
                    v = env.sim.data.qvel[:, c.vids][:, c.ids]
                    need(c.applied_kp is not None and c.applied_kd is not None,
                         'missing actual sampled gains')
                    self.held = {k: self.array(value) for k, value in dict(
                        sampled_target=c.applied_joint_position, sampled_qvel=v,
                        kp=c.applied_kp, kd=c.applied_kd,
                        pd_position=c.applied_kp * (c.applied_joint_position - q),
                        pd_damping=-c.applied_kd * v,
                        requested_torque=c.requested_torque[:, c.ids],
                        clipped_torque=c.torque[:, c.ids], saturation=c.saturated[:, c.ids],
                        torque_limits=c.limits[c.ids, 1].unsqueeze(0).expand(32, -1)).items()}
                    need(torch.equal(c.applied_kp * (c.applied_joint_position - q) - c.applied_kd * v,
                                     c.requested_torque[:, c.ids]),
                         'sampled PD component/retained requested torque join differs')
        def after(source):
            self.samples += 1
            need(self.samples <= 800 and c.count == self.samples
                 and c.updates == (self.samples + 7) // 8, 'actual substep overrun or clock drift')
            if recorder is None:
                return
            tracker, accumulator = env._hammer_first_strike, env._hammer_substep_impulse
            head = tracker._robot.data.site_pos_w[:, tracker._site_ids].squeeze(1)
            ref = env._strike_reference
            onset = tracker.started & ~self.previous_started
            self.previous_started = tracker.started.detach().clone()
            channels = dict(self.held, **self.state(), requested_target=self.current_target,
                applied_torque=self.array(env.sim.data.actuator_force[:, c.ids]),
                qfrc_constraint=self.array(accumulator._robot.data._joint_dof_field('qfrc_constraint')[:, accumulator._joint_ids]),
                joint_impulse=self.array(accumulator.impulse), head_position=self.array(head),
                head_orientation=self.array(tracker._robot.data.site_quat_w[:, tracker._site_ids].squeeze(1)),
                nail_pose=self.array(nail_site_pose(tracker)),
                reference_phase=self.array(ref.preview(head, env.episode_length_buf)),
                height_error=self.array(ref.diagnose_current_height(head)[2]),
                contact=self.array((tracker._contact_sensor.data.found > 0).any(dim=-1)),
                contact_onset=self.array(onset))
            recorder.physics(channels)
        def pre_reset(source, ids):
            need(self.pre_native is None and self.samples % 80 == 0, 'unexpected repeated/manual native reset')
            self.pre_native = dict(sample=self.samples, **self.state(),
                                   counters=self.actual_counters(), flags=self.flags())
            count = sum(self.pre_native['flags']['reset'])
            need(count > 0 and len(ids) == count, 'native reset ids/cause count differs')
            self.native_resets += count
            if recorder is not None:
                recorder.pre_reset({k: self.pre_native['flags'][k] for k in ('time_out', 'nail_driven')})
        with attach_native_seams(env, before, after, pre_reset):
            yield

    def rng_evidence(self):
        # Configured observation noise uses global torch RNG. The native CPU
        # MuJoCo/Warp evolution has no configured stochastic sensor generator.
        n = self.numpy.random.get_state()
        return dict(python=digest(self.random.getstate()),
                    numpy=digest([n[0], n[1].tolist(), int(n[2]), int(n[3]), float(n[4])]),
                    torch_cpu=hashlib.sha256(self.torch.get_rng_state().numpy().tobytes()).hexdigest(),
                    simulator='CPU deterministic dynamics; no independent generator configured',
                    noise='native configured torch-global observation noise; no tape reproduction claim')

    def model_digest(self):
        h = hashlib.sha256()
        for key, value in sorted(self.runner.alg.actor.state_dict().items()):
            h.update(encoded([key, list(value.shape), str(value.dtype)]))
            h.update(value.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    def verify_unchanged(self):
        from src.tasks.hammer.rl.impact_speed_contract import build_impact_speed_metadata, validate_impact_speed_metadata
        need(self.model_digest() == self.before_model, 'actor/normalizer changed during evaluation')
        validate_impact_speed_metadata(self.contract,
                                      build_impact_speed_metadata(self.env, self.wrapped.clip_actions))

    def accounting(self):
        return dict(science_first_starts=32, policy_calls=self.calls,
                    vector_integrations=self.samples, world_integrations=self.samples * 32,
                    pd_updates=self.controller.updates, constructor_world_contexts=32,
                    explicit_reset_world_contexts=32,
                    native_autoreset_world_contexts=self.native_resets, extra_forward_calls=0)

    def producer_metadata(self):
        return dict(physics_state='integrated qpos/qvel at sample1..800',
                    contract_sha256=digest(self.contract),
                    source_root=self.intent['release']['frozen_source_root'],
                    pd='pre-integration 500Hz sample; held for 8 integrations',
                    actual_torque='native actuator_force, unit gear, canonical controller.ids',
                    orientation='native head site matrix converted to wxyz; nail_top site xyz+wxyz',
                    site_lag_physics_steps=-1,
                    boundary='input arrays from preceding policy call; physical state at post-step sample',
                    setup='32 wrapper reset contexts plus32 reseeded bank contexts; no setup integration',
                    inference='deterministic_output, stochastic_output=False, eval, frozen actor normalizer')

    def close(self):
        if not self.closed:
            self.controller.original_reset_idx = self._reset_original
            self.env.close()
            self.closed = True
