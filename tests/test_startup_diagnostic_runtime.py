"""Independent synthetic call-flow tests, with no ML or simulator imports."""
import copy
from contextlib import contextmanager
import importlib.abc
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


class BlockPhysics(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'numpy', 'mujoco', 'mjlab', 'src', 'warp'}:
            raise RuntimeError('runtime import in pure test: ' + fullname)


def array(shape, value=0.):
    return [array(shape[1:], value) for _ in range(shape[0])] if shape else value


class FakeRuntime:
    def __init__(self, intent, *, native_at=None, bad_clock=False, drift=False):
        self.intent, self.native_at, self.bad_clock, self.drift = intent, native_at, bad_clock, drift
        self.samples = self.calls = self.steps = self.resets = 0
        self.closed = False
        self.recorder = None
        self.terminal = None
        self.obs = {'actor': array((32, 43), .125), 'critic': array((32, 43), .25)}

    def reset_once(self):
        self.resets += 1
        return copy.deepcopy(self.obs)

    def state(self):
        return dict(qpos=array((32, 6), self.samples / 10000),
                    qvel=array((32, 6), -self.samples / 10000))

    def reset_evidence(self, obs):
        return {'realized': self.state(), 'noise': copy.deepcopy(obs)}

    def rng_evidence(self):
        return {'python': '1' * 64, 'numpy': '2' * 64, 'torch_cpu': '3' * 64}

    def actual_counters(self):
        return {'physics': self.samples, 'pd': (self.samples + 7) // 8, 'policy': self.calls}

    def observation_arrays(self, obs):
        return copy.deepcopy(obs)

    def infer_once(self, obs):
        if obs['actor'][0][0] != .125 + self.steps:
            raise RuntimeError('driver did not consume last returned native observation')
        self.calls += 1
        return array((32, 13), self.calls / 100)

    def action_arrays(self, raw):
        return copy.deepcopy(raw), copy.deepcopy(raw)

    def expect_action(self, clipped):
        self.clipped = copy.deepcopy(clipped)

    @contextmanager
    def observe(self, recorder):
        self.recorder = recorder
        try:
            yield
        finally:
            self.recorder = None

    def step_once(self, raw):
        if self.terminal:
            raise RuntimeError('extra integration after native end')
        if raw != self.clipped:
            raise RuntimeError('wrong action forwarded')
        from scripts.z1_startup_diagnostic010.trace_contract import PHYSICS_CHANNELS
        for _ in range(80):
            self.samples += 1
            if self.recorder is not None:
                channels = {k: array(shape, .001) for k, shape in PHYSICS_CHANNELS}
                channels.update(self.state())
                self.recorder.physics(channels)
        self.steps += 1
        self.obs['actor'] = array((32, 43), .125 + self.steps)
        if self.steps == self.native_at:
            flags = {'time_out': [w == 1 for w in range(32)],
                     'nail_driven': [w in (1, 7) for w in range(32)],
                     'reset': [w in (1, 7) for w in range(32)]}
            self.terminal = dict(sample=self.samples, **self.state(),
                                 counters=self.actual_counters(), flags=flags)
            if self.recorder is not None:
                self.recorder.pre_reset({k: flags[k] for k in ('time_out', 'nail_driven')})
        return copy.deepcopy(self.obs)

    def boundary(self):
        if self.terminal:
            return copy.deepcopy(self.terminal)
        flags = {k: [False] * 32 for k in ('time_out', 'nail_driven', 'reset')}
        b = dict(sample=self.samples, **self.state(), counters=self.actual_counters(), flags=flags)
        if self.bad_clock:
            b['counters']['pd'] += 1
        return b

    def accounting(self):
        return dict(science_first_starts=32, policy_calls=self.calls,
                    vector_integrations=self.samples, world_integrations=32 * self.samples,
                    pd_updates=(self.samples + 7) // 8, constructor_world_contexts=32,
                    explicit_reset_world_contexts=32,
                    native_autoreset_world_contexts=2 if self.terminal else 0,
                    extra_forward_calls=0)

    def verify_unchanged(self):
        if self.drift:
            raise ValueError('actor changed')

    def producer_metadata(self):
        return {'synthetic_only': True}

    def close(self):
        self.closed = True


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.guard = BlockPhysics()
        sys.meta_path.insert(0, self.guard)
        self.addCleanup(sys.meta_path.remove, self.guard)
        from scripts.z1_startup_diagnostic010 import runtime
        self.runtime = runtime

    def intent(self, path, dense=True):
        case = dict(case_id='good-on' if dense else 'good-off', dense=dense,
                    output=str(path), policy_index=0, seed=2026103001)
        return dict(case=case, release=dict(cases=[case],
                    bank_refs={'bank': {'sha256': 'b' * 64}},
                    policies=[{'sha256': 'a' * 64}]))

    def test_same_driver_dense_on_off_exact_common_and_consumed_inputs(self):
        with tempfile.TemporaryDirectory() as root:
            paths = [Path(root) / key for key in ('off', 'on')]
            for p in paths:
                p.mkdir()
            runtimes = []
            for p, dense in zip(paths, (False, True)):
                intent = self.intent(p, dense)
                fake = FakeRuntime(intent)
                runtimes.append(fake)
                result = self.runtime.run_case(intent, runtime_factory=lambda _, f=fake: f)
                self.assertEqual(result['counts']['world_integrations'], 25600)
                self.assertEqual((fake.calls, fake.steps, fake.resets), (10, 10, 1))
                self.assertTrue(fake.closed)
            common = [json.loads((p / 'common.json').read_text()) for p in paths]
            self.assertEqual(common[0], common[1])
            self.assertEqual(common[0]['policy_boundaries'][0]['actor_input'][0][0], .125)
            self.assertEqual(common[0]['policy_boundaries'][-1]['actor_input'][0][0], 9.125)
            self.assertFalse((paths[0] / 'trace.json').exists())
            trace = json.loads((paths[1] / 'trace.json').read_text())
            self.assertEqual(len(trace['physics']), 800)
            self.assertEqual(trace['physics'][-1]['channels']['qpos'][0][0], .08)

    def test_native_end_stops_before_second_episode_and_preserves_flags(self):
        with tempfile.TemporaryDirectory() as root:
            intent = self.intent(Path(root))
            fake = FakeRuntime(intent, native_at=2)
            result = self.runtime.run_case(intent, runtime_factory=lambda _: fake)
            self.assertEqual((fake.calls, fake.steps, fake.samples), (2, 2, 160))
            self.assertTrue(result['censored'])
            self.assertEqual(result['counts']['native_autoreset_world_contexts'], 2)
            common = json.loads((Path(root) / 'common.json').read_text())
            flags = common['ending_state']['flags']
            self.assertTrue(flags['time_out'][1] and flags['nail_driven'][1])
            self.assertTrue(flags['nail_driven'][7])
            self.assertTrue(fake.closed)

    def test_actual_clock_or_actor_drift_fails_and_closes_without_success(self):
        for options in ({'bad_clock': True}, {'drift': True}):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as root:
                intent = self.intent(Path(root), dense=False)
                fake = FakeRuntime(intent, **options)
                with self.assertRaises(ValueError):
                    self.runtime.run_case(intent, runtime_factory=lambda _: fake)
                self.assertTrue(fake.closed)
                self.assertFalse((Path(root) / 'case-result.json').exists())

    def test_default_factory_is_never_a_pure_test_and_artifacts_exclusive(self):
        with tempfile.TemporaryDirectory() as root:
            intent = self.intent(Path(root), dense=False)
            fake = FakeRuntime(intent)
            (Path(root) / 'common.json').write_text('preserve evidence')
            with self.assertRaises(FileExistsError):
                self.runtime.run_case(intent, runtime_factory=lambda _: fake)
            self.assertEqual((Path(root) / 'common.json').read_text(), 'preserve evidence')
            self.assertTrue(fake.closed)

    def test_serializer_static_bound_rejects_unbounded_integer_tokens(self):
        from scripts.z1_startup_diagnostic010 import trace_contract as contract
        self.assertLess(contract.maximum_serialized_bytes(), 128 * 1024**2)
        for scalar in (10**99, -(10**99)):
            with self.assertRaises(ValueError):
                contract.check_array(scalar, ())
        # Float32 producers serialize as finite Python floats, including tails.
        for scalar in (3.4028234663852886e38, -1.1754943508222875e-38, -0.0):
            contract.check_array(scalar, ())

    def test_nail_pose_uses_dynamic_nail_site_not_static_block_root(self):
        from types import SimpleNamespace
        expected=array((32,7),.102)
        class SiteArray:
            def __getitem__(self,key):
                self.key=key
                return self
            def squeeze(self,dim):
                self.dim=dim
                return expected
        class NailData:
            site_pose_w=SiteArray()
            @property
            def root_link_pose_w(self):
                raise AssertionError('entity root can be the fixed block, not the nail')
        data=NailData()
        tracker=SimpleNamespace(_nail=SimpleNamespace(data=data),_nail_site_ids=[1])
        self.assertIs(self.runtime.nail_site_pose(tracker),expected)
        self.assertEqual(data.site_pose_w.key,(slice(None),[1]))
        self.assertEqual(data.site_pose_w.dim,1)


class SealerTests(unittest.TestCase):
    def test_pair_checks_whole_common_state_and_stops_on_sensor_noise_drift(self):
        guard = BlockPhysics()
        sys.meta_path.insert(0, guard)
        self.addCleanup(sys.meta_path.remove, guard)
        from scripts.z1_startup_diagnostic010 import runtime, sealer
        with tempfile.TemporaryDirectory() as root:
            paths = [Path(root).resolve() / key for key in ('off', 'on')]
            for p in paths:
                p.mkdir()
            intents=[RuntimeTests().intent(p,dense) for p,dense in zip(paths,(False,True))]
            release=copy.deepcopy(intents[0]['release'])
            release['cases']=[i['case'] for i in intents]
            for p, intent in zip(paths, intents):
                intent['release']=release
                result = runtime.run_case(intent, runtime_factory=lambda x: FakeRuntime(x))
                # In production only admitted child_main writes this after cleanup.
                (p / 'case-result.json').write_bytes(runtime.encoded(result))
            pair = sealer.seal_pair(*map(str, paths))
            self.assertEqual(pair['status'], 'PARITY_PASS')
            reset = json.loads((paths[1] / 'reset.json').read_text())
            reset['state']['qpos'][3][2] += .001
            (paths[1] / 'reset.json').write_bytes(runtime.encoded(reset))
            with self.assertRaises(ValueError):
                sealer.seal_pair(*map(str, paths))


class BootstrapTests(unittest.TestCase):
    def test_child_signal_mask_is_unblocked_before_work(self):
        from scripts.z1_startup_diagnostic010 import __main__ as boot
        import signal
        with patch.object(boot.signal,'pthread_sigmask') as mask:
            boot.unblock_child_signals()
        mask.assert_called_once_with(signal.SIG_UNBLOCK,
                                     {signal.SIGTERM,signal.SIGINT,signal.SIGALRM})

    def test_exact_canonical_document_and_intent_newline_contract(self):
        from scripts.z1_startup_diagnostic010 import __main__ as boot, admission
        with tempfile.TemporaryDirectory() as root:
            p=Path(root).resolve()/'intent.json'
            value={'payload':'synthetic software fixture'}
            body=admission.canonical(value)
            p.write_bytes(body+b'\n')
            self.assertEqual(boot.read_document(p,admission.digest(value),intent=True),value)
            with self.assertRaises(ValueError):
                boot.read_document(p,admission.digest(value),intent=False)
            p.write_bytes(body)
            self.assertEqual(boot.read_document(p,admission.digest(value)),value)
            p.write_bytes(b' '+body)
            with self.assertRaises(ValueError):
                boot.read_document(p,admission.digest(value))


if __name__ == '__main__':
    unittest.main()
