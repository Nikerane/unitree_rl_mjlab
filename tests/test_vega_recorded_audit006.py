"""Pure recorded-file adapter boundaries; never a policy or scheduler call."""
import csv
from contextlib import contextmanager
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / 'scripts/vega_recorded_audit006.py'
DEPENDENCIES = REPO / 'scripts/vega_evaluation_controller005'
FROZEN = REPO / '.superpowers/sdd/2026-10-23-z1-overnight-execution/evaluation-staged-integration-repair-proposal002'

def ref(path):
    return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}

def adapter():
    spec = importlib.util.spec_from_file_location('recorded_audit006_test', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

class RecordedAuditTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(SCRIPT.is_file(), 'standalone recorded audit adapter is missing')
        self.a = adapter()

    def request(self, base):
        release = base / 'release.json'; release.write_text('{"status":"NOT_ADMITTED"}')
        return dict(schema='z1_recorded_own32_audit006_v1', sources={
            **{name: ref(DEPENDENCIES / (name + '.py')) for name in ('journal', 'measurements')},
            'reviews': ref(REPO / 'scripts/vega_recorded_review006.py'),
            'sealer': ref(FROZEN / 'seal-tools/build_own32_seal.py'),
            'supervisor': ref(FROZEN / 'package/supervisor/cpu_supervisor.py')},
            release=ref(release), index=3, job_id='48759658', raw_root=str(base / 'raw'),
            audit_output=str(base / 'audit'), quota_root=str(base), wall_seconds=60,
            historical_file_only=False)

    def test_exact_request_rejects_policy_execution_and_wrong_types_before_output(self):
        with tempfile.TemporaryDirectory() as d:
            req = self.request(Path(d).resolve())
            for change in ({'execute_policy': True}, {'index': True}, {'index': 1},
                           {'index': 0}, {'job_id': '123;sbatch'}, {'wall_seconds': 0},
                           {'historical_file_only': 'true'}, {'schema': 'unknown'}):
                with self.subTest(change=change), self.assertRaises((ValueError, RuntimeError)):
                    self.a.audit(dict(req, **change))
            self.assertFalse(Path(req['audit_output']).exists())

    def test_pinned_source_tamper_is_rejected_even_with_matching_request_hash(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d).resolve(); req = self.request(base)
            source = base / 'reviews.py'; source.write_bytes((REPO / 'scripts/vega_recorded_review006.py').read_bytes() + b'\nraise Exception("executed")\n')
            req['sources']['reviews'] = ref(source)
            with self.assertRaisesRegex(ValueError, 'pinned'):
                self.a.audit(req)
            self.assertFalse(Path(req['audit_output']).exists())

    def test_source_graph_is_private_and_nonadmitted_release_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            req = self.request(Path(d).resolve())
            before = {name: sys.modules.get(name) for name in ('journal', 'reviews', 'measurements')}
            graph = self.a.load_sources(req['sources'])
            self.assertEqual(before, {name: sys.modules.get(name) for name in before})
            with self.assertRaises(ValueError):
                self.a.audit(req)
            self.assertFalse(Path(req['audit_output']).exists())
            self.assertEqual(graph[3].CONSUMER_SHA256, graph[1].SUPERVISOR_SHA)

    def install_trace_reference(self, root, trace_ref, put):
        case = root / 'original-route+1'
        report = json.loads((case / 'report.json').read_text()); report['native_onset_trace'] = trace_ref
        report_ref = put(case / 'report.json', report)
        for name in ('episodes.json', 'observer-records.json', 'native-boundary-records.json'):
            rows = json.loads((case / name).read_text())
            for row in rows: row['native_onset_trace'] = trace_ref
            put(case / name, rows)
        worker = json.loads((root / 'worker-result.json').read_text())
        worker['reports'][0]['report_sha256'] = report_ref['sha256']; put(root / 'worker-result.json', worker)

    def enrich_fixture_trace(self, req, put):
        # Model the real producer's serialization on newly created test files only.
        # Decode fixture NPZ metadata instead of copying any production counts.
        root = Path(req['raw_root']); case = root / 'original-route+1'
        trace_ref = json.loads((case / 'report.json').read_text())['native_onset_trace']
        trace = self.a.load_sources(req['sources'])[3].read_trace(Path(trace_ref['path']))
        dtypes = {'<f4': 'float32', '<f8': 'float64', '<i8': 'int64', '|b1': 'bool'}
        trace_ref.update(arrays={name: dict(shape=list(row['shape']), dtype=dtypes[row['dtype']]) for name, row in trace.items()},
                         valid_counts=list(trace['valid_counts']['values']), capacity_per_world=881,
                         semantics='onset sample included; literal200ms at slot800; native boundary marked; no precontact dense trace; padding invalid beyond valid_counts')
        self.install_trace_reference(root, trace_ref, put)

    @contextmanager
    def recorded(self, base, arm='native50'):
        # Test-only filesystem constants substitute absent Vega release/quota/evidence namespaces.
        # Actual565 runtime/source checks and require_selected remain unchanged.
        sys.path.insert(0, str(DEPENDENCIES)); sys.path.insert(0, str(DEPENDENCIES / 'tests'))
        try:
            from recorded_fixture import runtime_fixture, put
            req = self.request(base)
            fixture_req, intent, slot, _ = runtime_fixture(base, miss=True, arm=arm)
            evidence = base / 'recorded-audits'; evidence.mkdir()
            req.update(raw_root=fixture_req['raw_root'], job_id='123', index=0, historical_file_only=True, audit_output=str(evidence / 'audit'))
            intent['claim_key'] = 'fixture-file-only'
            slot['private_root'] = str(base / 'private')
            manifest = dict(slots=[slot]*18, supervisor_sha256=self.a.PINS['supervisor'])
            contract_sha = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
            authority = put(base / 'authority.json', dict(status='ADMITTED_ONCE', selected_indices=[0], execution_phase='first_own32', supervisor_sha256=self.a.PINS['supervisor'], slot_keys=['fixture-file-only']*18, allocation_contract_sha256=contract_sha))
            archive = put(base / 'authority-archive.json', dict(status='PASS', independent_readback='PASS', authority_sha256=authority['sha256']))
            manifest.update(authority=authority, authority_archive=archive)
            manifest_ref = put(base / 'manifest.json', manifest)
            release = Path(intent['supervisor_context']['release_path'])
            req['release'] = put(release, dict(status='ADMITTED_ONCE', manifest=manifest_ref))
            intent['supervisor_context']['release_sha256'] = req['release']['sha256']
            root = Path(req['raw_root']); put(root / 'intent.json', intent)
            self.enrich_fixture_trace(req, put)
            ownership = json.loads((root / 'process-group-ownership.json').read_text())
            ownership['intent_sha256'] = ref(root / 'intent.json')['sha256']; put(root / 'process-group-ownership.json', ownership)
            original = self.a.load_sources
            def load(sources):
                graph = original(sources)
                graph[4].load_release = lambda path: json.loads((base / 'manifest.json').read_text())
                return graph
            with patch.object(self.a, 'load_sources', side_effect=load), patch.object(self.a, 'QUOTA_ROOT', str(base), create=True), patch.object(self.a, 'EVIDENCE_ROOT', str(evidence), create=True), patch.object(self.a.os, 'getxattr', create=True, side_effect=lambda p,n: b'1000000000000' if n == 'ceph.quota.max_bytes' else b'0'):
                yield req, intent, put
        finally:
            sys.path.remove(str(DEPENDENCIES)); sys.path.remove(str(DEPENDENCIES / 'tests'))

    def test_recorded_fixture_real_audit_preserves_unsafe_null_and_native_boundaries(self):
        for arm, native in [('native50', 201), ('extended200', 841)]:
            with self.subTest(arm=arm), tempfile.TemporaryDirectory() as d, self.recorded(Path(d).resolve(), arm) as (req, intent, put):
                raw = Path(req['raw_root']); before = {str(p.relative_to(raw)): ref(p)['sha256'] for p in raw.rglob('*') if p.is_file()}
                try: result = self.a.audit(req)
                except Exception as error: self.fail('valid actual six-field producer reference rejected: ' + str(error))
                self.assertEqual(result['status'], 'PASS')
                computation = json.loads((Path(req['audit_output']) / 'computation.json').read_text())
                shard = json.loads(Path(computation['case_evidence']['original-route+1']['path']).read_text())
                self.assertEqual(shard['denominators'], dict(all_first_episodes=32, contact_801=31, genuine_no_contact=1, unknown=0))
                self.assertEqual(shard['starts'][0]['native_count'], native)
                self.assertIsNone(shard['starts'][31]['depth200_m'])
                with gzip.open(shard['windows']['path'], 'rt') as stream: rows = list(csv.DictReader(stream))
                self.assertEqual(len(rows), 3840)
                self.assertEqual(next(r for r in rows if r['world_id']=='0' and r['channel']=='velocity' and r['joint']=='1' and r['window']=='authoritative_0_200ms_inclusive')['peak'], '4.0')
                self.assertTrue(all(r['peak']=='null' for r in rows if r['world_id']=='31'))
                self.assertEqual(before, {str(p.relative_to(raw)): ref(p)['sha256'] for p in raw.rglob('*') if p.is_file()})
                for kind in ('raw', 'runtime', 'parity'):
                    review = json.loads((Path(req['audit_output']) / (kind+'-review.json')).read_text())
                    self.assertEqual(review['computation_sha256'], hashlib.sha256(json.dumps(computation, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest())

    def test_unselected_index_and_foreign_quota_fail_before_output(self):
        for change in ({'index': 6}, {'quota_root': 'parent'}):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as d, self.recorded(Path(d).resolve()) as (req, intent, put):
                if 'quota_root' in change: change = {'quota_root': str(Path(d).resolve().parent)}
                with self.assertRaisesRegex(ValueError, 'selected|quota root|index or'): self.a.audit(dict(req, **change))
                self.assertFalse(Path(req['audit_output']).exists())

    def test_raw_root_output_escape_and_symlink_fail_before_output(self):
        for mode in ('raw', 'source', 'private', 'symlink', 'dependency'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as d, self.recorded(Path(d).resolve()) as (req, intent, put):
                if mode == 'raw': req['raw_root'] = str(Path(d) / 'foreign')
                if mode == 'source': req['audit_output'] = str(Path(intent['source_root']) / 'audit')
                if mode == 'dependency':
                    target = Path(d).resolve() / 'dependency'; target.mkdir()
                    source = target / 'journal.py'; source.write_bytes((DEPENDENCIES / 'journal.py').read_bytes())
                    req['sources']['journal'] = ref(source); req['audit_output'] = str(target / 'audit')
                if mode == 'private':
                    private = Path(d) / 'private'; private.mkdir(); req['audit_output'] = str(private / 'audit')
                if mode == 'symlink':
                    link = Path(d) / 'link'; link.symlink_to(Path(d)); req['audit_output'] = str(link / 'audit')
                with self.assertRaises(ValueError): self.a.audit(req)
                self.assertFalse(Path(req['audit_output']).exists())

    def test_runtime_asset_training_and_control_output_escapes_create_nothing(self):
        for role in ('runtime', 'asset', 'training', 'control'):
            with self.subTest(role=role), tempfile.TemporaryDirectory() as d, self.recorded(Path(d).resolve()) as (req, intent, put):
                parent = {'runtime': Path(intent['runtime_files'][0]['path']).parent,
                          'asset': Path(intent['asset_files'][0]['path']).parent,
                          'training': Path(d).resolve() / 'training',
                          'control': Path(req['release']['path']).parent}[role]
                parent.mkdir(exist_ok=True)
                out = parent / ('escape-' + role); req['audit_output'] = str(out)
                with self.assertRaisesRegex(ValueError, 'dedicated evidence root'):
                    self.a.audit(req)
                self.assertFalse(out.exists())

    def test_dedicated_evidence_root_must_exist_be_real_and_contain_output(self):
        for fault in ('missing', 'symlink', 'root-self', 'sibling'):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as d, self.recorded(Path(d).resolve()) as (req, intent, put):
                evidence = Path(self.a.EVIDENCE_ROOT)
                if fault == 'missing': evidence.rmdir()
                if fault == 'symlink':
                    real = evidence.with_name('real-evidence'); evidence.rename(real); evidence.symlink_to(real, target_is_directory=True)
                if fault == 'root-self': req['audit_output'] = str(evidence)
                if fault == 'sibling': req['audit_output'] = str(evidence.with_name('foreign-audit'))
                with self.assertRaises(ValueError): self.a.audit(req)
                if fault not in ('root-self',): self.assertFalse(Path(req['audit_output']).exists())

    def test_nonterminal_job_mismatch_and_interpreter_withhold_reviews(self):
        for fault in ('terminal', 'job', 'interpreter'):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as d, self.recorded(Path(d).resolve()) as (req, intent, put):
                root = Path(req['raw_root'])
                if fault == 'terminal':
                    p = root / 'supervisor-terminal.json'; value = json.loads(p.read_text()); value['status'] = 'RUNNING'; put(p, value)
                if fault == 'job': req['job_id'] = '456'
                if fault == 'interpreter':
                    intent['python'] = ref(DEPENDENCIES / 'journal.py'); put(root / 'intent.json', intent)
                with self.assertRaisesRegex(ValueError, 'terminal|actual_scheduler|interpreter'):
                    self.a.audit(req)
                out = Path(req['audit_output'])
                self.assertEqual(json.loads((out / 'failure.json').read_text())['status'], 'HOLD')
                self.assertFalse((out / 'raw-review.json').exists())
                self.assertTrue((out / 'request.json').exists())

    def test_global_quota_reserves_full_R_and_control_headroom(self):
        with tempfile.TemporaryDirectory() as d, self.recorded(Path(d).resolve()) as (req, intent, put):
            with patch.object(self.a.os, 'getxattr', side_effect=lambda p,n: b'14176747520' if n == 'ceph.quota.max_bytes' else b'0'):
                with self.assertRaisesRegex(ValueError, 'quota'): self.a.audit(req)
            self.assertFalse(Path(req['audit_output']).exists())

    def test_partial_measurement_evidence_survives_output_cap_failure_without_pass(self):
        with tempfile.TemporaryDirectory() as d, self.recorded(Path(d).resolve()) as (req, intent, put):
            with patch.object(self.a, 'OUTPUT_CAP', 12000):
                with self.assertRaisesRegex(ValueError, 'output role cap'): self.a.audit(req)
            out = Path(req['audit_output'])
            self.assertTrue((out / 'request.json').is_file())
            self.assertTrue((out / 'original-route+1-windows.csv.gz').is_file())
            self.assertFalse((out / 'computation.json').exists())
            self.assertFalse((out / 'raw-review.json').exists())

    def test_malformed_source_refs_are_schema_failures(self):
        with tempfile.TemporaryDirectory() as d:
            req = self.request(Path(d).resolve()); req['sources']['reviews'] = None
            try: self.a.audit(req)
            except Exception as error: self.assertIsInstance(error, ValueError)
            else: self.fail('malformed source reference was accepted')

    def test_compound_trace_reference_rejects_inconsistent_metadata(self):
        for fault in ('missing', 'extra', 'missing-array', 'extra-array', 'dtype', 'shape', 'descriptor-extra', 'capacity', 'counts', 'count-type', 'semantics'):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as d, self.recorded(Path(d).resolve()) as (req, intent, put):
                root = Path(req['raw_root']); case = root / 'original-route+1'
                rich = json.loads((case / 'report.json').read_text())['native_onset_trace']
                if fault == 'missing': del rich['arrays']
                if fault == 'extra': rich['invented'] = True
                if fault == 'missing-array': del rich['arrays']['qvel']
                if fault == 'extra-array': rich['arrays']['invented'] = dict(shape=[32,881], dtype='int64')
                if fault == 'dtype': rich['arrays']['qvel']['dtype'] = 'float64'
                if fault == 'shape': rich['arrays']['qvel']['shape'] = [32,880,6]
                if fault == 'descriptor-extra': rich['arrays']['qvel']['invented'] = True
                if fault == 'capacity': rich['capacity_per_world'] = 880
                if fault == 'counts': rich['valid_counts'][0] -= 1
                if fault == 'count-type': rich['valid_counts'][-1] = False
                if fault == 'semantics': rich['semantics'] += '; changed'
                self.install_trace_reference(root, rich, put)
                with self.assertRaisesRegex(ValueError, 'producer trace'):
                    self.a.audit(req)
                self.assertFalse((Path(req['audit_output']) / 'raw-review.json').exists())

    def test_control_bound_remains_strict_and_every_producer_row_keeps_full_reference(self):
        with tempfile.TemporaryDirectory() as d, self.recorded(Path(d).resolve()) as (req, intent, put):
            root = Path(req['raw_root']); case = root / 'original-route+1'
            rich = json.loads((case / 'report.json').read_text())['native_onset_trace']
            self.assertEqual(set(rich), {'path','sha256','arrays','capacity_per_world','semantics','valid_counts'})
            self.assertEqual(len(rich['arrays']), 7)
            rv = self.a.load_sources(req['sources'])[1]
            with self.assertRaisesRegex(ValueError, 'exact reference schema'): rv.bound(rich, root=root)
            rows = json.loads((case / 'episodes.json').read_text())
            rows[0]['native_onset_trace'] = {key: rich[key] for key in ('path', 'sha256')}; put(case / 'episodes.json', rows)
            with self.assertRaisesRegex(ValueError, 'producer trace'): self.a.audit(req)

    def test_actual_239MB_sparse_source_tree_is_allowed_but_raw_tree_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d).resolve(); req = self.request(base)
            rv = self.a.load_sources(req['sources'])[1]
            source = base / 'frozen-source'; source.mkdir()
            total = 239413733
            for index in range(16):
                size = min(total, 16 * 1048576)
                with (source / ('part%02d.bin' % index)).open('wb') as stream: stream.truncate(size)
                total -= size
            self.assertEqual(total, 0)
            try: members, metadata = self.a.bounded_tree(source, rv, role='source')
            except Exception as error: self.fail('valid 239413733-byte immutable source rejected: ' + str(error))
            self.assertEqual(len(members), 16)
            self.assertEqual(sum(row['st_size'] for name, row in metadata.items() if name != '.'), 239413733)
            with self.assertRaisesRegex(ValueError, 'tree byte'):
                self.a.bounded_tree(source, rv)

    def test_immutable_runtime_hardlinks_are_accepted_and_changed_bytes_are_rejected(self):
        for changed in (False, True):
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as d, self.recorded(Path(d).resolve()) as (req, intent, put):
                runtime = Path(intent['runtime_files'][0]['path'])
                alias = Path(d).resolve() / 'uv-runtime-alias'; alias.hardlink_to(runtime)
                self.assertEqual(runtime.stat().st_nlink, 2)
                if changed:
                    alias.write_bytes(b'changed immutable runtime bytes')
                    with self.assertRaisesRegex(ValueError, 'SHA'): self.a.audit(req)
                    self.assertFalse(Path(req['audit_output']).exists())
                else:
                    try: result = self.a.audit(req)
                    except Exception as error: self.fail('legitimate immutable runtime hardlink rejected: ' + str(error))
                    self.assertEqual(result['status'], 'PASS')
                    self.assertEqual(runtime.stat().st_nlink, 2)

    def test_control_hardlinks_still_reject_before_output(self):
        with tempfile.TemporaryDirectory() as d, self.recorded(Path(d).resolve()) as (req, intent, put):
            release = Path(req['release']['path'])
            (Path(d).resolve() / 'control-alias').hardlink_to(release)
            with self.assertRaisesRegex(ValueError, 'bounded regular input'): self.a.audit(req)
            self.assertFalse(Path(req['audit_output']).exists())

    def test_cli_bounded_stdin_rejects_duplicates_and_oversize(self):
        for payload, reason in [(b'{"schema":1,"schema":2}', 'duplicate'), (b' ' * 1048577, 'byte cap')]:
            with self.subTest(reason=reason):
                result = subprocess.run([sys.executable, '-B', str(SCRIPT), '-'], input=payload, capture_output=True, timeout=10)
                self.assertEqual(result.returncode, 1)
                status = json.loads(result.stderr)
                self.assertEqual(status['status'], 'HOLD')
                self.assertIn(reason, status['reason'])
                self.assertEqual(result.stdout, b'')

if __name__ == '__main__': unittest.main()
