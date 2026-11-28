"""Pure status parsers: no SSH, simulation, target/model imports or actual data."""
import ast
import copy
import datetime as dt
import importlib.util
import io
import json
import os
from types import SimpleNamespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

PATH = Path(__file__).resolve().parents[1] / 'scripts/z1_campaign_status.py'
SPEC = importlib.util.spec_from_file_location('z1_campaign_status_tested', PATH)
S = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(S)
NOW = dt.datetime(2026, 10, 29, 12, tzinfo=dt.timezone.utc)
# Exact bounded historical root record, including its intentionally absent schema.
SLOT04_ACTUAL = b'{\n  "actual_summary": {\n    "bytes": 5293,\n    "path": "/Users/nikerane/.codex/worktrees/a370/unitree_rl_mjlab/.superpowers/sdd/2026-10-23-z1-overnight-execution/evaluation-science-bank-audit-activation019/actual-slot04-derived-summary019.json",\n    "sha256": "b0327b2de1113fed2050b985974d708a4348a1fcb60c26a005076b36c00a9b4e"\n  },\n  "array_alias": "48770890_4",\n  "audit": {\n    "bytes": 1177585,\n    "path": "/cephhome/eunikhilr/campaigns/z1-horizon-evaluation-20261027-staged-integration002/science-audits019/slot-4/audit001/auditor.stdout",\n    "sha256": "b62fc384e1082a494ef31c820b9219527f43e1e2bfdced8ef667abf3f4bc62c7"\n  },\n  "bank": 20261041,\n  "complete_result_metadata_preservation": {\n    "bytes": 4110,\n    "path": "/Users/nikerane/.codex/worktrees/a370/unitree_rl_mjlab/.superpowers/sdd/2026-10-23-z1-overnight-execution/evaluation-science-slot04-result-preservation019/COMPLETE-ACTUAL-SLOT04-RESULT-PRESERVATION019.json",\n    "sha256": "5ed321bfa04bc3817cec861e2e3bbf81e4a5cd554ea157b1c620d1ffab89ac35"\n  },\n  "contacts_raw_held_enforced_impulse_exceedance_worlds": 0,\n  "contacts_velocity_exceedance_worlds_0_200ms": 12,\n  "contacts_velocity_exceedance_worlds_0_50ms": 12,\n  "denominators": {\n    "all_first_episodes": 160,\n    "contact_801": 12,\n    "genuine_no_contact": 148\n  },\n  "derived_bulk_preservation_status": "PENDING_SEPARATE_DERIVED_BUNDLE; exact outputs and all reproducible source/input references recorded; full raw/private archive verified",\n  "derived_execution": {\n    "bytes": 1566,\n    "path": "/Users/nikerane/.codex/worktrees/a370/unitree_rl_mjlab/.superpowers/sdd/2026-10-23-z1-overnight-execution/evaluation-science-bank-audit-activation019/actual-slot04-metrics-execution015.json",\n    "sha256": "49413fa86427cdf6296a24a9650eac1b5a907c275d8cbf01bf3eb5e91df2036e"\n  },\n  "external_raw_dependencies": {\n    "bytes": 61306,\n    "path": "/Users/nikerane/.codex/worktrees/a370/unitree_rl_mjlab/.superpowers/sdd/2026-10-23-z1-overnight-execution/evaluation-science-bank-audit-activation019/actual-slot04-independent-review/EXTERNAL-RAW-DEPENDENCIES-SLOT04-019.json",\n    "sha256": "0ce34ce64695dc1d16af93574bcfce2724d715cafd6c108401549ce7581501ff"\n  },\n  "full1920_complete": false,\n  "full_raw_private_archive_sha256": "d5d59f8f1afd11c53181de0b1d3129f6956bb92e08bcb1f7f0a4c3f7b351afb2",\n  "generated_metrics_worlds": 160,\n  "independent_backup": {\n    "path": "/cephhome/eunikhilr/campaign-backups/z1-horizon-evaluation-20261027-resident004/extended200-seed2026102301/science160-bank20261041/job-48770946/consumer-receipt.json",\n    "sha256": "e8f3945800c6507b6b028f466f9038790f3f18ff522129c18d9e62d290081c28"\n  },\n  "independent_review": {\n    "bytes": 8477,\n    "path": "/Users/nikerane/.codex/worktrees/a370/unitree_rl_mjlab/.superpowers/sdd/2026-10-23-z1-overnight-execution/evaluation-science-bank-audit-activation019/actual-slot04-independent-review/ACTUAL-SLOT04-DATA-BACKUP-REVIEW019.md",\n    "sha256": "f8142620fddaaeb44d24b9cfca288c3e4963815626f106f7bb0caf3643165494"\n  },\n  "interim_report": {\n    "bytes": 12308,\n    "path": "/Users/nikerane/.codex/worktrees/a370/unitree_rl_mjlab/docs/results/2026-10-28-z1-horizon-evaluation-progress.md",\n    "sha256": "901a0042f6fa6e088b26e6a9b3f5fb729461e02ef5b848637ce869798ee82d8c"\n  },\n  "job_id": "48770946",\n  "max_contact_joint_speed_rad_s": 13.823497772216797,\n  "max_no_contact_native_joint_speed_rad_s": 13.954721450805664,\n  "native_common50_censored_contacts": 0,\n  "native_common50_unknown_no_contact": 148,\n  "native_horizon_censored_contacts": 0,\n  "new_physics": 0,\n  "new_training": 0,\n  "no_contact_contact_window_safety": "UNKNOWN",\n  "no_contact_whole_native_velocity_exceedance_worlds": 148,\n  "policy_id": "extended200-seed2026102301",\n  "policy_qualification": false,\n  "recorded_utc": "2026-10-29T00:52:53.979543+00:00",\n  "result_metadata_archive_sha256": "d2fb138a14c877e61712b2315753cfaefd6e9e51907fb1789b378ff9338ab336",\n  "scientific_safety_claim": false,\n  "slot": 4,\n  "source_producer_sha256": "e4f162d7dcc4a3bcb8958cf7ee6f70f68acfce0f27ce9e1dbb73228ccccc3518",\n  "status": "INDEPENDENTLY_VERIFIED_BACKED_AND_ROOT_ADOPTED_160_ORIGINAL_SCIENCE_RECORDS",\n  "utility": {\n    "depth_200ms_m": {\n      "mean": 0.0007737487270181495,\n      "observed": 12\n    },\n    "depth_50ms_m": {\n      "mean": 0.0007670298837183509,\n      "observed": 12\n    },\n    "finalized": 12,\n    "incomplete": 0,\n    "measured_mps": {\n      "mean": 0.5063836549719175,\n      "observed": 12\n    },\n    "productive": 6,\n    "timeout": 160\n  },\n  "verified_records": 160\n}\n'


def snapshot():
    slots = []
    for index in S.INDICES:
        policy, bank = S.target(index)
        slots.append(dict(index=index, policy_id=policy, bank=bank,
                          cases=[dict(case_id=c, episodes_count=None, report_count=None, error=None) for c in S.CASES],
                          audit=None, aggregate=None))
    return dict(schema=S.SCHEMA, array_id=S.ARRAY, manifest_sha256=S.MANIFEST_SHA,
                release_sha256=S.RELEASE_SHA, observed_utc=NOW.isoformat(), mode='offline', slots=slots,
                scheduler=dict(squeue=dict(returncode=0, stdout=''), sacct=dict(returncode=0, stdout='')))


def audit(index=1, contacts=160):
    per_case = [min(32, max(0, contacts - i * 32)) for i in range(5)]
    den = lambda c, n: dict(all_first_episodes=n, contact_801=c, genuine_no_contact=n-c)
    return dict(slot=index, array_alias=f'{S.ARRAY}_{index}', job_id='12345678',
                status='PASS_EXISTING_SCIENCE_DATA_AUDIT_NOT_A_SEAL', denominators=den(contacts, 160),
                cases=[dict(case_id=name, denominators=den(c, 32)) for name, c in zip(S.CASES, per_case)])


def accounting(index=1, state='COMPLETED', exit_code='0:0', end='2026-10-29T11:59:00'):
    return f'{S.ARRAY}_{index}|12345678|{state}|{exit_code}|2026-10-29T10:00:00|{end}|01:59:00|cn0290|2\n'


def embedded_scheduler_capture(queue_stdout='', queue_returncode=0, queue_stderr=''):
    """Execute only the real embedded query loop with a subprocess boundary fake."""
    tree = ast.parse(S.REMOTE)
    loop = next(node for node in tree.body if isinstance(node, ast.For)
                and isinstance(node.target, ast.Tuple)
                and [item.id for item in node.target.elts] == ['name', 'argv'])
    def run(argv, **kwargs):
        if argv[0] == 'squeue':
            if '--user=eunikhilr' not in argv:
                return SimpleNamespace(returncode=1, stdout='', stderr='slurm_load_jobs error: Invalid job id specified')
            return SimpleNamespace(returncode=queue_returncode, stdout=queue_stdout, stderr=queue_stderr)
        return SimpleNamespace(returncode=0, stdout=''.join(accounting(index) for index in S.INDICES), stderr='')
    namespace = dict(subprocess=SimpleNamespace(run=run), os=os, hashlib=__import__('hashlib'),
                     require=S.require, out=dict(scheduler={}))
    exec(compile(ast.Module(body=[loop], type_ignores=[]), '<real-embedded-status-query-loop>', 'exec'), namespace)
    capture = snapshot(); capture['scheduler'] = namespace['out']['scheduler']
    return capture


class StatusParsers(unittest.TestCase):
    def test_original_scope_excludes_qualifications_and_group_ranges(self):
        self.assertEqual(len(S.INDICES), 12)
        self.assertEqual(S.aliases('48770890_[10-11,13-14,16-17%1]'), [10, 11, 13, 14, 16, 17])
        for alias in ('123_1', '48770890_0', '48770890_3', '48770890_[1,1]', '48770890_[1-3]', '48770890_18'):
            with self.assertRaises(ValueError): S.aliases(alias)
        out = S.summarize(snapshot(), NOW)
        self.assertEqual(out['expected_science_records'], 1920)
        self.assertEqual(out['records_observed'], 0)
        self.assertTrue(all(r['contacts_observed'] is None for r in out['slots']))

    def test_scheduler_concrete_alias_duplicates_and_foreign_cpu(self):
        self.assertEqual(S.parse_scheduler(accounting(), True)[1]['job_id'], '12345678')
        for text in (accounting() + accounting(), accounting().replace('48770890_1', '555_1'),
                     accounting().replace('|2\n', '|4\n'), accounting().replace('12345678', 'bad')):
            with self.assertRaises(ValueError): S.parse_scheduler(text, True)
        with self.assertRaises(ValueError): S.parse_scheduler('48770890_1|RUNNING|0:10|cn0290|None\n' * 2)
        grouped = '48770890_[10-11,13-14,16-17%1]|48770890|PENDING|0:0|Unknown|Unknown|00:00:00|None assigned|0\n'
        self.assertEqual(set(S.parse_scheduler(grouped, True)), {10, 11, 13, 14, 16, 17})

    def test_retired_original_array_user_queue_empty_keeps_completed_accounting(self):
        capture = embedded_scheduler_capture()
        result = S.summarize(capture, NOW)
        self.assertEqual(result['scheduler_errors'], [])
        self.assertEqual([row['state'] for row in result['slots']], ['COMPLETED'] * 12)

    def test_user_queue_unrelated_jobs_do_not_become_foreign_original_rows(self):
        queue = ('99999999_1|RUNNING|0:10|cn0290|None\n'
                 '487708900_16|RUNNING|0:10|cn0290|None\n'
                 '42|PENDING|0:00|None|Resources\n')
        capture = embedded_scheduler_capture(queue)
        self.assertEqual(capture['scheduler']['squeue']['stdout'], '')
        self.assertEqual(capture['scheduler']['squeue']['returncode'], 0)
        self.assertEqual(len(capture['scheduler']['squeue']['unfiltered_stdout_sha256']), 64)
        self.assertEqual(S.summarize(capture, NOW)['scheduler_errors'], [])
        self.assertTrue(all(row['state'] == 'COMPLETED' for row in S.summarize(capture, NOW)['slots']))

    def test_user_queue_retains_live_and_malformed_original_target_rows(self):
        line = '48770890_16|RUNNING|0:10|cn0290|None\n'
        capture = embedded_scheduler_capture('99999999_1|RUNNING|0:10|cn0290|None\n' + line)
        self.assertEqual(capture['scheduler']['squeue']['stdout'], line)
        self.assertEqual(next(row for row in S.summarize(capture, NOW)['slots'] if row['index'] == 16)['state'], 'CONFLICT')
        for malformed in ('48770890_16|RUNNING\n', '48770890_bad|RUNNING|0:10|cn0290|None\n',
                          '48770890|RUNNING|0:10|cn0290|None\n', line + line):
            with self.subTest(malformed=malformed):
                capture = embedded_scheduler_capture(malformed)
                self.assertEqual(capture['scheduler']['squeue']['stdout'], malformed)
                with self.assertRaises(ValueError): S.parse_scheduler(capture['scheduler']['squeue']['stdout'])
                self.assertTrue(S.summarize(capture, NOW)['scheduler_errors'])
                self.assertTrue(all(row['state'] == 'SCHEDULER_UNKNOWN' for row in S.summarize(capture, NOW)['slots']))

    def test_nonzero_user_queue_auth_failure_is_not_filtered_or_completed(self):
        stdout = '99999999_1|RUNNING|0:10|cn0290|None\n'
        capture = embedded_scheduler_capture(stdout, 1, 'authentication failed')
        queue = capture['scheduler']['squeue']
        self.assertEqual(queue['returncode'], 1)
        self.assertEqual(queue['stdout'], stdout)
        self.assertEqual(queue['stderr'], 'authentication failed')
        self.assertNotIn('unfiltered_stdout_sha256', queue)
        self.assertTrue(all(row['state'] == 'SCHEDULER_UNKNOWN' for row in S.summarize(capture, NOW)['slots']))

    def test_user_queue_raw_output_cap_applies_before_target_filter(self):
        capture = embedded_scheduler_capture('foreign' * 10000)
        self.assertIsNone(capture['scheduler']['squeue']['returncode'])
        self.assertIn('scheduler output cap', capture['scheduler']['squeue']['stderr'])
        self.assertTrue(all(row['state'] == 'SCHEDULER_UNKNOWN' for row in S.summarize(capture, NOW)['slots']))

    def test_partial_records_not_attempt_progress_or_contacts(self):
        x = snapshot(); row = x['slots'][0]
        row['cases'][0].update(episodes_count=32, report_count=32)
        row['cases'][1].update(episodes_count=16, report_count=16)
        row['cases'][2]['error'] = 'incomplete JSON while writing'
        out = S.summarize(x, NOW); r = out['slots'][0]
        self.assertEqual(r['records_observed'], 48); self.assertEqual(r['unknown_case_counts'], 1)
        self.assertIsNone(r['contacts_observed']); self.assertIn('48+?/160', S.render(out))
        self.assertEqual(out['verified_backed_records'], 0)

    def test_bool_float_and_overflow_case_counts_rejected(self):
        for count in (True, 32.0, 33, -1):
            x = snapshot(); x['slots'][0]['cases'][0]['episodes_count'] = count
            row = S.summarize(x, NOW)['slots'][0]
            self.assertEqual(row['state'], 'METADATA_INVALID'); self.assertIsNone(row['records_observed'])
        x = snapshot(); x['slots'][0]['cases'][0].update(episodes_count=16, report_count=32)
        self.assertEqual(S.summarize(x, NOW)['slots'][0]['state'], 'METADATA_INVALID')

    def test_complete_audit_is_not_backed_or_adopted_and_zero_is_observed(self):
        x = snapshot(); x['slots'][0]['audit'] = dict(summary=audit(contacts=0))
        x['scheduler']['sacct']['stdout'] = accounting()
        r = S.summarize(x, NOW)['slots'][0]
        self.assertEqual(r['contacts_observed'], 0); self.assertEqual(r['contact_denominator'], 160)
        self.assertEqual(r['adopted_records'], 0); self.assertEqual(r['verified_backed_records'], 0)
        self.assertIn('not adopted', r['audit'])
        for field, val in [('all_first_episodes', True), ('contact_801', 0.0), ('genuine_no_contact', 159)]:
            a = audit(contacts=0); a['denominators'][field] = val
            with self.assertRaises(ValueError): S.audit_contacts(a, 1, '12345678')

    def test_audit_missing_case_duplicate_wrong_job_and_partial_denominators(self):
        for fault in ('case', 'duplicate', 'job', 'slot', 'denominator'):
            a = audit()
            if fault == 'case': a['cases'].pop()
            if fault == 'duplicate': a['cases'][1] = copy.deepcopy(a['cases'][0])
            if fault == 'job': a['job_id'] = '99999999'
            if fault == 'slot': a['slot'] = True
            if fault == 'denominator': a['denominators']['all_first_episodes'] = 32
            with self.assertRaises(ValueError): S.audit_contacts(a, 1, '12345678')

    def test_015_population_identity_and_contact_conflict(self):
        policy, bank = S.target(1)
        a = dict(schema='z1_science_per_joint_metrics015_v1', slot_index=1, policy_id=policy, bank=bank,
                 bulk_worlds=160, denominators=audit()['denominators'])
        self.assertEqual(S.aggregate_contacts(a, 1), 160)
        for key, val in [('bulk_worlds', True), ('bulk_worlds', 159), ('bank', float(bank)), ('slot_index', True)]:
            b = copy.deepcopy(a); b[key] = val
            with self.assertRaises(ValueError): S.aggregate_contacts(b, 1)
        x = snapshot(); x['slots'][0]['audit'] = dict(summary=audit(contacts=0)); x['slots'][0]['aggregate'] = dict(summary=a)
        r = S.summarize(x, NOW)['slots'][0]
        self.assertIsNone(r['contacts_observed']); self.assertIn('conflict', ';'.join(r['issues']))

    def test_failed_unknown_conflicting_missing_and_stale_scheduler(self):
        x = snapshot(); x['scheduler']['sacct']['stdout'] = accounting(state='FAILED', exit_code='1:0')
        self.assertEqual(S.summarize(x, NOW)['slots'][0]['state'], 'FAILED')
        x['scheduler']['squeue']['returncode'] = None
        self.assertEqual(S.summarize(x, NOW)['slots'][0]['state'], 'SCHEDULER_UNKNOWN')
        x = snapshot(); x['scheduler']['sacct']['stdout'] = accounting()
        x['scheduler']['squeue']['stdout'] = '48770890_1|RUNNING|0:10|cn0290|None\n'
        self.assertEqual(S.summarize(x, NOW)['slots'][0]['state'], 'CONFLICT')
        x = snapshot(); x['scheduler']['sacct']['stdout'] = accounting(end='Unknown')
        self.assertEqual(S.summarize(x, NOW)['slots'][0]['state'], 'COMPLETED_UNCONFIRMED')
        x['observed_utc'] = (NOW - dt.timedelta(hours=1)).isoformat()
        self.assertTrue(S.summarize(x, NOW)['stale']); self.assertIn('OFFLINE STALE', S.render(S.summarize(x, NOW)))

    def test_changed_missing_duplicate_slot_ids_and_source_pins(self):
        for fault in ('missing', 'duplicate', 'foreign', 'manifest', 'release'):
            x = snapshot()
            if fault == 'missing': x['slots'].pop()
            if fault == 'duplicate': x['slots'][1] = copy.deepcopy(x['slots'][0])
            if fault == 'foreign': x['slots'][0]['index'] = 3
            if fault == 'manifest': x['manifest_sha256'] = '0' * 64
            if fault == 'release': x['release_sha256'] = '0' * 64
            with self.assertRaises(ValueError): S.summarize(x, NOW)
        with self.assertRaises(ValueError): S.loads('{"a":1,"a":2}')

    def test_root_adoption_is_explicit_and_identity_bound(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/'operational-state.json').write_text(json.dumps(dict(evaluation_first_policy_scientific_results014=dict(
                status='INDEPENDENTLY_VERIFIED_AND_BACKED_320_OF_1920', verified_records=320, total_required_records=1920))))
            folder = root/'evaluation-science-slot04-result-preservation019'; folder.mkdir()
            policy, bank = S.target(4)
            adoption = dict(schema='z1_actual_science_bank_root_adoption019_v1',
                status='INDEPENDENTLY_VERIFIED_BACKED_AND_ROOT_ADOPTED_160_ORIGINAL_SCIENCE_RECORDS',
                slot=4, policy_id=policy, bank=bank, array_alias='48770890_4', job_id='12345678', verified_records=160,
                denominators=audit(4)['denominators'])
            p = folder/'ROOT-SLOT04-ADOPTION019.json'; p.write_text(json.dumps(adoption))
            out = S.root_evidence(S.summarize(snapshot(), NOW), root)
            self.assertEqual(out['verified_backed_records'], 480); self.assertEqual(out['adopted_records'], 160)
            adoption['verified_records'] = True; p.write_text(json.dumps(adoption))
            self.assertEqual(S.root_evidence(S.summarize(snapshot(), NOW), root)['adopted_records'], 0)

    def test_terminal128_external_adoption_for_closed_original_slots(self):
        for index in (8, 10, 11, 13, 14, 16, 17):
            with self.subTest(index=index), tempfile.TemporaryDirectory() as d:
                root = Path(d); folder = root/'evaluation-terminal-control-root-recipe128'; folder.mkdir()
                policy, bank = S.target(index)
                adoption = dict(schema='z1_actual_science_bank_root_adoption019_v1',
                    status='INDEPENDENTLY_VERIFIED_BACKED_AND_ROOT_ADOPTED_160_ORIGINAL_SCIENCE_RECORDS',
                    slot=index, policy_id=policy, bank=bank, array_alias=f'48770890_{index}',
                    job_id='12345678', verified_records=160, denominators=audit(index)['denominators'])
                path = folder/f'ROOT-SLOT{index:02d}-ADOPTION019.json'; path.write_text(json.dumps(adoption))
                captured = snapshot(); captured['scheduler']['sacct']['stdout'] = accounting(index)
                result = S.root_evidence(S.summarize(captured, NOW), root)
                self.assertEqual(result['adopted_records'], 160)
                row = next(row for row in result['slots'] if row['index'] == index)
                self.assertEqual(row['root_evidence'], 'ADOPTED')
                self.assertEqual(row['references']['root_confirmation']['path'], str(path))

    def test_terminal128_external_adoption_rejects_identity_and_typed_count_drift(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); folder = root/'evaluation-terminal-control-root-recipe128'; folder.mkdir()
            policy, bank = S.target(8)
            adoption = dict(schema='z1_actual_science_bank_root_adoption019_v1',
                status='INDEPENDENTLY_VERIFIED_BACKED_AND_ROOT_ADOPTED_160_ORIGINAL_SCIENCE_RECORDS',
                slot=8, policy_id=policy, bank=bank, array_alias='48770890_8',
                job_id='12345678', verified_records=160, denominators=audit(8)['denominators'])
            path = folder/'ROOT-SLOT08-ADOPTION019.json'
            captured = snapshot(); captured['scheduler']['sacct']['stdout'] = accounting(8)
            for field, value in [('schema', None), ('status', 'PASS'), ('slot', 5), ('slot', True),
                                 ('policy_id', 'native50-seed2026102301'), ('bank', 20261041),
                                 ('bank', float(bank)), ('array_alias', '48770890_5'),
                                 ('job_id', '99999999'), ('verified_records', True),
                                 ('denominators', dict(all_first_episodes=160, contact_801=159, genuine_no_contact=0))]:
                changed = copy.deepcopy(adoption); changed[field] = value; path.write_text(json.dumps(changed))
                with self.subTest(field=field, value=value):
                    result = S.root_evidence(S.summarize(captured, NOW), root)
                    self.assertEqual(result['adopted_records'], 0)
                    self.assertIn('root record:', ';'.join(result['slots'][5]['issues']))

    def test_existing_invalid_canonical_adoption_never_uses_valid_terminal128_record(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); external = root/'evaluation-terminal-control-root-recipe128'; external.mkdir()
            policy, bank = S.target(8)
            adoption = dict(schema='z1_actual_science_bank_root_adoption019_v1',
                status='INDEPENDENTLY_VERIFIED_BACKED_AND_ROOT_ADOPTED_160_ORIGINAL_SCIENCE_RECORDS',
                slot=8, policy_id=policy, bank=bank, array_alias='48770890_8',
                job_id='12345678', verified_records=160, denominators=audit(8)['denominators'])
            (external/'ROOT-SLOT08-ADOPTION019.json').write_text(json.dumps(adoption))
            canonical = root/'evaluation-science-slot08-result-preservation019'; canonical.mkdir()
            path = canonical/'ROOT-SLOT08-ADOPTION019.json'
            captured = snapshot(); captured['scheduler']['sacct']['stdout'] = accounting(8)
            for body in ('{broken', json.dumps(dict(adoption, slot=5))):
                path.write_text(body)
                self.assertEqual(S.root_evidence(S.summarize(captured, NOW), root)['adopted_records'], 0)
            path.unlink(); path.symlink_to(root/'absent-original-canonical-record.json')
            self.assertEqual(S.root_evidence(S.summarize(captured, NOW), root)['adopted_records'], 0)

    def test_terminal128_location_does_not_adopt_unrelated_slot05(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); external = root/'evaluation-terminal-control-root-recipe128'; external.mkdir()
            policy, bank = S.target(5)
            adoption = dict(schema='z1_actual_science_bank_root_adoption019_v1',
                status='INDEPENDENTLY_VERIFIED_BACKED_AND_ROOT_ADOPTED_160_ORIGINAL_SCIENCE_RECORDS',
                slot=5, policy_id=policy, bank=bank, array_alias='48770890_5',
                job_id='12345678', verified_records=160, denominators=audit(5)['denominators'])
            (external/'ROOT-SLOT05-ADOPTION019.json').write_text(json.dumps(adoption))
            captured = snapshot(); captured['scheduler']['sacct']['stdout'] = accounting(5)
            result = S.root_evidence(S.summarize(captured, NOW), root)
            self.assertEqual(result['adopted_records'], 0)
            self.assertEqual(next(r for r in result['slots'] if r['index'] == 5)['root_evidence'], 'unconfirmed')

    def test_real_slot04_exact_missing_schema_record_and_no_generic_bypass(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); folder = root/'evaluation-science-slot04-result-preservation019'; folder.mkdir()
            p = folder/'ROOT-SLOT04-ADOPTION019.json'; p.write_bytes(SLOT04_ACTUAL)
            actual = json.loads(SLOT04_ACTUAL)
            self.assertNotIn('schema', actual)
            self.assertEqual(actual['verified_records'], 160)
            self.assertEqual(actual['generated_metrics_worlds'], 160)
            x = snapshot(); x['scheduler']['sacct']['stdout'] = accounting(4).replace('12345678', '48770946')
            self.assertEqual(S.root_evidence(S.summarize(x, NOW), root)['adopted_records'], 160)
            for key, value in [('generated_metrics_worlds', True), ('verified_records', True),
                               ('job_id', '99999999'), ('schema', 'invented'), ('recorded_utc', 'changed')]:
                bad = copy.deepcopy(actual); bad[key] = value; p.write_text(json.dumps(bad))
                self.assertEqual(S.root_evidence(S.summarize(x, NOW), root)['adopted_records'], 0)
            # Even a semantically similar serialization is not the pinned original.
            p.write_text(json.dumps(actual))
            self.assertEqual(S.root_evidence(S.summarize(x, NOW), root)['adopted_records'], 0)
            p.unlink(); folder5 = root/'evaluation-science-slot05-result-preservation019'; folder5.mkdir()
            policy, bank = S.target(5); bad = dict(actual, slot=5, policy_id=policy, bank=bank, array_alias='48770890_5')
            (folder5/'ROOT-SLOT05-ADOPTION019.json').write_text(json.dumps(bad))
            self.assertEqual(S.root_evidence(S.summarize(snapshot(), NOW), root)['adopted_records'], 0)

    def test_offline_does_not_read_current_root_records(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'snapshot.json'; value = snapshot(); value['observed_utc'] = dt.datetime.now(dt.timezone.utc).isoformat(); p.write_text(json.dumps(value))
            with patch.object(S, 'root_evidence', side_effect=AssertionError('offline must not read current root state')), \
                 patch('sys.stdout', new_callable=io.StringIO) as output:
                code = S.main(['--snapshot', str(p), '--json'])
            self.assertEqual(code, 0); result = json.loads(output.getvalue())
            self.assertEqual(result['mode'], 'offline'); self.assertEqual(result['verified_backed_records'], 0)

    def test_offline_fifo_directory_and_symlink_reject_without_blocking_read(self):
        value = snapshot(); value['observed_utc'] = dt.datetime.now(dt.timezone.utc).isoformat()
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); fifo = root/'snapshot.fifo'; os.mkfifo(fifo)
            regular = root/'regular.json'; regular.write_text(json.dumps(value))
            link = root/'link.json'; link.symlink_to(regular)
            for path in (fifo, root, link):
                with self.subTest(path=path), patch.object(Path, 'read_bytes', return_value=json.dumps(value).encode()) as unsafe, \
                     patch.object(S, 'collect', side_effect=AssertionError('no SSH for offline')), \
                     patch('sys.stdout', new_callable=io.StringIO) as output:
                    self.assertEqual(S.main(['--snapshot', str(path), '--json']), 2)
                    self.assertFalse(unsafe.called)
                    self.assertEqual(json.loads(output.getvalue())['status'], 'SSH_OR_METADATA_UNKNOWN')
            self.assertEqual(S.read_snapshot(regular), regular.read_bytes())

    def test_snapshot_size_and_descriptor_drift_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'capture.json'; p.write_bytes(b'owned')
            fields = ('st_dev', 'st_ino', 'st_mode', 'st_nlink', 'st_uid', 'st_gid', 'st_size', 'st_mtime_ns', 'st_ctime_ns')
            initial = p.stat(); changed = SimpleNamespace(**{k:getattr(initial, k) for k in fields})
            changed.st_mtime_ns += 1
            with patch.object(S.os, 'fstat', side_effect=[initial, changed]):
                with self.assertRaises(ValueError): S.read_snapshot(p)
            p.write_bytes(b'x' * (S.MAX_CAPTURE + 1))
            with self.assertRaises(ValueError): S.read_snapshot(p)

    def test_save_is_explicit_exclusive_and_failure_has_no_counts(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d).resolve()/'capture.json'; S.save_snapshot(p, b'{}')
            with self.assertRaises(FileExistsError): S.save_snapshot(p, b'new')
        with patch.object(S, 'collect', side_effect=OSError('SSH unavailable')), patch('sys.stdout', new_callable=io.StringIO) as output:
            self.assertEqual(S.main(['--json']), 2)
        result = json.loads(output.getvalue()); self.assertEqual(result['status'], 'SSH_OR_METADATA_UNKNOWN')
        self.assertNotIn('records_observed', result)


if __name__ == '__main__':
    unittest.main()
