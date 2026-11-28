"""Pure stdlib fixtures: no ML import, environment construction or physical calls."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

W = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(W / 'scripts'))

class ContractTests(unittest.TestCase):
    def module(self):
        spec = importlib.util.find_spec('z1_thirty_evaluation023.release')
        self.assertIsNotNone(spec, 'new closed sixty-case release module is missing')
        from z1_thirty_evaluation023 import release
        return release

    def test_matrix_exactly_matches_prospective_proposal(self):
        a = self.module()
        proposal = json.loads((W / '.superpowers/sdd/2026-10-31-z1-training-evaluation-goal023/EVALUATION-MATRIX-PROPOSAL023.json').read_text())
        self.assertEqual(a.expected_cases(), proposal['cases'])
        self.assertEqual(sum(c['contexts'] for c in a.expected_cases()), 1920)

    def test_root_grant_cannot_add_case_or_reuse_training_approval(self):
        a = self.module()
        release = a.build_release({'release.py': 'a'*64})
        grant = dict(schema='z1_thirty_evaluation_grant023', owner='root', scope='evaluation60_bank32', release_sha256=a.digest(release), issued_epoch=10, expires_epoch=100)
        a.validate_grant(release, grant, now=50)
        for change in ({'schema':'z1_thirty_training_approval020'}, {'owner':'child'}, {'expires_epoch':50}, {'issued_epoch':51}):
            with self.assertRaises(ValueError):a.validate_grant(release, dict(grant, **change), now=50)
        changed = copy.deepcopy(release); changed['cases'].append(changed['cases'][0])
        with self.assertRaises(ValueError):a.validate_grant(changed, grant, now=50)
        changed = copy.deepcopy(release); changed['cases'][0]['checkpoint_sha256']='f'*64
        with self.assertRaises(ValueError):a.validate_release(changed)

    def test_limits_count_whole_scope_floor_once_and_training_block(self):
        a = self.module()
        from z1_thirty_evaluation023.capacity import admit_whole_scope, ONSET_PAYLOAD_BYTES
        self.assertEqual(ONSET_PAYLOAD_BYTES, 4320680)
        required = 3096*1024**2+1024**3
        self.assertEqual(admit_whole_scope(actual_free=required, evaluation_used=0, outstanding_other_reserve=0, training_terminal=True), required)
        for values in (dict(actual_free=required-1), dict(training_terminal=False), dict(outstanding_other_reserve=1)):
            params=dict(actual_free=required,evaluation_used=0,outstanding_other_reserve=0,training_terminal=True);params.update(values)
            with self.assertRaises(ValueError):admit_whole_scope(**params)
        self.assertEqual(admit_whole_scope(actual_free=required-123, evaluation_used=123,outstanding_other_reserve=0,training_terminal=True),required-123)

    def test_copy_inventory_is_exact_and_guarded_before_module_execution(self):
        self.module()
        from z1_thirty_evaluation023.qualified import verify_copies, load_pinned
        pins=verify_copies();self.assertGreater(len(pins),20)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d).resolve()/'evil.py';path.write_text('raise RuntimeError("executed")')
            with self.assertRaisesRegex(ValueError,'SHA'):load_pinned(path,'0'*64,'not_executed023')
        self.assertNotIn('torch',sys.modules)

    def test_allocation_cpu_only_and_closed_slurm_scope(self):
        a=self.module()
        environment=dict(SLURM_CPUS_PER_TASK='2',SLURM_MEM_PER_NODE='8192',SLURM_JOB_ID='123',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
        a.validate_cpu_allocation(environment,'cn0290',{1,2})
        for override in ({'CUDA_VISIBLE_DEVICES':'0'},{'SLURM_GPUS_ON_NODE':'1'},{'SLURM_CPUS_PER_TASK':'4'},{'OMP_NUM_THREADS':'4'}):
            with self.assertRaises(ValueError):a.validate_cpu_allocation(dict(environment,**override),'cn0290',{1,2})
        for host in ('gn01','cn0724.bad','localhost'):
            with self.assertRaises(ValueError):a.validate_cpu_allocation(environment,host,{1,2})

    def test_exclusive_json_preserves_consumed_claim(self):
        self.module()
        from z1_thirty_evaluation023.files import write_once, read_json
        with tempfile.TemporaryDirectory() as d:
            path=Path(d).resolve()/'claim.json';write_once(path, {'case':0})
            with self.assertRaises(FileExistsError):write_once(path, {'case':1})
            self.assertEqual(read_json(path),{'case':0})
            bad=Path(d).resolve()/'duplicate.json';bad.write_text('{"a":1,"a":2}')
            with self.assertRaises(ValueError):read_json(bad)

if __name__=='__main__':unittest.main()
