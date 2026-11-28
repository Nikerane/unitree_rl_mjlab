"""Pure repair016 regressions: bounded files and fake children, no science imports."""
import copy
import errno
import hashlib
import importlib.abc
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from unittest.mock import patch

class ScienceGuard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'mujoco', 'mujoco_warp', 'mjlab', 'src', 'numpy'}:
            raise RuntimeError('forbidden scientific import: ' + fullname)

_guard = ScienceGuard()
sys.meta_path.insert(0, _guard)
try:
    from scripts.z1_startup_diagnostic016 import admission as a, worker as w
finally:
    sys.meta_path.remove(_guard)

PLAN = Path(__file__).resolve().parents[1] / '.superpowers/sdd/2026-10-30-z1-startup-and-split-credit-plan'

class Scanner(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve()
        self.addCleanup(self.tmp.cleanup)

    def test_discovered_cache_file_deleted_before_typecheck(self):
        # Break caught: checking is_file after an ENOENT discovery race aborts a valid scan.
        target = self.root / 'cache.tmp'
        target.write_bytes(b'12345')
        (self.root / 'keep').write_bytes(b'abc')
        original = os.stat
        removed = []
        def deleting(path, *args, **kwargs):
            if str(path) in (str(target), target.name) and not removed:
                target.unlink()
                removed.append(True)
            return original(path, *args, **kwargs)
        with patch.object(w.os, 'stat', side_effect=deleting):
            self.assertEqual(w.tree_bytes(self.root), 3)
        self.assertEqual(removed, [True])

    def test_regular_bytes_nested_and_unissued_root(self):
        (self.root / 'one').write_bytes(b'123')
        (self.root / 'nested').mkdir()
        (self.root / 'nested' / 'two').write_bytes(b'abcdef')
        self.assertEqual(w.tree_bytes(self.root), 9)
        self.assertEqual(w.tree_bytes(self.root / 'unissued'), 0)

    def test_discovered_directory_removed_before_stat(self):
        target = self.root / 'vanishing'; target.mkdir()
        original = os.stat
        removed = []
        def deleting(path, *args, **kwargs):
            if str(path) in (str(target), target.name) and not removed:
                target.rmdir(); removed.append(True)
            return original(path, *args, **kwargs)
        with patch.object(w.os, 'stat', side_effect=deleting):
            self.assertEqual(w.tree_bytes(self.root), 0)
        self.assertEqual(removed, [True])

    def test_directory_drift_to_regular_file_rejected(self):
        target = self.root / 'drift'; target.mkdir()
        original = os.stat
        changed = []
        def drifting(path, *args, **kwargs):
            if str(path) in (str(target), target.name) and not changed:
                target.rmdir(); target.write_bytes(b'abc'); changed.append(True)
            return original(path, *args, **kwargs)
        with patch.object(w.os, 'stat', side_effect=drifting):
            with self.assertRaisesRegex(ValueError, str(target) + '.*regular'):
                w.tree_bytes(self.root)

    def test_symlink_file_and_directory_and_fifo_rejected_with_path_type(self):
        for kind in ('symlink', 'fifo'):
            with self.subTest(kind=kind):
                target = self.root / kind
                if kind == 'symlink': target.symlink_to(self.root, target_is_directory=True)
                else: os.mkfifo(target)
                try:
                    with self.assertRaisesRegex(ValueError, str(target) + '.*' + kind):
                        w.tree_bytes(self.root)
                finally: target.unlink()
        target = self.root / 'plain'; target.write_bytes(b'a')
        link = self.root / 'file-link'; link.symlink_to(target)
        with self.assertRaisesRegex(ValueError, str(link) + '.*symlink'):
            w.tree_bytes(self.root)

    def test_root_symlink_is_rejected(self):
        link = self.root / 'link'; link.symlink_to(self.root)
        with self.assertRaisesRegex(ValueError, str(link) + '.*symlink'):
            w.tree_bytes(link)

    def test_lstat_permission_error_and_io_error_fail_closed(self):
        target = self.root / 'unreadable'; target.write_bytes(b'abc')
        original = os.stat
        for code in (errno.EACCES, errno.EIO):
            def denying(path, *args, **kwargs):
                if str(path) in (str(target), target.name):
                    raise OSError(code, os.strerror(code), str(target))
                return original(path, *args, **kwargs)
            with self.subTest(errno=code), patch.object(w.os, 'stat', side_effect=denying):
                with self.assertRaisesRegex(ValueError, str(target) + '.*unreadable'):
                    w.tree_bytes(self.root)

    def test_directory_listing_permission_denied_fail_closed(self):
        with patch.object(w.os, 'scandir', side_effect=PermissionError(errno.EACCES, 'denied')):
            with self.assertRaisesRegex(ValueError, str(self.root) + '.*directory'):
                w.tree_bytes(self.root)


    def test_directory_removed_after_snapshot_before_open(self):
        target=self.root/'vanishing'; target.mkdir()
        original=os.open
        def deleting(path,*args,**kwargs):
            if str(path)==target.name:
                target.rmdir()
            return original(path,*args,**kwargs)
        with patch.object(w.os,'open',side_effect=deleting):
            self.assertEqual(w.tree_bytes(self.root),0)

    def test_directory_replaced_by_symlink_before_open_never_traversed(self):
        target=self.root/'drift'; target.mkdir()
        original=os.open
        def swapping(path,*args,**kwargs):
            if str(path)==target.name:
                target.rmdir(); target.symlink_to(self.root)
            return original(path,*args,**kwargs)
        with patch.object(w.os,'open',side_effect=swapping):
            with self.assertRaisesRegex(ValueError,str(target)+'.*symlink'):
                w.tree_bytes(self.root)

    def test_single_nonfollowing_snapshot_for_regular_size(self):
        target=self.root/'cache'; target.write_bytes(b'12345')
        original=os.stat; seen=[]
        def checking(path,*args,**kwargs):
            if str(path)==target.name:
                self.assertIs(kwargs.get('follow_symlinks'),False)
                seen.append(path)
                self.assertEqual(len(seen),1,'multiple entry snapshots could observe conflicting file types')
            return original(path,*args,**kwargs)
        with patch.object(w.os,'stat',side_effect=checking):
            self.assertEqual(w.tree_bytes(self.root),5)
        self.assertEqual(seen,['cache'])

    def test_socket_and_device_types_rejected_from_snapshot(self):
        target=self.root/'special'; target.write_bytes(b'abc')
        original=os.stat
        for mode,label in ((stat.S_IFSOCK,'socket'),(stat.S_IFCHR,'character-device'),(stat.S_IFBLK,'block-device')):
            def special(path,*args,**kwargs):
                result=original(path,*args,**kwargs)
                if str(path)==target.name:
                    values=list(result);values[0]=mode|0o600
                    return os.stat_result(values)
                return result
            with self.subTest(kind=label),patch.object(w.os,'stat',side_effect=special):
                with self.assertRaisesRegex(ValueError,str(target)+'.*'+label):
                    w.tree_bytes(self.root)

class Child:
    def __init__(self, code): self.code = code; self.cleaned = []
    def poll(self): return self.code
    def group_alive(self): return False
    def terminate_group(self): self.cleaned.append('TERM')
    def kill_group(self): self.cleaned.append('KILL')
    def wait(self, timeout=None): self.cleaned.append('REAP'); return self.code

class Runner:
    def __init__(self, codes=(0, 0), during=None): self.calls=[]; self.children=[]; self.codes=codes; self.during=during
    def start(self, command, env, stdout, stderr):
        self.calls.append(command); child=Child(self.codes[len(self.calls)-1]); self.children.append(child)
        if self.during: self.during(command)
        return child

class Release(unittest.TestCase):
    def setUp(self):
        self.guard=ScienceGuard(); sys.meta_path.insert(0, self.guard)
        self.addCleanup(sys.meta_path.remove, self.guard)
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.base=Path(self.tmp.name).resolve(); self.root=self.base/'v2'; self.old=self.base/'v1'
        self.old.mkdir(); self.package_dir=self.base/'preparation016'/'package016'
        for key,value in (('ROOT',str(self.root)),('PRIOR_ROOT',str(self.old)),('PACKAGE_ROOT',str(self.package_dir)),('BATCH_LOG_ROOT',str(self.base/'batchlogs'))):
            p=patch.object(a,key,value,create=True); p.start(); self.addCleanup(p.stop)
        self.metadata=json.loads((PLAN/'REMOTE-METADATA013.json').read_text())
        self.package={}
        for role in a.PACKAGE_ROLES:
            name='__main__.py' if role=='bootstrap' else 'startup.sbatch' if role=='batch' else role+'.py'
            path=self.package_dir/'scripts'/'z1_startup_diagnostic016'/name
            path.parent.mkdir(parents=True,exist_ok=True); path.write_bytes(name.encode())
            self.package[role]=self.ref(path)
        self.bank={}
        for role in a.BANK_ROLES:
            path=self.base/role; path.write_bytes(role.encode()); self.bank[role]=self.ref(path)
        self.bank['bank']['sha256']=a.BANK_SHA
        self.proof_record=dict(schema='z1_startup_pair_audit013', cases=['good-off','good-on'],
            semantics='SOFTWARE_ONLY_NOT_PHYSICAL_QUALIFICATION', result=dict(
                schema='z1_startup_pair_audit013',status='PARITY_PASS',cases=['good-off','good-on'],
                observed_physics_samples=800,physical_scientific_qualification='NOT_ESTABLISHED_BY_FILE_AUDIT'))
        self.proof_path=self.old/'pair-audit-1.json'
        self.proof_path.write_bytes(a.canonical(self.proof_record)+b'\n')
        self.prior=self.ref(self.proof_path)
        self.m=a.build_proposal(self.metadata,self.metadata['checkpoints'],self.package,self.bank,self.prior)

    @staticmethod
    def ref(path): return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),size=path.stat().st_size)
    def approve(self, m=None):
        return dict(schema='z1_startup_approval016',owner='root',scope='startup_failed_pair64',manifest_sha256=a.digest(m or self.m),issued_epoch=100,expires_epoch=10000)
    def facts(self):
        return dict(environ={'SLURM_JOB_ID':'123','SLURM_JOB_NODELIST':'cn0724','SLURMD_NODENAME':'cn0724','SLURM_CPUS_PER_TASK':'2','SLURM_MEM_PER_NODE':'8192','CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2'},hostname='cn0724',affinity={0,1},executable=a.PYTHON,resolved_executable=a.RESOLVED_PYTHON,hash_fn=lambda path:a.PYTHON_SHA)
    def supervise(self, runner, pair=lambda off,on:True):
        with patch.object(a,'verify_inventory',return_value=True):
            return w.supervise(self.m,self.approve(),now=110,quota_free=lambda:10*a.TOTAL_CAP,
                allocation=self.facts(),runner=runner,seal_pair=pair,clock=lambda:0,poll_interval=0,
                parent_identity={'pid':os.getpid(),'startticks':'123'})

    def test_exact_closed_failed_pair_release_and_fresh_authority(self):
        self.assertEqual(self.m['schema'],'z1_startup_release016')
        self.assertEqual([(c['case_id'],c['policy_index'],c['dense'],c['seed']) for c in self.m['cases']],
            [('failed-off',1,False,2026103001),('failed-on',1,True,2026103001)])
        self.assertEqual(self.m['counts'],dict(cases=2,worlds_per_case=32,science_starts=64,policy_calls=20,
            vector_integrations=1600,world_integrations=51200,pd_updates=200,initial_reset_contexts=128,
            discarded_wrapper_contexts=64,explicit_reset_contexts=64,max_native_autoreset_contexts=64,
            extra_forward_calls=0,extra_qualification_contexts=0))
        self.assertEqual(self.m['limits']['allocation_seconds'],900)
        self.assertEqual(self.m['limits']['case_seconds'],300)
        self.assertEqual(self.m['limits']['cleanup_seconds'],30)
        self.assertEqual(self.m['limits']['total_bytes'],2147483648)
        self.assertEqual(self.m['limits']['quota_floor'],1073741824)
        self.assertEqual(len(self.m['policies']),2)
        self.assertFalse(a.validate_release(self.m,110).authorized)
        self.assertTrue(a.validate_release(self.m,110,self.approve()).authorized)
        old=self.approve(); old.update(schema='z1_startup_approval013',scope='startup128')
        with self.assertRaises(ValueError): a.validate_release(self.m,110,old)

    def test_bootstrap_imports_only_fresh_admission_and_worker(self):
        from scripts.z1_startup_diagnostic016 import __main__ as bootstrap
        self.assertIs(bootstrap.admission,a)
        self.assertIs(bootstrap.worker,w)

    def test_expiry_binding_and_prior_evidence_do_not_grant_authority(self):
        self.assertTrue(a.verify_inventory({'prior_good_pair':self.prior}))
        self.assertFalse(a.validate_release(self.m,110).authorized)
        for key,value in (('manifest_sha256','0'*64),('expires_epoch',109),('issued_epoch',111),('owner','other')):
            approval=self.approve();approval[key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):a.validate_release(self.m,110,approval)
        with self.assertRaises(ValueError):
            w.supervise(self.m,None,now=110,quota_free=lambda:10*a.TOTAL_CAP,allocation=self.facts(),runner=Runner())
        self.assertFalse(self.root.exists())

    def test_mutations_old_four_cases_and_old_paths_rejected(self):
        changes=[('schema','z1_startup_release013'),('root',str(self.old)),('retry',True),('requeue',True),('resume',True)]
        for key,value in changes:
            bad=copy.deepcopy(self.m); bad[key]=value
            with self.subTest(key=key),self.assertRaises(ValueError): a.validate_release(bad,110,self.approve())
        for mutate in (
            lambda m:m['cases'].extend(copy.deepcopy(m['cases'])),
            lambda m:m['cases'][0].update(policy_index=0),
            lambda m:m['cases'][0].update(output=str(self.old/'outputs'/'failed-off')),
            lambda m:m['counts'].update(science_starts=128),
            lambda m:m['package_refs']['worker'].update(path=str(self.package_dir/'scripts'/'z1_startup_diagnostic010'/'worker.py')),
            lambda m:m['prior_good_pair'].update(path=str(self.root/'pair-audit-1.json')),
            lambda m:m.pop('prior_good_pair')):
            bad=copy.deepcopy(self.m); mutate(bad)
            with self.assertRaises(ValueError): a.validate_release(bad,110,self.approve())

    def test_prior_inventory_metadata_and_hash_drift(self):
        refs=a.inventory_for(self.m)
        self.assertEqual(refs['prior_good_pair'],self.prior)
        self.assertTrue(a.verify_inventory({'prior_good_pair':self.prior}))
        self.proof_path.write_bytes(self.proof_path.read_bytes().replace(b'PARITY_PASS',b'PARITY_FAIL'))
        with self.assertRaises(ValueError): a.verify_inventory({'prior_good_pair':self.prior})

    def test_wrong_prior_schema_status_cases_samples_rejected_even_with_matching_ref(self):
        for field,value in (('schema','wrong'),('status','FAILED'),('cases',['failed-off','failed-on']),('observed_physics_samples',799),('physical_scientific_qualification','QUALIFIED')):
            bad=copy.deepcopy(self.proof_record); bad['result'][field]=value
            self.proof_path.write_bytes(a.canonical(bad)+b'\n')
            with self.subTest(field=field),self.assertRaises(ValueError):
                a.verify_inventory({'prior_good_pair':self.ref(self.proof_path)})
        bad=copy.deepcopy(self.proof_record); bad['extra']='authority'
        self.proof_path.write_bytes(a.canonical(bad)+b'\n')
        with self.assertRaises(ValueError): a.verify_inventory({'prior_good_pair':self.ref(self.proof_path)})

    def test_source_hash_drift_rejected(self):
        self.assertTrue(a.verify_inventory(self.package))
        Path(self.package['worker']['path']).write_bytes(b'changed')
        with self.assertRaises(ValueError): a.verify_inventory(self.package)

    def test_only_two_exact_child_commands_and_one_failed_pair_seal(self):
        runner=Runner(); pairs=[]
        result=self.supervise(runner,lambda off,on:pairs.append((off,on)) or True)
        self.assertEqual(result['status'],'RAW_REVIEW_REQUIRED')
        self.assertEqual(result['completed'],['failed-off','failed-on'])
        self.assertEqual(len(runner.calls),2)
        for command in runner.calls:
            self.assertEqual(command[:4],[a.PYTHON,'-B','-I','-S'])
            self.assertEqual(command[4],self.package['bootstrap']['path'])
        self.assertEqual(pairs,[(str(self.root/'outputs/failed-off'),str(self.root/'outputs/failed-on'))])
        self.assertFalse((self.root/'claims/good-off.json').exists())
        with self.assertRaises(ValueError): self.supervise(Runner())

    def test_child_failure_no_retry_and_parity_failure_stop(self):
        runner=Runner(codes=(1,0)); result=self.supervise(runner)
        self.assertEqual(result['status'],'FAILED_NO_RETRY'); self.assertEqual(len(runner.calls),1)
        self.assertTrue((self.root/'claims/failed-off.json').exists())
        self.assertFalse((self.root/'claims/failed-on.json').exists())

    def test_parity_failure_is_failed_no_retry(self):
        runner=Runner(); result=self.supervise(runner,lambda off,on:False)
        self.assertEqual(result['status'],'FAILED_NO_RETRY')
        self.assertEqual(len(runner.calls),2)
        self.assertIn('pair parity failed',result['error'])

    def test_caps_unchanged_and_enforced(self):
        self.assertEqual(self.m['limits']['output_bytes'],268435456)
        self.assertEqual(self.m['limits']['private_bytes'],67108864)
        def grow(command):
            intent=json.loads(Path(command[-3]).read_bytes())
            with (Path(intent['case']['private'])/'oversize').open('wb') as stream:stream.truncate(67108865)
        runner=Runner(during=grow); result=self.supervise(runner)
        self.assertEqual(result['status'],'FAILED_NO_RETRY'); self.assertEqual(len(runner.calls),1)
        self.assertIn('private byte limit',result['error'])

if __name__ == '__main__': unittest.main()
