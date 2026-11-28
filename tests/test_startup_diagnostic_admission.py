"""Pure fixtures: no subprocess model, checkpoint or remote execution."""
import copy
import hashlib
import importlib.abc
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0] in {'torch','mujoco','mjlab','src','numpy'}: raise RuntimeError('forbidden '+fullname)
_guard=Guard()
import sys
sys.meta_path.insert(0,_guard)
try:
    from scripts.z1_startup_diagnostic010 import admission as a, worker as w
finally: sys.meta_path.remove(_guard)

PLAN=Path(__file__).resolve().parents[1]/'.superpowers/sdd/2026-10-30-z1-startup-and-split-credit-plan'

class Child:
    def __init__(self,code=0): self.code=code; self.cleaned=[]
    def poll(self): return self.code
    def group_alive(self): return False
    def terminate_group(self): self.cleaned.append('TERM')
    def kill_group(self): self.cleaned.append('KILL')
    def wait(self,timeout=None): self.cleaned.append('REAP'); return self.code
class Runner:
    def __init__(self,codes=(0,0,0,0),during=None): self.calls=[]; self.children=[]; self.codes=codes; self.during=during
    def start(self,command,env,stdout,stderr):
        self.calls.append(command); child=Child(self.codes[len(self.calls)-1]);self.children.append(child)
        if self.during: self.during(command)
        return child

class Processes:
    """Independent synthetic kernel view; no /proc, signals or child processes."""
    parent_pid=100
    def __init__(self,rows):
        self.rows={r['pid']:copy.deepcopy(r) for r in rows};self.sent=[];self.reaped=[];self.closed=[];self.fd=0;self.handles={};self.on_signal=None;self.on_open=None
    def snapshot(self):return copy.deepcopy(self.rows)
    def open_identity(self,identity):
        if self.on_open:self.on_open(identity)
        row=self.rows.get(identity[0])
        if row is None or row['startticks']!=identity[1]:return None
        self.fd+=1;self.handles[self.fd]=identity;return self.fd
    def signal(self,fd,sig):
        ident=self.handles[fd];self.sent.append((ident,sig))
        if self.on_signal:self.on_signal(ident,sig)
    def reap(self,identities,leader_pid):
        for ident in identities:
            row=self.rows.get(ident[0])
            if row and row['startticks']==ident[1] and row['pid']!=leader_pid and row['ppid']==self.parent_pid and row['state']=='Z':
                self.reaped.append(ident);del self.rows[row['pid']]
    def no_children(self):return not any(r['ppid']==self.parent_pid for r in self.rows.values())
    def close(self,fd):self.closed.append(fd)

def process(pid,ppid,*,start=None,pgid=None,sid=None,state='S'):
    return dict(pid=pid,ppid=ppid,startticks=start or pid*10,pgid=pgid or pid,sid=sid or pid,state=state)

class Admission(unittest.TestCase):
    def setUp(self):
        self.guard=Guard();sys.meta_path.insert(0,self.guard)
        self.tmp=tempfile.TemporaryDirectory(); self.base=Path(self.tmp.name).resolve()
        self.root=self.base/'campaign'; self.patch=patch.object(a,'ROOT',str(self.root));self.patch.start()
        self.batch_patch=patch.object(a,'BATCH_LOG_ROOT',str(self.base/'batchlogs'),create=True);self.batch_patch.start()
        self.metadata=json.loads((PLAN/'REMOTE-METADATA013.json').read_text())
        def ref(name):
            p=self.base/name;p.write_bytes(name.encode());return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),size=p.stat().st_size)
        self.package={}
        for k in a.PACKAGE_ROLES:
            name='__main__.py' if k=='bootstrap' else 'startup.sbatch' if k=='batch' else k+'.py'
            path=self.base/'package'/'scripts'/'z1_startup_diagnostic010'/name
            path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(name.encode())
            self.package[k]=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),size=path.stat().st_size)
        self.bank={k:ref(k) for k in a.BANK_ROLES}
        self.bank['bank']['sha256']=a.BANK_SHA
        # Pure manifest checks pin actual bank, inventory fixtures patch only bank content.
        self.m=a.build_proposal(self.metadata,self.metadata['checkpoints'],self.package,self.bank)
    def tearDown(self): self.batch_patch.stop();self.patch.stop();self.tmp.cleanup();sys.meta_path.remove(self.guard)
    def approve(self,m=None):
        m=m or self.m
        return dict(schema='z1_startup_approval013',owner='root',scope='startup128',manifest_sha256=a.digest(m),issued_epoch=100,expires_epoch=10000)
    def test_closed_proposal_authority_and_mutations(self):
        self.assertFalse(a.validate_release(self.m,110).authorized)
        self.assertTrue(a.validate_release(self.m,110,self.approve()).authorized)
        for change in ('seed','case','hash','count','root','status','metadata','flags','limits'):
            m=copy.deepcopy(self.m)
            if change=='seed':m['cases'][0]['seed']=1
            elif change=='case':m['cases'].append(m['cases'][0])
            elif change=='hash':m['policies'][0]['sha256']='0'*64
            elif change=='count':m['counts']['science_starts']=True
            elif change=='root':m['root']+='-old'
            elif change=='status':m['status']='AUTHORIZED'
            elif change=='metadata':m['metadata']['manifest_content']['source_files']['fake']='0'*64
            elif change=='flags':m['retry']=True
            else:m['limits']['case_seconds']=301
            with self.subTest(change=change):
                with self.assertRaises(ValueError):a.validate_release(m,110,self.approve())
        for key,val in (('owner','other'),('manifest_sha256','0'*64),('expires_epoch',109),('issued_epoch',111)):
            ap=self.approve();ap[key]=val
            with self.assertRaises(ValueError):a.validate_release(self.m,110,ap)
    def test_inventory_and_claim_freshness(self):
        a.verify_inventory(self.package)
        bad=copy.deepcopy(self.package);bad['worker']['sha256']='0'*64
        with self.assertRaises(ValueError):a.verify_inventory(bad)
        link=self.base/'link';link.symlink_to(self.package['worker']['path'])
        bad['worker']=dict(self.package['worker'],path=str(link))
        with self.assertRaises(ValueError):a.verify_inventory(bad)
        claim=self.base/'claim';a.claim_once(claim,{'one':1})
        with self.assertRaises(FileExistsError):a.claim_once(claim,{'one':2})
        with self.assertRaises(ValueError):a.assert_fresh_paths([claim])
    def facts(self):
        return dict(environ={'SLURM_JOB_ID':'123','SLURM_JOB_NODELIST':'cn0724','SLURMD_NODENAME':'cn0724','SLURM_CPUS_PER_TASK':'2','SLURM_MEM_PER_NODE':'8192','CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2'},hostname='cn0724',affinity={0,1},executable=a.PYTHON,resolved_executable=a.RESOLVED_PYTHON,hash_fn=lambda path:a.PYTHON_SHA)
    def test_allocation_rejects_drift(self):
        f=self.facts();a.validate_allocation(**f)
        for k,v in (('hostname','cn0725'),('affinity',{0}),('executable','python'),('resolved_executable','/other')):
            bad=dict(f);bad[k]=v
            with self.assertRaises(ValueError):a.validate_allocation(**bad)
        f=self.facts();f['environ']['CUDA_VISIBLE_DEVICES']='0'
        with self.assertRaises(ValueError):a.validate_allocation(**f)
    def supervisor(self,runner=None,pair=None,clock=None,quota=None,started_at=None):
        # Inventory is separately exercised. Large frozen external closure isn't copied locally.
        with patch.object(a,'verify_inventory',return_value=None):
            return w.supervise(self.m,self.approve(),now=110,runner=runner or Runner(),seal_pair=pair or (lambda off,on:True),quota_free=quota or (lambda:10*a.TOTAL_CAP),allocation=self.facts(),clock=clock or (lambda:0),poll_interval=0,started_at=started_at,parent_identity={'pid':__import__('os').getpid(),'startticks':'123'})
    def test_four_separate_commands_and_pair_failstop(self):
        runner=Runner(); result=self.supervisor(runner)
        self.assertEqual(result['status'],'RAW_REVIEW_REQUIRED');self.assertEqual(len(runner.calls),4)
        for c in runner.calls:self.assertEqual(c[:4],[a.PYTHON,'-B','-I','-S'])
        self.assertEqual(len({c[-3] for c in runner.calls}),4)
        self.assertTrue((self.root/'final.json').is_file())
        with self.assertRaises(ValueError):self.supervisor(Runner())
    def test_child_failure_stops_no_retry(self):
        runner=Runner(codes=(1,0,0,0));r=self.supervisor(runner)
        self.assertEqual(r['status'],'FAILED_NO_RETRY');self.assertEqual(len(runner.calls),1)
        self.assertTrue((self.root/'claims'/'good-off.json').exists())
    def test_pair_failure_stops_second_pair(self):
        runner=Runner();r=self.supervisor(runner,pair=lambda off,on:False)
        self.assertEqual(r['status'],'FAILED_NO_RETRY');self.assertEqual(len(runner.calls),2)
    def test_wall_quota_and_signal_cleanup(self):
        class Clock:
            def __init__(self):self.n=-1
            def __call__(self):self.n+=1;return self.n*100
        runner=Runner(codes=(None,));r=self.supervisor(runner,clock=Clock())
        self.assertEqual(r['status'],'FAILED_NO_RETRY');self.assertIn('REAP',runner.children[0].cleaned)
    def test_signal_during_spawn_cleans_owned_group(self):
        import os,signal
        runner=Runner(codes=(None,),during=lambda cmd:os.kill(os.getpid(),signal.SIGTERM))
        result=self.supervisor(runner)
        self.assertEqual(result['status'],'FAILED_NO_RETRY');self.assertEqual(len(runner.calls),1)
        self.assertEqual(runner.children[0].cleaned,['TERM','REAP','KILL'])
        self.assertIn('InterruptedError',result['error'])
    def test_output_private_overflow_stops_after_first_child(self):
        def grow(command):
            intent=json.loads(Path(command[-3]).read_text())
            target=Path(intent['case']['private'])/'oversize'
            with target.open('wb') as stream:stream.truncate(a.LIMITS['private_bytes']+1)
        runner=Runner(during=grow);result=self.supervisor(runner)
        self.assertEqual(result['status'],'FAILED_NO_RETRY');self.assertEqual(len(runner.calls),1)
        self.assertIn('private byte limit',result['error']);self.assertIn('REAP',runner.children[0].cleaned)
    def test_child_claim_replay_rejected_before_runtime_import(self):
        import os,types
        runner=Runner(codes=(1,));self.supervisor(runner)
        path=Path(runner.calls[0][-3]);intent=json.loads(path.read_text());case=intent['case']
        fake=types.ModuleType('scripts.z1_startup_diagnostic010.runtime')
        calls=[]
        def run_case(value):
            calls.append(value['case']['case_id'])
            return dict(status='COMPUTATION_COMPLETE_REVIEW_REQUIRED',case_id=case['case_id'],artifacts={},counts={})
        fake.run_case=run_case
        with patch.object(a,'verify_inventory',return_value=True),patch.object(w.time,'time',return_value=110),patch.object(w,'process_identity',return_value={'pid':os.getpid(),'startticks':'123'}),patch.object(w,'configure_sys_path'),patch.object(sys,'executable',a.PYTHON),patch.object(sys,'argv',runner.calls[0][4:]),patch.dict(os.environ,{'SLURM_JOB_ID':'123'}),patch.dict(sys.modules,{fake.__name__:fake}):
            w.child_main(intent,allocation=self.facts())
            with self.assertRaises(FileExistsError):w.child_main(intent,allocation=self.facts())
        self.assertEqual(calls,['good-off'])

    def test_missing_authority_and_live_quota_loss(self):
        with patch.object(a,'verify_inventory',return_value=True):
            with self.assertRaises(ValueError):
                w.supervise(self.m,None,now=110,quota_free=lambda:10*a.TOTAL_CAP,allocation=self.facts())
        self.assertFalse(self.root.exists())
        calls=[]
        def quota():
            calls.append(1);return 10*a.TOTAL_CAP if len(calls)==1 else 1
        runner=Runner();result=self.supervisor(runner,quota=quota)
        self.assertEqual(result['status'],'FAILED_NO_RETRY');self.assertEqual(runner.calls,[])
    def test_cleanup_escalates_and_reaps(self):
        import subprocess
        class Hanging(Child):
            def wait(self,timeout=None):
                self.cleaned.append('REAP')
                if self.cleaned.count('REAP')==1: raise subprocess.TimeoutExpired('owned',timeout)
                return -9
        c=Hanging(None);w._cleanup(c)
        self.assertEqual(c.cleaned,['TERM','REAP','KILL','REAP'])
    def test_log_bytes_are_case_output_budget(self):
        def grow(command):
            with (self.root/'logs'/'good-off.stdout').open('ab') as stream:
                stream.truncate(a.LIMITS['output_bytes']+1)
        runner=Runner(during=grow);result=self.supervisor(runner)
        self.assertEqual(result['status'],'FAILED_NO_RETRY');self.assertEqual(len(runner.calls),1)
        self.assertIn('output byte limit',result['error'])

    def test_outer_preflight_clock_expired_final_no_child(self):
        runner=Runner();result=self.supervisor(runner,clock=lambda:1801,started_at=0)
        self.assertEqual(result['status'],'FAILED_NO_RETRY');self.assertEqual(runner.calls,[])
        self.assertTrue((self.root/'final.json').is_file())
    def test_private_gpu_cache_keys_and_batch_budget(self):
        seen=[]
        class Capturing(Runner):
            def start(inner,command,env,stdout,stderr):
                for key in ('WARP_CACHE_PATH','CUDA_CACHE_PATH','TORCHINDUCTOR_CACHE_DIR'):
                    self.assertTrue(Path(env[key]).is_relative_to(self.root/'private'));seen.append(key)
                return super().start(command,env,stdout,stderr)
        runner=Capturing()
        with patch.dict(__import__('os').environ,{k:'/outside/cache' for k in ('WARP_CACHE_PATH','CUDA_CACHE_PATH','TORCHINDUCTOR_CACHE_DIR')}):
            result=self.supervisor(runner)
        self.assertEqual(result['status'],'RAW_REVIEW_REQUIRED');self.assertEqual(len(seen),12)
    def test_external_batch_log_overflow_failstop(self):
        logs=Path(a.BATCH_LOG_ROOT);logs.mkdir()
        with (logs/'slurm-123.out').open('wb') as stream:stream.truncate(16*1024**2+1)
        runner=Runner();result=self.supervisor(runner)
        self.assertEqual(result['status'],'FAILED_NO_RETRY');self.assertEqual(runner.calls,[])
        self.assertIn('batch log',result['error'])
    def test_constants_and_proposal_detached(self):
        with self.assertRaises(TypeError):a.COUNTS['science_starts']=999
        with self.assertRaises(TypeError):a.LIMITS['case_seconds']=999
        before=a.digest(self.m);self.metadata['checkpoints'][0]['size']=1
        self.assertEqual(a.digest(self.m),before)

    def test_inventory_timer_and_post_inventory_authority(self):
        import os,signal
        seen=[]
        def verify(refs):seen.append(signal.getitimer(signal.ITIMER_REAL)[0])
        with patch.object(a,'verify_inventory',side_effect=verify):
            result=w.supervise(self.m,self.approve(),now=110,quota_free=lambda:10*a.TOTAL_CAP,allocation=self.facts(),runner=Runner(),seal_pair=lambda off,on:True,clock=lambda:10,started_at=0,parent_identity={'pid':os.getpid(),'startticks':'123'},poll_interval=0)
        self.assertEqual(result['status'],'RAW_REVIEW_REQUIRED');self.assertTrue(0<seen[0]<=300)
        audit=json.loads((self.root/'pair-audit-1.json').read_text())
        self.assertEqual(audit['result']['status'],'SOFTWARE_PAIR_CALLBACK_PASSED')
        self.assertEqual(audit['semantics'],'SOFTWARE_ONLY_NOT_PHYSICAL_QUALIFICATION')
    def test_authority_expires_during_inventory_no_root_claim(self):
        import os
        times=iter((0,0,10001))
        with patch.object(a,'verify_inventory',return_value=True):
            with self.assertRaises(ValueError):
                w.supervise(self.m,self.approve(),now=110,quota_free=lambda:10*a.TOTAL_CAP,allocation=self.facts(),runner=Runner(),clock=lambda:next(times),parent_identity={'pid':os.getpid(),'startticks':'123'})
        self.assertFalse(self.root.exists())
    def test_invalid_outer_started_at_rejected(self):
        for invalid in (True,-1,11,float('nan')):
            with self.subTest(started_at=invalid):
                with self.assertRaises(ValueError):self.supervisor(clock=lambda:10,started_at=invalid)
        self.assertFalse(self.root.exists())

    def test_cleanup_surviving_group_blocks_next_case(self):
        class Surviving(Child):
            def group_alive(self):return True
        ticks=iter((0,1,2))
        with self.assertRaisesRegex(ValueError,'cleanup uncertainty'):
            w._cleanup(Surviving(0),clock=lambda:next(ticks),sleep=lambda duration:None)
        class UncertainRunner(Runner):
            def start(inner,command,env,stdout,stderr):
                inner.calls.append(command);child=Surviving(0);inner.children.append(child);return child
        runner=UncertainRunner()
        with patch.object(w,'_cleanup',side_effect=ValueError('cleanup uncertainty: owned live group')):
            result=self.supervisor(runner)
        self.assertEqual(result['status'],'FAILED_NO_RETRY');self.assertEqual(len(runner.calls),1)
        self.assertIn('cleanup uncertainty',result['error'])

    def test_batch_role_missing_changed_and_external_accounting(self):
        bad=copy.deepcopy(self.m);del bad['package_refs']['batch']
        with self.assertRaises(ValueError):a.validate_release(bad,110)
        bad=copy.deepcopy(self.package);bad['batch']['sha256']='0'*64
        with self.assertRaises(ValueError):a.verify_inventory(bad)
        logs=Path(a.BATCH_LOG_ROOT);logs.mkdir()
        size=8*1024**2
        with (logs/'slurm-123.err').open('wb') as stream:stream.truncate(size)
        self.assertEqual(w._budget(self.root,None,self.m,lambda:10*a.TOTAL_CAP,'123'),size)
    def test_child_authority_expires_during_inventory_before_marker(self):
        import os
        runner=Runner(codes=(1,));self.supervisor(runner)
        intent=json.loads(Path(runner.calls[0][-3]).read_text());case=intent['case']
        with patch.object(a,'verify_inventory',return_value=True),patch.object(w.time,'time',side_effect=(110,10001)),patch.object(w,'process_identity',return_value={'pid':os.getpid(),'startticks':'123'}),patch.object(sys,'executable',a.PYTHON),patch.object(sys,'argv',runner.calls[0][4:]),patch.dict(os.environ,{'SLURM_JOB_ID':'123'}):
            with self.assertRaises(ValueError):w.child_main(intent,allocation=self.facts())
        self.assertFalse(Path(case['claim']).with_suffix('.child.json').exists())

    def test_owned_tree_tracks_changed_group_and_session(self):
        import signal
        api=Processes([process(200,100),process(201,200,pgid=201,sid=200),process(202,201,pgid=202,sid=202)])
        tree=w.OwnedTree(api,200);tree.signal_all(signal.SIGTERM)
        self.assertEqual({ident[0] for ident,sig in api.sent},{200,201,202})
        self.assertTrue(all(sig==signal.SIGTERM for ident,sig in api.sent))
    def test_owned_tree_doublefork_adoption_reap_and_new_fork(self):
        import signal
        api=Processes([process(200,100),process(201,200)])
        tree=w.OwnedTree(api,200);tree.refresh()
        # The leader and intermediate process exit. Doubleforked setsid child
        # is adopted directly by subreaper, irrespective of former session.
        del api.rows[200];del api.rows[201]
        api.rows[202]=process(202,100,sid=202)
        def kill(ident,sig):
            if sig!=signal.SIGKILL:return
            row=api.rows.get(ident[0])
            if row:row['state']='Z';row['ppid']=100
            if ident[0]==202:api.rows[203]=process(203,100,sid=203)
        api.on_signal=kill;tree.signal_all(signal.SIGKILL)
        self.assertTrue(tree.pending())
        tree.signal_all(signal.SIGKILL);self.assertFalse(tree.pending())
        self.assertEqual(set(api.reaped),{(202,2020),(203,2030)})
        tree.close();self.assertTrue(api.closed)
    def test_owned_tree_pid_reuse_never_signals_replacement(self):
        import signal
        api=Processes([process(200,100),process(201,200)])
        def reuse(identity):
            if identity[0]==201:api.rows[201]=process(201,999,start=99999)
        api.on_open=reuse;tree=w.OwnedTree(api,200);tree.signal_all(signal.SIGKILL)
        self.assertNotIn((201,99999),[ident for ident,sig in api.sent])
        self.assertNotIn((201,2010),[ident for ident,sig in api.sent])
        del api.rows[200]
        self.assertFalse(tree.pending())
    def test_owned_tree_no_children_proof_and_snapshot_failure(self):
        api=Processes([]);tree=w.OwnedTree(api,200)
        api.no_children=lambda:False
        self.assertTrue(tree.pending())
        api.snapshot=lambda: (_ for _ in ()).throw(PermissionError('hidden proc'))
        with self.assertRaisesRegex(ValueError,'ownership uncertainty'):tree.refresh()

    def test_owned_tree_pinned_pidfd_survives_numeric_reuse(self):
        import signal
        api=Processes([process(200,100),process(201,200)])
        tree=w.OwnedTree(api,200);tree.refresh()
        api.rows[201]=process(201,999,start=77777)
        tree.signal_all(signal.SIGKILL)
        self.assertIn(((201,2010),signal.SIGKILL),api.sent)
        self.assertNotIn(((201,77777),signal.SIGKILL),api.sent)
    def test_linux_backend_requires_empty_direct_children(self):
        backend=w._LinuxProcesses()
        backend.parent_pid=100
        backend.snapshot=lambda:{200:process(200,100,state='Z')}
        with self.assertRaisesRegex(ValueError,'pre-existing direct children'):backend.require_empty()
    def test_owned_tree_cleanup_reaps_adopted_zombies(self):
        import signal
        api=Processes([process(200,100),process(201,200)])
        tree=w.OwnedTree(api,200)
        class OwnedChild(Child):
            def terminate_group(inner):tree.signal_all(signal.SIGTERM)
            def kill_group(inner):tree.signal_all(signal.SIGKILL)
            def group_alive(inner):return tree.pending()
            def close_ownership(inner):tree.close()
            def wait(inner,timeout=None):
                api.rows.pop(200,None)
                for row in api.rows.values():row['ppid']=100
                return 0
        def kill(identity,sig):
            row=api.rows.get(identity[0])
            if row and sig==signal.SIGKILL:
                row['state']='Z'
                if identity[0]==201:api.rows[202]=process(202,100,sid=202)
        api.on_signal=kill
        w._cleanup(OwnedChild())
        self.assertEqual(api.reaped,[(201,2010),(202,2020)])
        self.assertTrue(api.no_children());self.assertTrue(api.closed)

    def test_late_adoption_between_snapshot_and_waitid_not_clearance(self):
        import signal
        api=Processes([]);tree=w.OwnedTree(api,200)
        def late_fork():
            api.rows[202]=process(202,100,sid=202)
            api.no_children=lambda:not api.rows
            return False  # waitid returns None: running child, not ECHILD
        api.no_children=late_fork
        self.assertTrue(tree.pending())
        def kill(identity,sig):
            if sig==signal.SIGKILL:api.rows[identity[0]]['state']='Z'
        api.on_signal=kill;tree.signal_all(signal.SIGKILL)
        self.assertFalse(tree.pending());self.assertEqual(api.reaped,[(202,2020)])
    def test_waitid_none_is_pending_only_echild_is_empty(self):
        backend=w._LinuxProcesses()
        with patch.object(w.os,'waitid',return_value=None,create=True),patch.multiple(w.os,P_ALL=0,WEXITED=4,WNOHANG=1,WNOWAIT=16777216,create=True):
            self.assertFalse(backend.no_children())
        with patch.object(w.os,'waitid',side_effect=ChildProcessError(),create=True),patch.multiple(w.os,P_ALL=0,WEXITED=4,WNOHANG=1,WNOWAIT=16777216,create=True):
            self.assertTrue(backend.no_children())
    def test_pinned_identities_still_signaled_when_snapshot_uncertain(self):
        import signal
        api=Processes([process(200,100),process(201,200)]);tree=w.OwnedTree(api,200);tree.refresh()
        api.snapshot=lambda: (_ for _ in ()).throw(PermissionError('uncertain'))
        with self.assertRaisesRegex(ValueError,'ownership uncertainty'):tree.signal_all(signal.SIGKILL)
        self.assertEqual({identity[0] for identity,sig in api.sent},{200,201})

    def test_uncertain_term_still_kills_and_reaps_no_success(self):
        class Uncertain(Child):
            def terminate_group(inner):
                inner.cleaned.append('TERM');raise ValueError('uncertain snapshot')
        c=Uncertain()
        with self.assertRaisesRegex(ValueError,'cleanup uncertainty'):w._cleanup(c)
        self.assertEqual(c.cleaned,['TERM','REAP','KILL'])

    def test_rooted_proc_bfs_all_threads_never_reads_foreign_pid(self):
        import io
        backend=w._LinuxProcesses();backend.parent_pid=100
        rows={100:process(100,1),200:process(200,100),201:process(201,200),202:process(202,100)}
        visited=[]
        def row(pid):
            visited.append(pid)
            if pid==1:raise PermissionError('foreign PID1 denied')
            if pid not in rows:raise FileNotFoundError(pid)
            return copy.deepcopy(rows[pid])
        class ProcPath:
            def __init__(inner,path):inner.path=str(path);inner.name=inner.path.rsplit('/',1)[-1]
            def __truediv__(inner,value):return ProcPath(inner.path+'/'+str(value))
            def iterdir(inner):
                tasks={'/proc/100/task':['100','101'],'/proc/200/task':['200'],'/proc/201/task':['201'],'/proc/202/task':['202']}
                if inner.path not in tasks:raise AssertionError('unexpected traversal '+inner.path)
                return iter(ProcPath(inner.path+'/'+tid) for tid in tasks[inner.path])
            def open(inner,*args,**kwargs):
                contents={'/proc/100/task/100/children':'','/proc/100/task/101/children':'200 202','/proc/200/task/200/children':'201 299','/proc/201/task/201/children':'','/proc/202/task/202/children':''}
                return io.StringIO(contents[inner.path])
            def stat(inner):return object()
        with patch.object(w,'Path',ProcPath),patch.object(backend,'_row',side_effect=row):
            captured=backend.snapshot()
        self.assertEqual(set(captured),{100,200,201,202})
        self.assertNotIn(1,visited);self.assertIn(299,visited) # exited child is omitted
    def test_rooted_proc_required_children_permission_and_missing_api_fail(self):
        backend=w._LinuxProcesses();backend.parent_pid=100
        class ProcPath:
            def __init__(inner,path):inner.path=str(path);inner.name=inner.path.rsplit('/',1)[-1]
            def __truediv__(inner,value):return ProcPath(inner.path+'/'+str(value))
            def iterdir(inner):return iter([ProcPath('/proc/100/task/100')])
            def open(inner,*args,**kwargs):raise PermissionError('owned children denied')
            def stat(inner):return object()
        with patch.object(w,'Path',ProcPath),patch.object(backend,'_row',return_value=process(100,1)):
            with self.assertRaises(PermissionError):backend.snapshot()
            with patch.object(ProcPath,'open',side_effect=FileNotFoundError('no children API')):
                with self.assertRaisesRegex(ValueError,'children API'):backend.snapshot()
    def test_rooted_snapshot_transient_exit_and_late_adoption_pending(self):
        api=Processes([process(200,100)]);tree=w.OwnedTree(api,200);tree.refresh()
        api.rows.pop(200);api.rows[202]=process(202,100,sid=202)
        self.assertTrue(tree.pending())
        self.assertIn((202,2020),tree.identities)

    def test_rooted_proc_pid_reuse_during_walk_fails_before_foreign_child(self):
        backend=w._LinuxProcesses();backend.parent_pid=100
        calls=[]
        def row(pid):
            calls.append(pid)
            if pid==100:return process(100,1)
            if pid==200:return process(200,100,start=2000 if calls.count(200)==1 else 9999)
            raise AssertionError('foreign reused-PID child must never be visited')
        with patch.object(backend,'_row',side_effect=row),patch.object(backend,'_children',side_effect=lambda pid:{200} if pid==100 else {300}):
            with self.assertRaisesRegex(ValueError,'identity changed'):backend.snapshot()
        self.assertNotIn(300,calls)

    def test_preflight_quota_no_claim(self):
        with self.assertRaises(ValueError):self.supervisor(quota=lambda:1)
        self.assertFalse(self.root.exists())

if __name__=='__main__':unittest.main()
