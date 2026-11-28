"""Pure file/kernel fixtures: never import scientific runtime or load models."""
import importlib
import os
from pathlib import Path
import sys
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))

def build_release(files):
    from z1_thirty_recovery_evaluation024.release import build_release as build,RECOVERY_ROOT
    return build(files,dict(path=RECOVERY_ROOT+'/release.json',size=1,sha256='b'*64),
                 {'worker.py':'c'*64},dict(path=RECOVERY_ROOT+'/grant.json',size=1,sha256='d'*64))





JOBS=[str(50000000+i) for i in range(9)]

def terminal_snapshot(jobs):
    from z1_thirty_recovery_evaluation024 import operations as op
    return dict(schema='z1_recovery_terminal_jobs024',executable=op.SACCT,version=op.SACCT_VERSION,
                producer_jobs=jobs,observed_epoch=1,rows={j:{'state':'COMPLETED','exit_code':'0:0'} for j in jobs})

@pytest.fixture(autouse=True)
def fixture_external_counter(monkeypatch):
    from z1_thirty_recovery_evaluation024 import operations as op
    monkeypatch.setattr(op,'external_bytes',lambda:1536*1024**2)


def test_binder_without_separate_authority_refuses_without_writes(tmp_path):
    op = importlib.import_module('z1_thirty_recovery_evaluation024.operations')
    # New closed mixed constructor is exercised by the helper below.
    release = build_release({'operations.py':'a'*64})
    before = sorted(tmp_path.rglob('*'))
    with pytest.raises(ValueError, match='grant'):
        op.bind_completed(release, {}, now=10, quota_free=lambda: 10**20)
    assert sorted(tmp_path.rglob('*')) == before


def test_exclusive_claim_is_consumed_even_when_fsync_fails(tmp_path, monkeypatch):
    from z1_thirty_recovery_evaluation024 import operations as op
    claim = tmp_path/'claim.json'
    monkeypatch.setattr(os, 'fsync', lambda fd: (_ for _ in ()).throw(OSError('fixture fsync')))
    with pytest.raises(OSError, match='fsync'):
        op.consume_claim(claim, {'scope':'fixture'})
    assert claim.exists()
    with pytest.raises(FileExistsError):
        op.consume_claim(claim, {'scope':'fixture'})


def test_budget_counts_tmp_all_cases_and_floor_once(tmp_path):
    from z1_thirty_recovery_evaluation024 import operations as op
    from z1_thirty_recovery_evaluation024.release import LIMITS
    root = tmp_path
    (root/'private'/'eval-059'/'tmp').mkdir(parents=True)
    (root/'private'/'eval-059'/'tmp'/'scratch').write_bytes(b'x'*123)
    release = {'root':str(root),'limits':LIMITS}
    scan = lambda path: sum(p.stat().st_size for p in Path(path).rglob('*') if p.is_file())
    required = 3*1024**3 + 3096*1024**2 - 123 + 101
    assert op.check_budget(release, quota_free=lambda:required, scan=scan, other_reserve=101) == 123
    with pytest.raises(ValueError, match='quota'):
        op.check_budget(release, quota_free=lambda:required-1, scan=scan, other_reserve=101)
    (root/'private'/'eval-059'/'tmp'/'scratch').write_bytes(b'x'*(32*1024**2+1))
    with pytest.raises(ValueError, match='private'):
        op.check_budget(release, quota_free=lambda:10**20, scan=scan)


def test_wrong_parent_cpu_array_or_argv_refuses():
    from z1_thirty_recovery_evaluation024 import operations as op
    # New closed mixed constructor is exercised by the helper below.
    release=build_release({'operations.py':'a'*64})
    env=dict(SLURM_CPUS_PER_TASK='2',SLURM_MEM_PER_NODE='8192',CUDA_VISIBLE_DEVICES='',
             OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',
             SLURM_JOB_ID='123',SLURM_ARRAY_JOB_ID='122',SLURM_ARRAY_TASK_ID='1')
    op.validate_parent_invocation(release,1,argv=op.parent_command(release,1),environment=env,hostname='cn0123',affinity={2,3})
    for change in ({'SLURM_ARRAY_TASK_ID':'2'},{'CUDA_VISIBLE_DEVICES':'0'},{'SLURM_CPUS_PER_TASK':'4'}):
        with pytest.raises(ValueError):
            op.validate_parent_invocation(release,1,argv=op.parent_command(release,1),environment=env|change,hostname='cn0123',affinity={2,3})
    with pytest.raises(ValueError,match='argv'):
        op.validate_parent_invocation(release,1,argv=op.parent_command(release,1)+['--unsafe'],environment=env,hostname='cn0123',affinity={2,3})


def test_canary_cannot_be_bypassed_by_a_status_string(tmp_path):
    from z1_thirty_recovery_evaluation024 import operations as op
    release={'root':str(tmp_path)}
    path=tmp_path/'outputs'/'eval-000'
    path.mkdir(parents=True)
    (path/'final.json').write_text('{"status":"PASS"}')
    with pytest.raises(ValueError):
        op.verify_canary(release, {}, {})


def _finalized_fixture(tmp_path, monkeypatch):
    from z1_thirty_recovery_evaluation024 import operations as op, measurement
    from z1_thirty_recovery_evaluation024.files import digest, reference, write_once, sha_file
    root=tmp_path.resolve(); output=root/'outputs'/'eval-000'; output.mkdir(parents=True)
    (root/'intents').mkdir(); (root/'claims').mkdir()
    release={'root':str(root)}; grant={'fixture':'grant'}; resolved={'cases':[{'fixture':'binding'}]}
    write_once(root/'resolved.json',resolved)
    intent={'index':0,'binding':resolved['cases'][0],'output':str(output)}
    write_once(root/'intents'/'eval-000.json',intent)
    (output/'science.json').write_bytes(b'{"complete":true}')
    (output/'stderr.log').write_bytes(b'')
    inventory,total=measurement.raw_inventory(output)
    stable=dict(status='PASS_FILE_AUDIT_ONLY',index=0,attempts=32,measurement={'all32':32},lineage='bound')
    write_once(output/'file-audit.json',dict(stable,raw_files=inventory,raw_bytes_before_audit=total))
    final=dict(status='PASS',index=0,release_sha256=digest(release),grant_sha256=digest(grant),
               resolved_sha256=sha_file(root/'resolved.json'),intent=reference(root/'intents'/'eval-000.json'),
               audit=reference(output/'file-audit.json'))
    write_once(output/'final.json',final)
    inventory,total=measurement.raw_inventory(output)
    write_once(output/'terminal-guard.json',dict(schema='z1_thirty_evaluation_terminal_guard023',
        status='PASS_POSTWRITE_GUARD',index=0,release_sha256=digest(release),final=reference(output/'final.json'),
        raw_files=inventory,raw_bytes_before_guard=total))
    def audit(intent,path):
        inventory,total=measurement.raw_inventory(path)
        return dict(stable,raw_files=inventory,raw_bytes_before_audit=total)
    monkeypatch.setattr(measurement,'audit_case',audit)
    return op,release,grant,resolved,output


def test_finalized_canary_replays_without_self_inventory_failure_and_rejects_unknown_file(tmp_path,monkeypatch):
    op,release,grant,resolved,output=_finalized_fixture(tmp_path,monkeypatch)
    assert op.verify_canary(release,grant,resolved)['status']=='PASS'
    (output/'unreported.tmp').write_bytes(b'late')
    with pytest.raises(ValueError,match='inventory'):
        op.verify_canary(release,grant,resolved)


def test_finalized_canary_rejects_changed_measured_bytes(tmp_path,monkeypatch):
    op,release,grant,resolved,output=_finalized_fixture(tmp_path,monkeypatch)
    (output/'science.json').write_bytes(b'{"complete":false}')
    with pytest.raises(ValueError,match='inventory'):
        op.verify_canary(release,grant,resolved)


def test_empty_and_failed_closure_preserves_60_outcomes_1920_scope(tmp_path,monkeypatch):
    from z1_thirty_recovery_evaluation024 import operations as op
    from z1_thirty_recovery_evaluation024.files import digest, write_once
    release={'root':str(tmp_path)}; grant={'release_sha256':digest(release)}
    monkeypatch.setattr(op.a,'validate_release',lambda value:value)
    monkeypatch.setattr(op.producer,'verify_package',lambda value:None)
    (tmp_path/'claims').mkdir();write_once(tmp_path/'claims'/'eval-059.json',{'fixture':'consumed'})
    report=op.close_scope(release,grant,audit_case=lambda *args:pytest.fail('no complete evidence'))
    assert report['case_count']==60 and report['nominal_bank_starts']==1920
    assert report['outcome_counts']=={'HOLD_UNCLAIMED':59,'INCOMPLETE_CONSUMED_NO_RETRY':1}
    assert report['passed_cases']==0 and report['automatic_retry'] is False


def test_cache_routing_is_private_and_preserves_home(tmp_path):
    from z1_thirty_recovery_evaluation024 import operations as op
    environ={'HOME':'/fixture/original','PYTHONPATH':'ambient','LD_PRELOAD':'ambient'}
    env=op.private_environment(tmp_path/'fresh',environ)
    op.verify_private(tmp_path/'fresh',env)
    assert env['HOME']=='/fixture/original' and 'PYTHONPATH' not in env and 'LD_PRELOAD' not in env
    assert env['TMPDIR']==str(tmp_path/'fresh'/'tmp')
    with pytest.raises(ValueError,match='consumed'):
        op.private_environment(tmp_path/'fresh',environ)


def test_quota_uses_user_ceph_xattrs_and_exact_100gib(monkeypatch):
    from z1_thirty_recovery_evaluation024 import operations as op
    values={'ceph.quota.max_bytes':str(100*1024**3).encode(),'ceph.dir.rbytes':str(77*1024**3).encode()}
    monkeypatch.setattr(os,'getxattr',lambda root,key:values[key],raising=False)
    assert op.actual_quota_free()==23*1024**3
    values['ceph.quota.max_bytes']=b'999'
    with pytest.raises(ValueError,match='quota'):
        op.actual_quota_free()


def test_claimed_intent_write_failure_stays_consumed(tmp_path,monkeypatch):
    from z1_thirty_recovery_evaluation024 import operations as op
    paths={'claim':tmp_path/'claim.json','intent':tmp_path/'intent.json'}
    monkeypatch.setattr(op,'_write_intent',lambda *args:(_ for _ in ()).throw(OSError('intent fixture')))
    with pytest.raises(OSError) as caught:
        op._claim_intent(paths,{}, {'fixture':'claim'})
    assert caught.value.claim_consumed is True and paths['claim'].exists()


def _kernel_processes():
    """Extract reviewed pure lifecycle code, without importing old scientific roots."""
    import ast
    import signal
    import subprocess
    import time
    import types
    source=SCRIPTS/'z1_timing_noise020'/'processes.py'
    tree=ast.parse(source.read_text())
    chosen=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in ('OwnedTree','_cleanup')]
    def need(value,message):
        if not value:raise ValueError(message)
    namespace={'signal':signal,'subprocess':subprocess,'time':time,'a':types.SimpleNamespace(need=need)}
    exec(compile(ast.Module(body=chosen,type_ignores=[]),str(source),'exec'),namespace)
    return namespace


def test_owned_tree_tracks_session_escaped_descendant_and_reaps_after_leader_exit():
    import signal
    import types
    code=_kernel_processes()
    class Kernel:
        parent_pid=10
        def __init__(self):
            self.rows={20:dict(pid=20,ppid=10,pgid=20,sid=20,state='Z',startticks=100),
                       21:dict(pid=21,ppid=20,pgid=777,sid=777,state='S',startticks=101)}
            self.signaled=[];self.closed=[]
        def snapshot(self):return self.rows
        def open_identity(self,identity):return identity
        def signal(self,fd,sig):
            self.signaled.append((fd,sig))
            if sig==signal.SIGKILL:self.rows={}
        def reap(self,identities,leader):pass
        def no_children(self):return not self.rows
        def close(self,fd):self.closed.append(fd)
    kernel=Kernel(); owned=code['OwnedTree'](kernel,20)
    child=types.SimpleNamespace(terminate_group=lambda:owned.signal_all(signal.SIGTERM),
        kill_group=lambda:owned.signal_all(signal.SIGKILL),wait=lambda timeout:0,
        group_alive=owned.pending,close_ownership=owned.close)
    code['_cleanup'](child)
    assert ((21,101),signal.SIGKILL) in kernel.signaled
    assert set(kernel.closed)=={(20,100),(21,101)} and kernel.no_children()


def test_cleanup_uncertain_scan_never_reports_success():
    import types
    code=_kernel_processes(); calls=[]
    child=types.SimpleNamespace(terminate_group=lambda:calls.append('term'),kill_group=lambda:calls.append('kill'),
        wait=lambda timeout:0,group_alive=lambda:(_ for _ in ()).throw(PermissionError('fixture scanner')))
    with pytest.raises(ValueError,match='uncertainty'):
        code['_cleanup'](child)
    assert calls==['term','kill']


def test_batch_templates_keep_one_cpu_finite_array_and_portable_environment():
    import re
    package=SCRIPTS/'z1_thirty_recovery_evaluation024'
    for name in ('binder','canary','evaluation','closure'):
        body=(package/(name+'.sbatch')).read_text()
        directives=dict(re.findall(r'^#SBATCH --([^=\s]+)=([^\n]+)',body,re.M))
        assert directives['account']=='d2026d06-166-users' and directives['partition']=='cpu'
        assert directives['cpus-per-task']=='2' and directives['mem']=='8192M'
        assert '#SBATCH --no-requeue' in body and directives['input']=='/dev/null'
        assert 'srun --cpu-bind=threads' in body and 'GIT_PYTHON_REFRESH=quiet' in body and 'umask 077' in body
        assert 'sbatch ' not in body and '--nodelist' not in body and '--gres' not in body
    assert '--array=1-59%7' in (package/'evaluation.sbatch').read_text()
    assert 'case --index 0' in (package/'canary.sbatch').read_text()


@pytest.fixture
def supervisor_fixture(tmp_path,monkeypatch):
    """In-memory owned child with real bounded pipes; no process/model/physics."""
    import threading
    import time
    import types
    from z1_thirty_recovery_evaluation024 import operations as op, measurement
    from z1_thirty_recovery_evaluation024.files import reference, write_once, digest
    from z1_thirty_recovery_evaluation024.release import LIMITS
    root=tmp_path.resolve()
    for folder in ('claims','intents','outputs','private'):(root/folder).mkdir()
    release=dict(root=str(root),package_root=str(root/'package'),limits=LIMITS)
    grant=dict(expires_epoch=time.time()+36000)
    resolved={'cases':[{'fixture':True}]}
    write_once(root/'resolved.json',resolved); resolved_ref=reference(root/'resolved.json')
    write_once(root/'bind-complete.json',dict(outstanding_other_reserve=0))
    def validate(release,grant,*,now):op.need(now<grant['expires_epoch'],'expired grant fixture')
    monkeypatch.setattr(op.a,'validate_grant',validate)
    monkeypatch.setattr(op,'validate_parent_invocation',lambda *args,**kwargs:None)
    monkeypatch.setattr(op,'verify_inputs',lambda *args,**kwargs:dict(source_root=str(root)))
    monkeypatch.setattr(op,'read_binding',lambda *args:(resolved,resolved_ref))
    monkeypatch.setattr(op,'validate_resolved',lambda *args:resolved)
    monkeypatch.setattr(op,'process_identity',lambda pid:dict(pid=pid,startticks='100'))
    monkeypatch.setattr(op,'process_argv',lambda pid:op.parent_command(release,0))
    monkeypatch.setattr(os,'sched_getaffinity',lambda pid:{1,2},raising=False)
    def build(release,grant,resolved,resolved_ref,*,index,parent,slurm,now,nonce):
        return dict(release=release,index=index,nonce=nonce),dict(fixture='claim')
    monkeypatch.setattr(op,'build_intent',build)
    def scan(path):
        p=Path(path)
        return sum(q.stat().st_size for q in p.rglob('*') if q.is_file()) if p.exists() else 0
    state=types.SimpleNamespace(mode='success',started=0,cleaned=0,stop=threading.Event(),done=False,exit_code=0,grant=grant)
    class Child:
        def __init__(self):
            streams=[];writers=[]
            for name in ('stdout','stderr'):
                r,w=os.pipe();os.set_blocking(w,False)
                streams.append(os.fdopen(r,'rb',buffering=0));writers.append(w)
            self.p=types.SimpleNamespace(stdout=streams[0],stderr=streams[1])
            def writer():
                try:
                    remaining=(1024**2+32768) if state.mode=='logcap' else 5
                    while remaining and not state.stop.is_set():
                        try:remaining-=os.write(writers[0],b'x'*min(4096,remaining))
                        except BlockingIOError:time.sleep(.001)
                    if state.mode=='stall':
                        while not state.stop.is_set():time.sleep(.001)
                    if state.mode=='expiry':state.grant['expires_epoch']=time.time()-1
                    if state.mode=='signal':
                        import signal
                        os.kill(os.getpid(),signal.SIGTERM)
                    if state.mode=='rawburst':
                        (root/'outputs'/'eval-000'/'burst.tmp').write_bytes(b'x'*(16*1024**2+1))
                    if state.mode=='privateburst':
                        (root/'private'/'eval-000'/'tmp'/'burst.tmp').write_bytes(b'x'*(32*1024**2+1))
                finally:
                    for fd in writers:os.close(fd)
                    state.done=True
            self.thread=threading.Thread(target=writer);self.thread.start()
        def poll(self):return state.exit_code if state.done else None
    class Runner:
        def start(self,command,env,stdout,stderr):
            state.started+=1
            write_once(root/'outputs'/'eval-000'/'child-result.json',dict(status='RAW_REVIEW_REQUIRED',attempts=32))
            return Child()
    def cleanup(child):
        state.cleaned+=1;state.stop.set();child.thread.join(2)
        if state.mode=='cleanupfail':raise ValueError('cleanup uncertainty fixture')
    processes=types.SimpleNamespace(__file__=str(root/'scripts'/'z1_timing_noise020'/'processes.py'),tree_bytes=scan,_cleanup=cleanup)
    compiler=types.SimpleNamespace(verify_receipt=lambda *args:None)
    original_import=op.importlib.import_module
    monkeypatch.setattr(op.importlib,'import_module',lambda name,*args:processes if name=='scripts.z1_timing_noise020.processes' else compiler if name=='scripts.z1_timing_noise020.compiler' else original_import(name,*args))
    def audit(intent,path):
        inventory,total=measurement.raw_inventory(path)
        return dict(status='PASS_FILE_AUDIT_ONLY',index=0,attempts=31 if state.mode=='badaudit' else 32,measurement={'fixture':True},
                    raw_files=inventory,raw_bytes_before_audit=total)
    monkeypatch.setattr(measurement,'audit_case',audit)
    def run(quota_free=lambda:10**20,**kwargs):
        return op.supervise_case(release,grant,0,quota_free=quota_free,runner=Runner(),poll_interval=.001,**kwargs)
    return state,run,root


def test_supervisor_success_requires_cleanup_fileaudit_and_durable_postwrite_guard(supervisor_fixture):
    state,run,root=supervisor_fixture
    result=run()
    assert result['status']=='PASS' and result['attempts']==32
    assert state.started==1 and state.cleaned==1
    assert (root/'outputs'/'eval-000'/'terminal-guard.json').is_file()
    assert (root/'outputs'/'eval-000'/'stderr.log').read_bytes()==b''
    refused=run()
    assert refused['status']=='ADMISSION_REFUSED' and state.started==1


@pytest.mark.parametrize('mode',['logcap','rawburst','privateburst','signal','cleanupfail'])
def test_supervisor_cap_signal_or_cleanup_failure_preserves_no_retry(supervisor_fixture,mode):
    state,run,root=supervisor_fixture;state.mode=mode
    result=run()
    assert result['status']=='FAILED_NO_RETRY' and result['retry'] is False
    assert state.started==1 and state.cleaned>=1
    assert (root/'claims'/'eval-000.json').exists()
    assert not (root/'outputs'/'eval-000'/'terminal-guard.json').exists()
    assert run()['status']=='ADMISSION_REFUSED' and state.started==1


def test_supervisor_late_terminal_quota_failure_cannot_leave_usable_pass(supervisor_fixture):
    state,run,root=supervisor_fixture
    def quota():return 0 if (root/'outputs'/'eval-000'/'final.json').exists() else 10**20
    result=run(quota_free=quota)
    assert result['status']=='FAILED_NO_RETRY'
    assert (root/'claims'/'eval-000.terminal-rejected.json').exists()
    assert not (root/'outputs'/'eval-000'/'terminal-guard.json').exists()


def test_supervisor_expired_preflight_creates_no_claim_or_output(supervisor_fixture):
    state,run,root=supervisor_fixture
    before=set(root.rglob('*'))
    result=run(wall_clock=lambda:10**20)
    assert result['status']=='ADMISSION_REFUSED' and state.started==0
    assert set(root.rglob('*'))==before


@pytest.mark.parametrize('mode',['expiry','badaudit'])
def test_supervisor_expiry_or_incomplete_measurement_is_not_pass(supervisor_fixture,mode):
    state,run,root=supervisor_fixture;state.mode=mode
    result=run()
    assert result['status']=='FAILED_NO_RETRY' and state.started==1 and state.cleaned>=1
    assert not (root/'outputs'/'eval-000'/'terminal-guard.json').exists()


def test_supervisor_total_elapsed_timeout_kills_owned_child(supervisor_fixture):
    state,run,root=supervisor_fixture;state.mode='stall'
    ticks=iter(range(0,100000,1000))
    result=run(clock=lambda:next(ticks))
    assert result['status']=='FAILED_NO_RETRY' and 'elapsed deadline' in result['error']
    assert state.cleaned==1 and state.stop.is_set()


def test_supervisor_nonzero_child_exit_is_not_fileaudit_pass(supervisor_fixture):
    state,run,root=supervisor_fixture;state.exit_code=7
    result=run()
    assert result['status']=='FAILED_NO_RETRY' and 'nonzero' in result['error']
    assert not (root/'outputs'/'eval-000'/'file-audit.json').exists()


def test_postclaim_terminal_durability_failure_remains_consumed_failure(supervisor_fixture,monkeypatch):
    from z1_thirty_recovery_evaluation024 import operations as op
    state,run,root=supervisor_fixture
    original=op.write_once
    def broken_terminal(path,value,**kwargs):
        if Path(path).name=='final.json':raise OSError('terminal durability fixture')
        return original(path,value,**kwargs)
    monkeypatch.setattr(op,'write_once',broken_terminal)
    with pytest.raises(op.ConsumedCaseFailure) as caught:
        run()
    assert caught.value.claim_consumed is True and state.started==1
    assert (root/'claims'/'eval-000.json').is_file()


def test_child_wrong_parent_or_argv_refuses_before_any_child_marker(tmp_path,monkeypatch):
    import time
    from z1_thirty_recovery_evaluation024 import operations as op
    from z1_thirty_recovery_evaluation024.files import write_once, sha_file
    release={'root':str(tmp_path),'package_root':str(tmp_path/'package')}
    paths=op.case_paths(release,0)
    paths['intent'].parent.mkdir();paths['child_claim'].parent.mkdir()
    parent=dict(pid=123,startticks='9',argv=op.parent_command(release,0))
    now=time.time()
    intent=dict(schema='z1_thirty_evaluation_intent023',release=release,grant={'expires_epoch':now+1000},
        index=0,output=str(paths['output']),private=str(paths['private']),issued_epoch=now-1,deadline_epoch=now+100,
        elapsed_limit_seconds=7200,nonce='a'*32,parent=parent,slurm={},
        child_argv=op.child_command(release,paths['intent'],'INTENT_SHA256'))
    write_once(paths['intent'],intent);pin=sha_file(paths['intent'])
    monkeypatch.setattr(op.a,'validate_grant',lambda *args,**kwargs:None)
    command=op.child_command(release,paths['intent'],pin)
    with pytest.raises(ValueError,match='PID/startticks'):
        op.validate_child_invocation(intent,paths['intent'],pin,argv=command,
            parent_identity=dict(pid=123,startticks='10'),parent_argv=parent['argv'],now=now)
    with pytest.raises(ValueError,match='child exact argv'):
        op.validate_child_invocation(intent,paths['intent'],pin,argv=command+['--unbound'],
            parent_identity=dict(pid=123,startticks='9'),parent_argv=parent['argv'],now=now)
    assert not paths['child_claim'].exists() and not paths['output'].exists()


def test_guard_rejects_log_growth_after_terminal(tmp_path,monkeypatch):
    op,release,grant,resolved,output=_finalized_fixture(tmp_path,monkeypatch)
    (output/'stderr.log').write_bytes(b'late log bytes')
    with pytest.raises(ValueError,match='inventory'):
        op.verify_output_guard(release,0)


def test_supervisor_preexisting_timer_is_preserved(supervisor_fixture):
    import signal
    state,run,root=supervisor_fixture
    old=signal.setitimer(signal.ITIMER_REAL,60)
    try:
        result=run()
        assert result['status']=='ADMISSION_REFUSED' and state.started==0
        assert 50<signal.getitimer(signal.ITIMER_REAL)[0]<=60
    finally:signal.setitimer(signal.ITIMER_REAL,*old)


def test_binder_normalizes_integer_seal_keys_and_holds_before_writes_on_quota(tmp_path,monkeypatch):
    import types
    from z1_thirty_recovery_evaluation024 import operations as op
    from z1_thirty_recovery_evaluation024.files import digest, read_json
    from z1_thirty_recovery_evaluation024.release import LIMITS
    release=dict(root=str(tmp_path),limits=LIMITS,producer_jobs=['fixture'])
    writer={'fixture':'writer'}
    grant={'fixture':'grant','issued_epoch':0,'expires_epoch':10**20}
    original_import=op.importlib.import_module
    scan=lambda path:sum(p.stat().st_size for p in Path(path).rglob('*') if p.is_file())
    processes=types.SimpleNamespace(tree_bytes=scan)
    monkeypatch.setattr(op.importlib,'import_module',lambda name,*args:processes if name=='scripts.z1_timing_noise020.processes' else original_import(name,*args))
    monkeypatch.setattr(op.a,'validate_grant',lambda *args,**kwargs:None)
    def validate(release,grant,resolved):
        assert set(resolved['cell_seals'])=={'2','10'}
    monkeypatch.setattr(op,'validate_resolved',validate)
    collect=lambda *args,**kwargs:dict(cell_seals={2:'second',10:'tenth'},producer_jobs=JOBS)
    with pytest.raises(ValueError,match='quota'):
        op.bind_completed(release,grant,now=1,quota_free=lambda:0,collect=collect,scan=scan,writer=writer,terminal_reader=terminal_snapshot)
    assert list(tmp_path.iterdir())==[]
    receipt=op.bind_completed(release,grant,now=1,quota_free=lambda:10**20,collect=collect,scan=scan,writer=writer,terminal_reader=terminal_snapshot)
    assert receipt['resolved_sha256']==digest(read_json(tmp_path/'resolved.json'))
    assert not (tmp_path/'claims').exists() and not (tmp_path/'outputs').exists()
    with pytest.raises(ValueError,match='consumed'):
        op.bind_completed(release,grant,now=1,quota_free=lambda:10**20,collect=collect,scan=scan,writer=writer,terminal_reader=terminal_snapshot)


def test_peer_retained_failure_does_not_apply_its_local_caps_to_another_case(tmp_path):
    from z1_thirty_recovery_evaluation024 import operations as op
    from z1_thirty_recovery_evaluation024.release import LIMITS
    root=tmp_path.resolve(); peer=root/'outputs'/'eval-000'; own=root/'outputs'/'eval-001'
    peer.mkdir(parents=True);own.mkdir()
    with (peer/'stdout.log').open('wb') as stream:stream.truncate(1024**2+1)
    with (peer/'burst.tmp').open('wb') as stream:stream.truncate(16*1024**2)
    private=root/'private'/'eval-000';private.mkdir(parents=True)
    with (private/'cache.tmp').open('wb') as stream:stream.truncate(32*1024**2+1)
    scan=lambda path:sum(p.stat().st_size for p in Path(path).rglob('*') if p.is_file())
    release=dict(root=str(root),limits=LIMITS)
    actual=scan(root)
    assert op.check_budget(release,quota_free=lambda:10**20,scan=scan,active_index=1)==actual
    with pytest.raises(ValueError,match='cap'):
        op.check_budget(release,quota_free=lambda:10**20,scan=scan,active_index=0)
    with (own/'stdout.log').open('wb') as stream:stream.truncate(1024**2+1)
    with pytest.raises(ValueError,match='log cap'):
        op.check_budget(release,quota_free=lambda:10**20,scan=scan,active_index=1)


def test_peer_failure_overshoot_consumes_contingency_and_never_escapes_total_ledger(tmp_path):
    from z1_thirty_recovery_evaluation024 import operations as op
    from z1_thirty_recovery_evaluation024.release import LIMITS
    root=tmp_path.resolve();release=dict(root=str(root),limits=LIMITS)
    peer=root/'outputs'/'eval-000'
    measured=16*1024**2+128*1024**2
    def scan(path):return measured if Path(path) in (root,peer) else 0
    free=3*1024**3+3096*1024**2-measured
    assert op.check_budget(release,quota_free=lambda:free,scan=scan,active_index=1)==measured
    with pytest.raises(ValueError,match='quota'):
        op.check_budget(release,quota_free=lambda:free-1,scan=scan,active_index=1)
    measured+=1
    with pytest.raises(ValueError,match='contingency'):
        op.check_budget(release,quota_free=lambda:10**20,scan=scan,active_index=1)


def test_full_case_authority_window_refuses_short_grant_and_keeps_exact_deadline(tmp_path,monkeypatch):
    from z1_thirty_recovery_evaluation024 import operations as op, records
    now=1000.0;grant={'expires_epoch':now+7260}
    op.require_case_window(grant,now=now)
    with pytest.raises(op.InsufficientCaseWindow,match='HOLD'):
        op.require_case_window({'expires_epoch':now+7260-.001},now=now)
    monkeypatch.setattr(records,'record_for_binding',lambda *args:{'fixture':'record'})
    intent,claim=op.build_intent({'root':str(tmp_path)},grant,{'cases':[{}],'source_manifest_sha256':'fixture'},
        {'sha256':'fixture'},index=0,parent={},slurm={},now=now,nonce='a'*32)
    assert intent['deadline_epoch']==8200 and intent['issued_epoch']==claim['issued_epoch']==1000
    assert list(tmp_path.iterdir())==[]


def test_short_or_forward_jump_before_claim_holds_without_consumption(supervisor_fixture,monkeypatch):
    from z1_thirty_recovery_evaluation024 import operations as op
    state,run,root=supervisor_fixture;base=1000.0
    state.grant['expires_epoch']=base+7260
    original=op.build_intent;state.advance=False
    def build(*args,**kwargs):
        result=original(*args,**kwargs);state.advance=True;return result
    monkeypatch.setattr(op,'build_intent',build)
    before=set(root.rglob('*'))
    result=run(wall_clock=lambda:base+int(state.advance))
    assert result['status']=='HOLD_UNCLAIMED' and result['claim_consumed'] is False
    assert state.started==0 and set(root.rglob('*'))==before


def test_signal_cleanup_alarm_remains_active_and_prevents_new_terminal_writes(supervisor_fixture,monkeypatch):
    import signal
    from z1_thirty_recovery_evaluation024 import operations as op
    state,run,root=supervisor_fixture;state.mode='signal'
    original_handlers={sig:signal.getsignal(sig) for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGALRM)}
    original_fsync=os.fsync;observed=[];terminal_writes=[];original_write=op.write_once
    def interrupted_fsync(fd):
        if state.cleaned:
            observed.append(signal.getsignal(signal.SIGALRM))
            handler=observed[-1]
            if callable(handler):handler(signal.SIGALRM,None)
            return
        return original_fsync(fd)
    def capture_write(path,value,**kwargs):
        if Path(path).name in ('final.json','terminal-guard.json') or 'terminal-rejected' in Path(path).name:
            terminal_writes.append(str(path))
        return original_write(path,value,**kwargs)
    monkeypatch.setattr(os,'fsync',interrupted_fsync)
    monkeypatch.setattr(op,'write_once',capture_write)
    with pytest.raises(op.ConsumedCaseFailure,match='cleanup') as caught:
        run()
    assert caught.value.claim_consumed is True
    assert len(observed)==1 and callable(observed[0]) and terminal_writes==[]
    assert (root/'claims'/'eval-000.json').exists()
    assert not (root/'outputs'/'eval-000'/'final.json').exists()
    assert {sig:signal.getsignal(sig) for sig in original_handlers}==original_handlers
    assert signal.getitimer(signal.ITIMER_REAL)==(0.,0.)


def test_interleaved_peer_growth_is_summed_disjointly_without_negative_controls(tmp_path):
    from z1_thirty_recovery_evaluation024 import operations as op
    from z1_thirty_recovery_evaluation024.release import LIMITS
    root=tmp_path.resolve();peer=root/'outputs'/'eval-000';peer.mkdir(parents=True)
    (root/'control.json').write_bytes(b'c');burst=peer/'burst.tmp';burst.write_bytes(b'')
    grown=False
    def scan(path):
        nonlocal grown
        path=Path(path)
        if path==peer and not grown:
            with burst.open('wb') as stream:stream.truncate(5*1024**2)
            grown=True
        return sum(p.stat().st_size for p in path.rglob('*') if p.is_file()) if path.exists() else 0
    used=op.check_budget(dict(root=str(root),limits=LIMITS),quota_free=lambda:10**20,scan=scan,active_index=1)
    assert grown and used==5*1024**2+1


def test_disjoint_budget_rejects_unknown_case_entries_and_real_control_overflow(tmp_path):
    from z1_thirty_recovery_evaluation024 import operations as op
    from z1_thirty_recovery_evaluation024.release import LIMITS
    root=tmp_path.resolve();(root/'outputs').mkdir();(root/'outputs'/'unknown.raw').write_bytes(b'x')
    scan=lambda path:sum(p.stat().st_size for p in Path(path).rglob('*') if p.is_file())
    release=dict(root=str(root),limits=LIMITS)
    with pytest.raises(ValueError,match='unknown case'):
        op.check_budget(release,quota_free=lambda:10**20,scan=scan,active_index=1)
    (root/'outputs'/'unknown.raw').unlink()
    with (root/'control.bin').open('wb') as stream:stream.truncate(64*1024**2+1)
    with pytest.raises(ValueError,match='control'):
        op.check_budget(release,quota_free=lambda:10**20,scan=scan,active_index=1)


@pytest.fixture
def mixed_binder_fixture(tmp_path,monkeypatch):
    """New operations + shared real mixed joins; all artifact bytes are pure JSON/text."""
    import copy,types
    from z1_thirty_recovery_evaluation024 import operations as op,producer as p,release as a
    from z1_thirty_recovery_evaluation024.files import canonical,digest,read_json,reference,verify_ref
    from z1_training_recovery024.worker import OLD_FAILED_SLOT_REFS
    root=tmp_path/'fresh-E';root.mkdir()
    monkeypatch.setattr(a,'ROOT',str(root))
    release=build_release({'operations.py':'a'*64})
    grant=dict(schema='z1_thirty_evaluation_grant023',owner='root',scope='evaluation60_bank32',release_sha256=digest(release),issued_epoch=90,expires_epoch=10000)
    recovery=dict(cells=[dict(category='retained_completed' if i in (0,12,16,20) else 'replacement_requires_approval' if i in (1,4,8,13,17,21) else 'genuinely_unstarted') for i in range(30)])
    training_grant=dict(issued_epoch=20,expires_epoch=80,fixture='historical training authority')
    sha=lambda r,i:a.PRODUCER_SHA if i in (0,12,16,20) else 'f'*64
    monkeypatch.setattr(p,'verified_recovery',lambda release:recovery)
    monkeypatch.setattr(p,'verified_recovery_grant',lambda release,r:training_grant)
    monkeypatch.setattr(p,'training_manifest_sha',sha)
    actualrefs={};files={};store_counter=0
    def store(remote,value=None,body=None,pinned=None):
        nonlocal store_counter
        local=tmp_path/'producer-files'/str(store_counter);store_counter+=1;local.parent.mkdir(exist_ok=True)
        local.write_bytes(canonical(value)+b'\n' if body is None else body)
        localref=reference(local);files[remote]=local
        actualrefs[remote]=localref
        # Old final ref metadata is independently pinned in production. Fixture
        # bypasses only that disk SHA lookup while reading the real temp JSON.
        return copy.deepcopy(pinned) if pinned else dict(localref,path=remote)
    def verify(ref,*,expected_path=None,**kwargs):
        if expected_path is not None and ref['path']!=str(expected_path):raise ValueError('actual reference path differs')
        remote=ref['path']
        if remote in actualrefs:
            expected=actualrefs[remote]
            if remote not in {v['path'] for v in OLD_FAILED_SLOT_REFS.values()}:
                if (ref['sha256'],ref['size'])!=(expected['sha256'],expected['size']):raise ValueError('actual reference bytes differ')
            verify_ref(expected)
            return files[remote]
        return verify_ref(ref,expected_path=expected_path,**kwargs)
    def read(path,**kwargs):return read_json(files.get(str(path),path),**kwargs)
    monkeypatch.setattr(op,'verify_ref',verify);monkeypatch.setattr(p,'verify_ref',verify)
    monkeypatch.setattr(op,'read_json',read)
    # Shared validator defaults are definition-bound: explicitly retain real
    # validator while supplying this fixture's actual temp-file reader/verifier.
    real_lineage=p.verify_binding_lineage
    monkeypatch.setattr(p,'verify_binding_lineage',lambda b,r,t:real_lineage(b,r,t,read=read,verify=verify))
    cells={};slots=[];finals=[];completionrefs={};initialrefs={};checkpointrefs={}
    for i in range(30):
        d=a.case_for_index(2*i)
        seal=dict(index=i,training_cell=d['training_cell'],updates=500,common_step_counter=12000)
        cells[i]=seal
        complete=(dict(status='COMPLETE',index=i,manifest_sha256=a.PRODUCER_SHA,artifacts=seal) if i in (0,12,16,20) else dict(schema='z1_recovery_train_complete024',status='COMPLETE',index=i,release_sha256=digest(recovery),execution_contract_sha256=sha(recovery,i),artifacts=seal))
        completionrefs[i]=store(d['producer_cell_final'],complete)
        initialrefs[i]=store(d['producer_case_output']+'/initial-state.json',dict(cell=d['training_cell'],actual_counter=0,phase='BEFORE_UPDATE_0_AND_FIRST_ROLLOUT'))
        for label in (99,499):
            case=a.case_for_index(2*i+(label==499))
            cp=store(case['checkpoint_path'],body=f'pure checkpoint fixture {i}/{label}'.encode())
            live=store(case['checkpoint_live_receipt'],dict(iteration=label,common_step_counter=(label+1)*24,checkpoint_sha256=cp['sha256']))
            checkpointrefs[i,label]=(cp,live)
        seal.update(checkpoints={str(label):dict(checkpoint=checkpointrefs[i,label][0],live=checkpointrefs[i,label][1]) for label in (99,499)},files=dict(initial=initialrefs[i]))
        completionrefs[i]=store(d['producer_cell_final'],complete)
    slotrefs={}
    for slot in range(9):
        indices=[i for i in range(30) if a.case_for_index(2*i)['training_slot']==slot]
        mixed=dict(slot=slot,trained_here=[i for i in indices if i not in (0,12,16,20)],retained_verified=[i for i in indices if i in (0,12,16,20)],cells=[dict(artifacts=cells[i],producer=recovery['cells'][i]) for i in indices])
        slots.append(mixed)
        final=dict(mixed,schema='z1_recovery_slot_final024',status='COMPLETE_MIXED_PRODUCERS',release_sha256=digest(recovery),grant_sha256=digest(training_grant),retry=False,allocation=dict(slurm_job_id=JOBS[slot]))
        finals.append(final);slotrefs[slot]=store(a.RECOVERY_ROOT+f'/slots/slot-{slot}/final.json',final)
    for slot,ref in OLD_FAILED_SLOT_REFS.items():
        store(ref['path'],dict(schema='z1_thirty_slot020',status='FAILED_NO_RETRY',manifest_sha256=a.PRODUCER_SHA,slot=slot,job_id=a.PRODUCER_JOBS[slot]),pinned=ref)
    bindings=[]
    for d in a.expected_cases():
        i=d['training_cell_index'];slot=d['training_slot'];cp,live=checkpointrefs[i,d['checkpoint_label']]
        bindings.append(dict(descriptor=d,checkpoint=cp,live=live,initial=initialrefs[i],completion=completionrefs[i],slot_final=slotrefs[slot],producer_lineage=dict(category=recovery['cells'][i]['category'],training_manifest_sha256=sha(recovery,i),recovery_release_sha256=digest(recovery),old_failed_slot_final=copy.deepcopy(OLD_FAILED_SLOT_REFS[slot]) if i in (0,12,16,20) else None)))
    resolved=dict(schema='z1_thirty_evaluation_resolved023',status='PRODUCER_VERIFIED_QUOTA_NOT_ADMITTED',release_sha256=digest(release),grant_sha256=digest(grant),producer_manifest_sha256=a.PRODUCER_SHA,recovery_release_sha256=digest(recovery),recovery_grant_sha256=digest(training_grant),cases=bindings,cell_seals=cells,slot_seals=slots,slot_finals=finals,producer_jobs=JOBS)
    monkeypatch.setattr(op.time,'time',lambda:102)
    writer=dict(pid=123,startticks='4',slurm_job_id='456',hostname='cn0123',argv=[op.PYTHON,'-B','-I','-S',release['package_root']+'/bootstrap.py','binder'])
    scan=lambda path:sum(p.stat().st_size for p in Path(path).rglob('*') if p.is_file())
    return types.SimpleNamespace(op=op,p=p,a=a,release=release,grant=grant,recovery=recovery,resolved=resolved,root=root,files=files,scan=scan,writer=writer,store=store,read=read)


def test_mixed_binder_positive_receipt_and_historical_immutable_snapshot(mixed_binder_fixture,monkeypatch):
    import types
    s=mixed_binder_fixture;op=s.op;calls=[]
    def run(argv,**kwargs):
        calls.append((argv,kwargs))
        if argv==[op.SACCT,'--version']:return types.SimpleNamespace(returncode=0,stdout=op.SACCT_VERSION+'\n',stderr='')
        return types.SimpleNamespace(returncode=0,stdout=''.join(j+'|COMPLETED|0:0\n' for j in JOBS),stderr='')
    receipt=op.bind_completed(s.release,s.grant,now=100,quota_free=lambda:10**20,collect=lambda *a,**k:s.resolved,scan=s.scan,writer=s.writer,terminal_reader=lambda jobs:op.verify_training_terminal(jobs,run=run,now=lambda:101))
    assert receipt['producer_jobs']==JOBS and receipt['terminal_snapshot']['observed_epoch']==101
    assert receipt['producer_jobs']!=s.release['old_producer_jobs']
    assert calls[0][1]['timeout']==5 and calls[1][1]['timeout']==10
    assert calls[1][0]==[op.SACCT,'-X','--jobs='+','.join(JOBS),'--format=JobIDRaw,State,ExitCode','--parsable2','--noheader']
    assert not (s.root/'claims').exists() and not (s.root/'outputs').exists()
    monkeypatch.setattr(op,'verify_training_terminal',lambda *a,**k:pytest.fail('historical read must not call live sacct'))
    monkeypatch.setattr(op.time,'time',lambda:20000)
    resolved,ref=op.read_binding(s.release,s.grant)
    assert resolved['producer_jobs']==JOBS and ref['path']==str(s.root/'resolved.json')
    with pytest.raises(ValueError,match='expired'):
        op.bind_completed(s.release,s.grant,now=20000,quota_free=lambda:10**20)


@pytest.mark.parametrize('kind',['oldjobs','duplicatejobs','wrongcompletion','wronggrant','wrongfinalseals','wrongallocation','expiredsnapshot'])
def test_mixed_binder_tamper_holds_without_publication(mixed_binder_fixture,kind):
    import copy
    s=mixed_binder_fixture;r=copy.deepcopy(s.resolved)
    if kind=='oldjobs':r['producer_jobs']=s.a.PRODUCER_JOBS
    elif kind=='duplicatejobs':r['producer_jobs'][1]=r['producer_jobs'][0]
    elif kind=='wrongcompletion':r['cases'][2]['producer_lineage']['training_manifest_sha256']=s.a.PRODUCER_SHA
    elif kind=='wronggrant':r['recovery_grant_sha256']='0'*64
    elif kind=='wrongfinalseals':r['slot_seals'][0]['cells']=[]
    elif kind=='wrongallocation':r['producer_jobs'][0]='987654'
    terminal=lambda jobs:dict(terminal_snapshot(jobs),observed_epoch=20000 if kind=='expiredsnapshot' else 101)
    with pytest.raises(ValueError):s.op.bind_completed(s.release,s.grant,now=100,quota_free=lambda:10**20,collect=lambda *a,**k:r,scan=s.scan,writer=s.writer,terminal_reader=terminal)
    assert not (s.root/'resolved.json').exists() and not (s.root/'bind-complete.json').exists()


@pytest.mark.parametrize('state,exit_code',[('RUNNING','0:0'),('FAILED','1:0'),('COMPLETED','1:0'),('COMPLETED+','0:0')])
def test_actual_sacct_parser_rejects_nonterminal_or_unclean_rows(state,exit_code):
    import types
    from z1_thirty_recovery_evaluation024 import operations as op
    def run(argv,**kwargs):
        if '--version' in argv:return types.SimpleNamespace(returncode=0,stdout=op.SACCT_VERSION,stderr='')
        return types.SimpleNamespace(returncode=0,stdout=''.join(j+'|'+(state if n==0 else 'COMPLETED')+'|'+(exit_code if n==0 else '0:0')+'\n' for n,j in enumerate(JOBS)),stderr='')
    with pytest.raises(ValueError,match='COMPLETED/0:0'):
        op.verify_training_terminal(JOBS,run=run,now=lambda:101)


@pytest.mark.parametrize('kind',['missing','duplicate','step','foreign','oversize','wrongversion'])
def test_actual_sacct_parser_closed_rows_and_bounded_output(kind):
    import types
    from z1_thirty_recovery_evaluation024 import operations as op
    def run(argv,**kwargs):
        if '--version' in argv:return types.SimpleNamespace(returncode=0,stdout='other version' if kind=='wrongversion' else op.SACCT_VERSION,stderr='')
        lines=[j+'|COMPLETED|0:0' for j in JOBS]
        if kind=='missing':lines.pop()
        elif kind=='duplicate':lines.append(lines[0])
        elif kind=='step':lines[0]=JOBS[0]+'.batch|COMPLETED|0:0'
        elif kind=='foreign':lines[0]='999999|COMPLETED|0:0'
        elif kind=='oversize':lines.append('x'*4097)
        return types.SimpleNamespace(returncode=0,stdout='\n'.join(lines),stderr='')
    with pytest.raises(ValueError):op.verify_training_terminal(JOBS,run=run,now=lambda:101)


def test_newscope_capacity_full_training_no_old_credit_external_growth_and_deletion():
    from z1_thirty_recovery_evaluation024 import capacity as c
    mib=1024**2
    base=c.required_free(evaluation_used=0,external_used=0)
    assert base==7936*mib+3096*mib+3*1024**3+1536*mib
    # Only newly materialized bytes in the explicitly supplied new namespaces.
    assert c.required_free(evaluation_used=100,training_used=200,external_used=300)==base-600
    closed=c.required_free(evaluation_used=0,external_used=0,training_terminal=True)
    assert base-closed==7936*mib
    # External growth consumes free and remaining commitment equally; deletion
    # restores the external reservation. It cannot finance additional new work.
    free=closed+1000
    c.admit_whole_scope(actual_free=free-700,evaluation_used=0,external_used=700,outstanding_other_reserve=1000,training_terminal=True)
    c.admit_whole_scope(actual_free=free,evaluation_used=0,external_used=0,outstanding_other_reserve=1000,training_terminal=True)
    with pytest.raises(ValueError,match='quota'):
        c.admit_whole_scope(actual_free=closed-1,evaluation_used=0,external_used=0,outstanding_other_reserve=0,training_terminal=True)
    with pytest.raises(ValueError,match='terminal'):
        c.admit_whole_scope(actual_free=10**20,evaluation_used=0,external_used=0,outstanding_other_reserve=0,training_terminal=False)


def test_mixed_closure_pass_case_uses_saved_bound_snapshot_after_expiry(mixed_binder_fixture,monkeypatch):
    from z1_thirty_recovery_evaluation024.files import digest,reference,write_once,sha_file
    s=mixed_binder_fixture;op=s.op
    # Bind genuinely through new60/shared-lineage validation first.
    op.bind_completed(s.release,s.grant,now=100,quota_free=lambda:10**20,collect=lambda *a,**k:s.resolved,scan=s.scan,writer=s.writer,terminal_reader=lambda jobs:dict(terminal_snapshot(jobs),observed_epoch=101))
    monkeypatch.setattr(op,'verify_training_terminal',lambda *a,**k:pytest.fail('closure cannot query live sacct'))
    monkeypatch.setattr(op.time,'time',lambda:20000)
    monkeypatch.setattr(op.producer,'verify_package',lambda r:None)
    (s.root/'claims').mkdir();(s.root/'intents').mkdir();output=s.root/'outputs/eval-000';output.mkdir(parents=True)
    write_once(s.root/'claims/eval-000.json',dict(fixture='consumed'))
    write_once(s.root/'intents/eval-000.json',dict(index=0,fixture='saved historical intent'))
    audit=dict(status='PASS_FILE_AUDIT_ONLY',index=0,attempts=32,raw_files={})
    write_once(output/'file-audit.json',audit)
    write_once(output/'final.json',dict(status='PASS',index=0,release_sha256=digest(s.release),grant_sha256=digest(s.grant),resolved_sha256=sha_file(s.root/'resolved.json'),intent=reference(s.root/'intents/eval-000.json'),audit=reference(output/'file-audit.json')))
    monkeypatch.setattr(op,'verify_output_guard',lambda *args:None)
    report=op.close_scope(s.release,s.grant,audit_case=lambda *args:audit)
    assert report['passed_cases']==1 and report['nominal_bank_starts']==1920 and report['outcome_counts']['HOLD_UNCLAIMED']==59
    # Same raw case must no longer pass when the immutable snapshot is changed.
    receipt=op.read_json(s.root/'bind-complete.json');receipt['terminal_snapshot']['rows'][JOBS[0]]['state']='FAILED'
    (s.root/'bind-complete.json').write_bytes(op.canonical(receipt)+b'\n')
    report=op.close_scope(s.release,s.grant,audit_case=lambda *args:audit)
    assert report['passed_cases']==0 and report['outcome_counts']['FAILED_FILE_AUDIT_NO_RETRY']==1


@pytest.mark.parametrize('kind',['snapshotsha','snapshotjobs','snapshotclock','receiptgrant','receiptjobs','resolvedseal'])
def test_actual_bound_receipt_tamper_refused_historically(mixed_binder_fixture,kind,monkeypatch):
    from z1_thirty_recovery_evaluation024.files import canonical
    s=mixed_binder_fixture;op=s.op
    op.bind_completed(s.release,s.grant,now=100,quota_free=lambda:10**20,collect=lambda *a,**k:s.resolved,scan=s.scan,writer=s.writer,terminal_reader=lambda jobs:dict(terminal_snapshot(jobs),observed_epoch=101))
    receipt=op.read_json(s.root/'bind-complete.json')
    if kind=='snapshotsha':receipt['terminal_snapshot_sha256']='0'*64
    elif kind=='snapshotjobs':receipt['terminal_snapshot']['producer_jobs']=s.a.PRODUCER_JOBS
    elif kind=='snapshotclock':
        receipt['terminal_snapshot']['observed_epoch']=10001
        receipt['terminal_snapshot_sha256']=op.digest(receipt['terminal_snapshot'])
    elif kind=='receiptgrant':receipt['grant_sha256']='0'*64
    elif kind=='receiptjobs':receipt['producer_jobs']=s.a.PRODUCER_JOBS
    else:
        resolved=op.read_json(s.root/'resolved.json');resolved['slot_seals'][0]['cells']=[]
        (s.root/'resolved.json').write_bytes(canonical(resolved)+b'\n')
        receipt['resolved_sha256']=op.digest(resolved)
    (s.root/'bind-complete.json').write_bytes(canonical(receipt)+b'\n')
    monkeypatch.setattr(op,'verify_training_terminal',lambda *a,**k:pytest.fail('no live accounting for historical audit'))
    with pytest.raises(ValueError):op.read_binding(s.release,s.grant)


def test_child_rechecks_immutable_snapshot_before_marker_without_live_accounting(mixed_binder_fixture,monkeypatch):
    from z1_thirty_recovery_evaluation024.files import write_once,sha_file,reference,canonical
    s=mixed_binder_fixture;op=s.op
    op.bind_completed(s.release,s.grant,now=100,quota_free=lambda:10**20,collect=lambda *a,**k:s.resolved,scan=s.scan,writer=s.writer,terminal_reader=lambda jobs:dict(terminal_snapshot(jobs),observed_epoch=101))
    intentpath=s.root/'child-intent.json'
    write_once(intentpath,dict(release=s.release,grant=s.grant,index=0,resolved_ref=reference(s.root/'resolved.json')))
    marker=s.root/'never-child-marker.json'
    monkeypatch.setattr(op,'validate_child_invocation',lambda *a,**k:dict(child_claim=marker))
    monkeypatch.setattr(op.a,'validate_cpu_allocation',lambda *a,**k:None)
    monkeypatch.setattr(op.os,'sched_getaffinity',lambda pid:{0,1},raising=False)
    monkeypatch.setattr(op,'verify_inputs',lambda *a,**k:{})
    monkeypatch.setattr(op,'verify_training_terminal',lambda *a,**k:pytest.fail('child cannot query live sacct'))
    receipt=op.read_json(s.root/'bind-complete.json');receipt['terminal_snapshot']['rows'][JOBS[0]]['state']='FAILED'
    (s.root/'bind-complete.json').write_bytes(canonical(receipt)+b'\n')
    with pytest.raises(ValueError,match='COMPLETED/0:0'):
        op.execute_child(intentpath,sha_file(intentpath))
    assert not marker.exists()


def test_all_new_entry_and_batch_origins_are_recovery_scope():
    from z1_thirty_recovery_evaluation024 import release as a,operations as op
    folder=SCRIPTS/'z1_thirty_recovery_evaluation024'
    for name in ('bootstrap.py','__main__.py','binder.sbatch','canary.sbatch','evaluation.sbatch','closure.sbatch'):
        text=(folder/name).read_text()
        assert 'z1_thirty_evaluation023' not in text and 'z1-thirty-evaluation-20261031-v1' not in text
    for name in ('binder.sbatch','canary.sbatch','evaluation.sbatch','closure.sbatch'):
        text=(folder/name).read_text()
        assert a.ROOT+'/package/z1_thirty_recovery_evaluation024/bootstrap.py' in text
        assert '#SBATCH --no-requeue' in text and '#SBATCH --input=/dev/null' in text
        assert '--cpus-per-task=2' in text and '--mem=8192M' in text and "CUDA_VISIBLE_DEVICES=''" in text
    release=build_release({'operations.py':'a'*64})
    assert release['package_root']==a.ROOT+'/package/z1_thirty_recovery_evaluation024'
    assert op.child_command(release,'/tmp/pure-intent.json','f'*64)[4]==release['package_root']+'/bootstrap.py'


@pytest.mark.parametrize('cap',['control_bytes','total_bytes'])
def test_binder_prospective_exact_controls_refuses_before_success_publication(mixed_binder_fixture,monkeypatch,cap):
    s=mixed_binder_fixture;op=s.op
    # Resolved alone fits exactly, but serialized receipt must also be charged.
    monkeypatch.setitem(s.release['limits'],cap,len(op.canonical(s.resolved))+1)
    s.grant['release_sha256']=op.digest(s.release)
    s.resolved['release_sha256']=op.digest(s.release);s.resolved['grant_sha256']=op.digest(s.grant)
    with pytest.raises(ValueError,match='control|total'):
        op.bind_completed(s.release,s.grant,now=100,quota_free=lambda:10**20,collect=lambda *a,**k:s.resolved,scan=s.scan,writer=s.writer,terminal_reader=lambda jobs:dict(terminal_snapshot(jobs),observed_epoch=101))
    assert not (s.root/'bind-complete.json').exists()
    assert not (s.root/'resolved.json').exists()


def test_binder_has_no_fallible_quota_or_authority_checks_after_terminal_commit(mixed_binder_fixture,monkeypatch):
    s=mixed_binder_fixture;op=s.op;state={'committed':False}
    original_write=op.write_once;original_budget=op.check_budget;original_grant=op.a.validate_grant
    def write(path,*args,**kwargs):
        result=original_write(path,*args,**kwargs)
        if Path(path).name=='bind-complete.json':state['committed']=True
        return result
    def budget(*args,**kwargs):
        assert not state['committed'],'fallible quota check after durable success'
        return original_budget(*args,**kwargs)
    def grant(*args,**kwargs):
        assert not state['committed'],'fallible authority check after durable success'
        return original_grant(*args,**kwargs)
    monkeypatch.setattr(op,'write_once',write);monkeypatch.setattr(op,'check_budget',budget);monkeypatch.setattr(op.a,'validate_grant',grant)
    receipt=op.bind_completed(s.release,s.grant,now=100,quota_free=lambda:10**20,collect=lambda *a,**k:s.resolved,scan=s.scan,writer=s.writer,terminal_reader=lambda jobs:dict(terminal_snapshot(jobs),observed_epoch=101))
    assert state['committed'] and receipt['status']=='BOUND_QUOTA_ADMITTED'


@pytest.mark.parametrize('swallow',[False,True])
def test_received_stop_during_real_selector_never_becomes_pass(supervisor_fixture,monkeypatch,swallow):
    import selectors,signal
    state,run,root=supervisor_fixture
    base=selectors.DefaultSelector;received=[]
    def factory():
        selector=base();kernel=selector._selector
        class Once:
            def __getattr__(self,name):return getattr(kernel,name)
            def deliver(self,method,*args):
                if not received:
                    handler=signal.getsignal(signal.SIGTERM);received.append(handler)
                    if swallow:
                        try:handler(signal.SIGTERM,None)
                        except BaseException:pass
                    else:handler(signal.SIGTERM,None)
                return getattr(kernel,method)(*args)
            def poll(self,*args):return self.deliver('poll',*args)
            def control(self,*args):return self.deliver('control',*args)if args[0]is None else kernel.control(*args)
        selector._selector=Once();return selector
    monkeypatch.setattr(selectors,'DefaultSelector',factory)
    result=run()
    assert len(received)==1 and result['status']=='FAILED_NO_RETRY'and result['retry']is False
    assert state.cleaned>=1 and(root/'claims'/'eval-000.json').exists()
    assert not(root/'outputs'/'eval-000'/'terminal-guard.json').exists()


def test_late_swallowed_stop_rejects_postterminal_guard(supervisor_fixture,monkeypatch):
    import signal
    from z1_thirty_recovery_evaluation024 import operations as op
    state,run,root=supervisor_fixture;original=op.check_budget;received=[]
    def budget(*args,**kwargs):
        if(root/'outputs'/'eval-000'/'final.json').exists()and not received:
            received.append(True)
            try:signal.getsignal(signal.SIGTERM)(signal.SIGTERM,None)
            except BaseException:pass
        return original(*args,**kwargs)
    monkeypatch.setattr(op,'check_budget',budget)
    result=run()
    assert received==[True]and result['status']=='FAILED_NO_RETRY'
    assert(root/'claims'/'eval-000.terminal-rejected.json').is_file()
    assert not(root/'outputs'/'eval-000'/'terminal-guard.json').exists()


@pytest.mark.parametrize('cap',['control_bytes','total_bytes'])
def test_closure_exact_pending_caps_before_metadata_write(tmp_path,monkeypatch,cap):
 from z1_thirty_recovery_evaluation024 import operations as op,release as a
 release=dict(root=str(tmp_path),limits=dict(a.LIMITS))
 result=dict(status='INCOMPLETE_NO_RETRY',case_count=60,nominal_bank_starts=1920,outcomes=['HOLD_UNCLAIMED']*60)
 pending=len(op.canonical(result))+1
 release['limits'][cap]=pending-1
 with pytest.raises(ValueError,match='control|total'):
  op.write_closure(release,result,quota_free=lambda:10**20)
 assert not (tmp_path/'closure.json').exists()


def test_hold_closure_needs_only_reserved_metadata_caps_and_single_floor(tmp_path,monkeypatch):
 from z1_thirty_recovery_evaluation024 import operations as op,release as a
 release=dict(root=str(tmp_path),limits=dict(a.LIMITS))
 result=dict(status='INCOMPLETE_NO_RETRY',case_count=60,nominal_bank_starts=1920,outcomes=['HOLD_UNCLAIMED']*60)
 pending=len(op.canonical(result))+1
 monkeypatch.setattr(op,'admit_whole_scope',lambda **kw:pytest.fail('HOLD metadata must not require funding new physical scope'))
 with pytest.raises(ValueError,match='floor'):
  op.write_closure(release,result,quota_free=lambda:a.LIMITS['quota_floor']+pending-1)
 assert not (tmp_path/'closure.json').exists()
 calls=[]
 def free():
  assert not (tmp_path/'closure.json').exists(),'postterminal quota probe'
  calls.append(True);return a.LIMITS['quota_floor']+pending
 op.write_closure(release,result,quota_free=free)
 assert calls==[True] and op.read_json(tmp_path/'closure.json')==result


def test_selfconsistent_replaced_checkpoint_live_pair_rejected_against_real_seal(mixed_binder_fixture):
 s=mixed_binder_fixture;r=s.resolved;b=r['cases'][2];d=b['descriptor']
 checkpoint=s.store(d['checkpoint_path'],body=b'new consistent but unsealed checkpoint')
 live=s.store(d['checkpoint_live_receipt'],dict(iteration=99,common_step_counter=2400,checkpoint_sha256=checkpoint['sha256']))
 b['checkpoint']=checkpoint;b['live']=live
 with pytest.raises(ValueError,match='sealed selected reference'):
  s.op.validate_resolved(s.release,s.grant,r)
 assert not (s.root/'resolved.json').exists()
