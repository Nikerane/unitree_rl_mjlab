"""Pure file/kernel fixtures: never import scientific runtime or load models."""
import importlib
import os
from pathlib import Path
import sys
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))


def test_binder_without_separate_authority_refuses_without_writes(tmp_path):
    op = importlib.import_module('z1_thirty_evaluation023.operations')
    from z1_thirty_evaluation023.release import build_release
    release = build_release({'operations.py':'a'*64})
    before = sorted(tmp_path.rglob('*'))
    with pytest.raises(ValueError, match='grant'):
        op.bind_completed(release, {}, now=10, quota_free=lambda: 10**20)
    assert sorted(tmp_path.rglob('*')) == before


def test_exclusive_claim_is_consumed_even_when_fsync_fails(tmp_path, monkeypatch):
    from z1_thirty_evaluation023 import operations as op
    claim = tmp_path/'claim.json'
    monkeypatch.setattr(os, 'fsync', lambda fd: (_ for _ in ()).throw(OSError('fixture fsync')))
    with pytest.raises(OSError, match='fsync'):
        op.consume_claim(claim, {'scope':'fixture'})
    assert claim.exists()
    with pytest.raises(FileExistsError):
        op.consume_claim(claim, {'scope':'fixture'})


def test_budget_counts_tmp_all_cases_and_floor_once(tmp_path):
    from z1_thirty_evaluation023 import operations as op
    from z1_thirty_evaluation023.release import LIMITS
    root = tmp_path
    (root/'private'/'eval-059'/'tmp').mkdir(parents=True)
    (root/'private'/'eval-059'/'tmp'/'scratch').write_bytes(b'x'*123)
    release = {'root':str(root),'limits':LIMITS}
    scan = lambda path: sum(p.stat().st_size for p in Path(path).rglob('*') if p.is_file())
    required = 1024**3 + 3096*1024**2 - 123 + 101
    assert op.check_budget(release, quota_free=lambda:required, scan=scan, other_reserve=101) == 123
    with pytest.raises(ValueError, match='quota'):
        op.check_budget(release, quota_free=lambda:required-1, scan=scan, other_reserve=101)
    (root/'private'/'eval-059'/'tmp'/'scratch').write_bytes(b'x'*(32*1024**2+1))
    with pytest.raises(ValueError, match='private'):
        op.check_budget(release, quota_free=lambda:10**20, scan=scan)


def test_wrong_parent_cpu_array_or_argv_refuses():
    from z1_thirty_evaluation023 import operations as op
    from z1_thirty_evaluation023.release import build_release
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
    from z1_thirty_evaluation023 import operations as op
    release={'root':str(tmp_path)}
    path=tmp_path/'outputs'/'eval-000'
    path.mkdir(parents=True)
    (path/'final.json').write_text('{"status":"PASS"}')
    with pytest.raises(ValueError):
        op.verify_canary(release, {}, {})


def _finalized_fixture(tmp_path, monkeypatch):
    from z1_thirty_evaluation023 import operations as op, measurement
    from z1_thirty_evaluation023.files import digest, reference, write_once, sha_file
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
    from z1_thirty_evaluation023 import operations as op
    from z1_thirty_evaluation023.files import digest, write_once
    release={'root':str(tmp_path)}; grant={'release_sha256':digest(release)}
    monkeypatch.setattr(op.a,'validate_release',lambda value:value)
    monkeypatch.setattr(op.producer,'verify_package',lambda value:None)
    (tmp_path/'claims').mkdir();write_once(tmp_path/'claims'/'eval-059.json',{'fixture':'consumed'})
    report=op.close_scope(release,grant,audit_case=lambda *args:pytest.fail('no complete evidence'))
    assert report['case_count']==60 and report['nominal_bank_starts']==1920
    assert report['outcome_counts']=={'HOLD_UNCLAIMED':59,'INCOMPLETE_CONSUMED_NO_RETRY':1}
    assert report['passed_cases']==0 and report['automatic_retry'] is False


def test_cache_routing_is_private_and_preserves_home(tmp_path):
    from z1_thirty_evaluation023 import operations as op
    environ={'HOME':'/fixture/original','PYTHONPATH':'ambient','LD_PRELOAD':'ambient'}
    env=op.private_environment(tmp_path/'fresh',environ)
    op.verify_private(tmp_path/'fresh',env)
    assert env['HOME']=='/fixture/original' and 'PYTHONPATH' not in env and 'LD_PRELOAD' not in env
    assert env['TMPDIR']==str(tmp_path/'fresh'/'tmp')
    with pytest.raises(ValueError,match='consumed'):
        op.private_environment(tmp_path/'fresh',environ)


def test_quota_uses_user_ceph_xattrs_and_exact_100gib(monkeypatch):
    from z1_thirty_evaluation023 import operations as op
    values={'ceph.quota.max_bytes':str(100*1024**3).encode(),'ceph.dir.rbytes':str(77*1024**3).encode()}
    monkeypatch.setattr(os,'getxattr',lambda root,key:values[key],raising=False)
    assert op.actual_quota_free()==23*1024**3
    values['ceph.quota.max_bytes']=b'999'
    with pytest.raises(ValueError,match='quota'):
        op.actual_quota_free()


def test_claimed_intent_write_failure_stays_consumed(tmp_path,monkeypatch):
    from z1_thirty_evaluation023 import operations as op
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
    package=SCRIPTS/'z1_thirty_evaluation023'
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
    from z1_thirty_evaluation023 import operations as op, measurement
    from z1_thirty_evaluation023.files import reference, write_once, digest
    from z1_thirty_evaluation023.release import LIMITS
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
    from z1_thirty_evaluation023 import operations as op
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
    from z1_thirty_evaluation023 import operations as op
    from z1_thirty_evaluation023.files import write_once, sha_file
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
    from z1_thirty_evaluation023 import operations as op
    from z1_thirty_evaluation023.files import digest, read_json
    from z1_thirty_evaluation023.release import LIMITS
    release=dict(root=str(tmp_path),limits=LIMITS,producer_jobs=['fixture'])
    writer={'fixture':'writer'}
    grant={'fixture':'grant'}
    original_import=op.importlib.import_module
    scan=lambda path:sum(p.stat().st_size for p in Path(path).rglob('*') if p.is_file())
    processes=types.SimpleNamespace(tree_bytes=scan)
    monkeypatch.setattr(op.importlib,'import_module',lambda name,*args:processes if name=='scripts.z1_timing_noise020.processes' else original_import(name,*args))
    monkeypatch.setattr(op.a,'validate_grant',lambda *args,**kwargs:None)
    def validate(release,grant,resolved):
        assert set(resolved['cell_seals'])=={'2','10'}
    monkeypatch.setattr(op,'validate_resolved',validate)
    collect=lambda *args,**kwargs:dict(cell_seals={2:'second',10:'tenth'})
    with pytest.raises(ValueError,match='quota'):
        op.bind_completed(release,grant,now=1,quota_free=lambda:0,collect=collect,scan=scan,writer=writer)
    assert list(tmp_path.iterdir())==[]
    receipt=op.bind_completed(release,grant,now=1,quota_free=lambda:10**20,collect=collect,scan=scan,writer=writer)
    assert receipt['resolved_sha256']==digest(read_json(tmp_path/'resolved.json'))
    assert not (tmp_path/'claims').exists() and not (tmp_path/'outputs').exists()
    with pytest.raises(ValueError,match='consumed'):
        op.bind_completed(release,grant,now=1,quota_free=lambda:10**20,collect=collect,scan=scan,writer=writer)


def test_peer_retained_failure_does_not_apply_its_local_caps_to_another_case(tmp_path):
    from z1_thirty_evaluation023 import operations as op
    from z1_thirty_evaluation023.release import LIMITS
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
    from z1_thirty_evaluation023 import operations as op
    from z1_thirty_evaluation023.release import LIMITS
    root=tmp_path.resolve();release=dict(root=str(root),limits=LIMITS)
    peer=root/'outputs'/'eval-000'
    measured=16*1024**2+128*1024**2
    def scan(path):return measured if Path(path) in (root,peer) else 0
    free=1024**3+3096*1024**2-measured
    assert op.check_budget(release,quota_free=lambda:free,scan=scan,active_index=1)==measured
    with pytest.raises(ValueError,match='quota'):
        op.check_budget(release,quota_free=lambda:free-1,scan=scan,active_index=1)
    measured+=1
    with pytest.raises(ValueError,match='contingency'):
        op.check_budget(release,quota_free=lambda:10**20,scan=scan,active_index=1)


def test_full_case_authority_window_refuses_short_grant_and_keeps_exact_deadline(tmp_path,monkeypatch):
    from z1_thirty_evaluation023 import operations as op, records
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
    from z1_thirty_evaluation023 import operations as op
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
    from z1_thirty_evaluation023 import operations as op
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
    from z1_thirty_evaluation023 import operations as op
    from z1_thirty_evaluation023.release import LIMITS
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
    from z1_thirty_evaluation023 import operations as op
    from z1_thirty_evaluation023.release import LIMITS
    root=tmp_path.resolve();(root/'outputs').mkdir();(root/'outputs'/'unknown.raw').write_bytes(b'x')
    scan=lambda path:sum(p.stat().st_size for p in Path(path).rglob('*') if p.is_file())
    release=dict(root=str(root),limits=LIMITS)
    with pytest.raises(ValueError,match='unknown case'):
        op.check_budget(release,quota_free=lambda:10**20,scan=scan,active_index=1)
    (root/'outputs'/'unknown.raw').unlink()
    with (root/'control.bin').open('wb') as stream:stream.truncate(64*1024**2+1)
    with pytest.raises(ValueError,match='control'):
        op.check_budget(release,quota_free=lambda:10**20,scan=scan,active_index=1)
