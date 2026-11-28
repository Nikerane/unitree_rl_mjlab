"""Pure recovery allocation/commitment fixtures; no jobs/models/physics."""
import importlib
import json
import os
from pathlib import Path
import sys
import pytest
W=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(W/'scripts'))
MIB=1024**2


def test_fresh_scope_never_credits_failed_training_or_old_evaluation_usage():
    q=importlib.import_module('z1_training_recovery024.quota')
    # Full7936+3096 + single1024 floor +2048 spare + remaining external1036.
    expected=(7936+3096+1024+2048+1036)*MIB
    assert q.required_free(training_used=0,evaluation_used=0,external_used=500*MIB)==expected
    assert q.required_free(training_used=100*MIB,evaluation_used=20*MIB,external_used=600*MIB)==expected-220*MIB
    with pytest.raises(ValueError,match='HOLD'):
        q.admit(actual_free=7508004331,training_used=0,evaluation_used=0,external_used=445442862)


def test_planned_external_growth_does_not_steal_the_recovery_commitment():
    from z1_training_recovery024 import quota as q
    required=q.required_free(training_used=0,evaluation_used=0,external_used=0)
    # Legitimate planned600MiB growth reduces free and remaining reserve equally.
    assert q.admit(actual_free=required-600*MIB,training_used=0,evaluation_used=0,external_used=600*MIB)==required-600*MIB
    with pytest.raises(ValueError,match='HOLD'):
        q.admit(actual_free=required-600*MIB-1,training_used=0,evaluation_used=0,external_used=600*MIB)


@pytest.fixture
def proposal():
    from z1_training_recovery024.release import build_release
    d=W/'.superpowers/sdd'
    return build_release((d/'2026-10-30-z1-training-cache-repair022/release-manifest.json').read_bytes(),
        (d/'2026-10-31-z1-training-evaluation-goal023/failure-investigation024/operations-recovery-inventory024.json').read_bytes())


def test_all_slots_schedule_exactly26_fresh_and_never_retrain_retained(proposal):
    from z1_training_recovery024.worker import slot_plan
    plans=[slot_plan(proposal,i)for i in range(9)]
    fresh=[i for p in plans for i in p['trained_here']]
    retained=[i for p in plans for i in p['retained_verified']]
    assert len(fresh)==26 and len(set(fresh))==26
    assert retained==[0,12,16,20] and not set(fresh)&set(retained)
    assert plans[0]=={'trained_here':[1,2,3],'retained_verified':[0]}
    assert plans[6]=={'trained_here':[24,25],'retained_verified':[]}


def test_no_grant_or_missing_explicit_user_approval_is_not_authority(proposal,tmp_path,monkeypatch):
    from z1_training_recovery024 import operations as o,quota
    with pytest.raises(ValueError,match='grant'):
        o.validate_grant(proposal,{},now=100)
    monkeypatch.setattr(quota,'EXTERNAL_ROOT',str(tmp_path/'external'))
    monkeypatch.setattr(o,'ROOT',str(tmp_path))
    (tmp_path/'external'/'configs').mkdir(parents=True)
    paths={'package_manifest_ref':tmp_path/'package.json','user_approval_ref':tmp_path/'approval.json',
           'qualification_recipe_ref':tmp_path/'recipe.json','external_budget_ref':tmp_path/'external-budget.json'}
    for p in paths.values():p.write_text('{}')
    paths['qualification_recipe_ref'].write_bytes((W/'.superpowers/sdd/2026-10-30-z1-training-cache-repair022/release-qualification-recipe022.json').read_bytes())
    paths['external_budget_ref'].write_text('{"max_new_remote_storage_gib":1.5}')
    monkeypatch.setattr(o,'EXTERNAL_BUDGET_SHA',o.sha_file(paths['external_budget_ref']))
    grant=dict(schema='z1_training_recovery_grant024',owner='root',scope='fresh26_retain4_full500',
        release_sha256=o.digest(proposal),issued_epoch=50,expires_epoch=10000,
        **{key:o.reference(p)for key,p in paths.items()})
    with pytest.raises(ValueError,match='explicit user'):
        o.validate_grant(proposal,grant,now=100)
    approval=dict(schema='z1_training_recovery_user_approval024',status='EXPLICIT_USER_APPROVAL',
        recovery_release_sha256=o.digest(proposal),replacement_indices=[1,4,8,13,17,21],
        fresh_indices=[i for i in range(30)if i not in(0,12,16,20)],user_message_ref='fixture-only-not-authority')
    paths['user_approval_ref'].write_bytes(o.canonical(approval));grant['user_approval_ref']=o.reference(paths['user_approval_ref'])
    o.validate_grant(proposal,grant,now=100)
    with pytest.raises(ValueError,match='expired'):
        o.validate_grant(proposal,grant,now=10000)
    approval['replacement_indices'].pop();paths['user_approval_ref'].write_bytes(o.canonical(approval));grant['user_approval_ref']=o.reference(paths['user_approval_ref'])
    with pytest.raises(ValueError,match='six'):
        o.validate_grant(proposal,grant,now=100)


def test_claim_fsync_failure_stays_consumed_and_cache_home_is_preserved(tmp_path,monkeypatch):
    from z1_training_recovery024 import operations as o
    monkeypatch.setattr(os,'fsync',lambda fd:(_ for _ in()).throw(OSError('fsync fixture')))
    p=tmp_path/'claim.json'
    with pytest.raises(OSError)as caught:o.write_once(p,{'fixture':'claim'})
    assert caught.value.claim_consumed and p.exists()
    with pytest.raises(FileExistsError):o.write_once(p,{'fixture':'again'})
    env=o.private_environment(tmp_path/'private',{'HOME':'/original','PYTHONPATH':'ambient'})
    assert env['HOME']=='/original' and 'PYTHONPATH'not in env
    assert env['TORCH_EXTENSIONS_DIR']==str(tmp_path/'private'/'cache')
    o.verify_private(tmp_path/'private',env)


def test_cleanup_alarm_survives_term_and_blocks_persistence_after_exception():
    import signal
    from z1_training_recovery024.operations import Signals,ConsumedFailure,SupervisorInterrupted
    previous={s:signal.getsignal(s)for s in(signal.SIGTERM,signal.SIGINT,signal.SIGALRM)}
    with Signals(1000)as guard:
        with pytest.raises(SupervisorInterrupted):guard.stop(signal.SIGTERM,None)
        alarm=signal.getsignal(signal.SIGALRM)
        assert callable(alarm)
        with pytest.raises(TimeoutError):alarm(signal.SIGALRM,None)
        with pytest.raises(ConsumedFailure):guard.live()
    assert {s:signal.getsignal(s)for s in previous}==previous
    assert signal.getitimer(signal.ITIMER_REAL)==(0.,0.)


def test_late_headroom_exact_boundary_and_commands():
    from z1_training_recovery024 import operations as o
    o.require_window({'expires_epoch':8320},now=1000)
    with pytest.raises(ValueError,match='HOLD_UNCLAIMED'):o.require_window({'expires_epoch':8319.99},now=1000)
    assert o.parent_command(None)[-1]=='qualify'
    assert o.parent_command(4)[-3:]==['slot','--slot','4']
    assert o.child_command('/fixture.json','a'*64)[1:4]==['-B','-I','-S']


def test_external_symlink_layout_uses_ceph_bytes_and_exact_quota_identity():
    from z1_training_recovery024 import quota as q
    calls=[]
    def get(path,key):
        calls.append((path,key))
        return b'445442862'if key=='ceph.dir.rbytes'and path==q.EXTERNAL_ROOT else str(100*1024**3).encode()if key=='ceph.quota.max_bytes'else b'99866178069'
    assert q.external_usage(getxattr=get)==445442862
    assert q.ceph_free(getxattr=get)==7508004331
    assert calls[0]==(q.EXTERNAL_ROOT,'ceph.dir.rbytes')


def test_disjoint_namespace_accounting_charges_all_peers_and_samples_free_last(tmp_path,monkeypatch):
    from z1_training_recovery024 import quota as q
    root=(tmp_path/'new').resolve();future=(tmp_path/'eval').resolve();root.mkdir();future.mkdir()
    monkeypatch.setattr(q,'ROOT',str(root));monkeypatch.setattr(q,'EVALUATION_ROOT',str(future))
    cells=[]
    for i in range(30):
        cells.append(dict(index=i,category='retained_completed'if i in(0,12,16,20)else'genuinely_unstarted',
            output=str(root/'outputs'/f'cell-{i:02d}'),private=str(root/'private'/f'cell-{i:02d}')))
    limits=dict(output_bytes=128*MIB,private_bytes=96*MIB,reserve_bytes=256*MIB,qualification_bytes=512*MIB,control_bytes=384*MIB)
    release=dict(root=str(root),evaluation_root=str(future),cells=cells,limits=limits)
    peer=root/'outputs'/'cell-01';peer.mkdir(parents=True)
    with(peer/'failed.raw').open('wb')as f:f.truncate(128*MIB+100)
    own=root/'outputs'/'cell-02';own.mkdir();(own/'ok').write_bytes(b'owned')
    (root/'control').write_bytes(b'c');(future/'staged').write_bytes(b'future')
    order=[]
    def scan(path):
        order.append(str(path));return sum(p.stat().st_size for p in Path(path).rglob('*')if p.is_file())
    def free():order.append('FRESH_FREE');return 10**20
    r=q.check(release,scan=scan,quota_free=free,other_usage=lambda:445442862,active=2)
    assert r['training_used']==128*MIB+106 and r['evaluation_used']==6 and order[-1]=='FRESH_FREE'
    with pytest.raises(ValueError,match='own output'):
        q.check(release,scan=scan,quota_free=free,other_usage=lambda:0,active=1)
    (root/'outputs'/'cell-00').mkdir()
    with pytest.raises(ValueError,match='retained'):
        q.check(release,scan=scan,quota_free=free,other_usage=lambda:0,active=2)


@pytest.fixture
def fake_run(tmp_path,monkeypatch):
    import threading,time,types
    from z1_training_recovery024 import operations as o,worker as w
    root=tmp_path.resolve();(root/'qualification').mkdir();(root/'claims').mkdir();(root/'intents').mkdir()
    monkeypatch.setattr(w,'ROOT',str(root));monkeypatch.setattr(w,'execution_contract',lambda *args:{'fixture':'execution'})
    monkeypatch.setattr(o,'validate_grant',lambda *args,**kwargs:None);monkeypatch.setattr(o,'verify_source',lambda *args,**kwargs:None)
    release={'fixture':'release'};grant={'expires_epoch':time.time()+100000}
    gate=dict(name='validate_rewards',pass_markers=['CANONICAL GATE PASS'],declared_contexts={'fixture':True})
    state=types.SimpleNamespace(mode='ok',started=0,cleaned=0,done=False,stop=threading.Event(),budgets=[],grant=grant,release=release,poll_times=[],armings=[])
    class Guard:
        allocation_deadline=time.monotonic()+10000
        def arm(self,seconds):self.armed=seconds;state.armed=seconds;state.armings.append(seconds)
        def live(self):pass
        def cleanup(self):pass
    class Child:
        def __init__(self):
            pairs=[os.pipe(),os.pipe()]
            if state.mode=='noeof':state.heldfd=os.dup(pairs[0][1])
            self.p=types.SimpleNamespace(stdout=os.fdopen(pairs[0][0],'rb',buffering=0),stderr=os.fdopen(pairs[1][0],'rb',buffering=0))
            def write():
                try:
                    body=b'CANONICAL GATE PASS\n'if state.mode!='logcap'else b'x'*(16*MIB+1)
                    for fd in(pairs[0][1],pairs[1][1]):os.set_blocking(fd,False)
                    while body and not state.stop.is_set():
                        try:n=os.write(pairs[0][1],body[:65536]);body=body[n:]
                        except BlockingIOError:time.sleep(.001)
                    if state.mode=='signal':
                        import signal
                        os.kill(os.getpid(),signal.SIGTERM)
                    if state.mode=='rawburst':
                        with(root/'qualification'/'validate_rewards'/'burst.tmp').open('wb')as f:f.truncate(16*MIB+1)
                    if state.mode=='privateburst':
                        with(root/'qualification'/'validate_rewards-private'/'tmp'/'burst.tmp').open('wb')as f:f.truncate(128*MIB+1)
                    if state.mode=='stall':
                        while not state.stop.is_set():time.sleep(.001)
                finally:
                    os.close(pairs[0][1]);os.close(pairs[1][1]);state.done=True
            self.thread=threading.Thread(target=write);self.thread.start()
        def poll(self):
            state.poll_times.append(getattr(state,'virtual_tick',None))
            return (7 if state.mode=='nonzero'else 0)if state.done or state.mode in('lateexit','latefinish')else None
    class Runner:
        def start(self,command,env,stdout,stderr):
            state.started+=1
            out=root/'qualification'/'validate_rewards'
            intent=o.read_json(command[-3]);pin=command[-1]
            o.write_once(out/'child-result.json',dict(status='GATE_EXIT_ZERO',release_sha256=o.digest(release),execution_contract_sha256=o.digest({'fixture':'execution'}),intent_sha256=pin,nonce=intent['nonce'],parent=intent['parent'],allocation=intent['allocation'],execution_timing=dict(started_epoch=intent['issued_epoch'],finished_epoch=intent['deadline_epoch']+(.01 if state.mode=='latefinish'else -.01)if state.mode in('lateexit','latefinish')else intent['issued_epoch'])))
            o.write_once(root/'claims'/'gate-validate_rewards.child.json',dict(schema='z1_recovery_child024',identity=dict(pid=345,startticks='123'),parent=intent['parent'],argv=command,intent_sha256=pin,release_sha256=o.digest(release),nonce=intent['nonce']))
            (out/'compiler-options.json').write_bytes(b'{}')
            o.write_once(out/'gpu-runtime.json',dict(logical_device=0,gpu_uuid='GPU-12345678-1234-1234-1234-123456789abc'))
            return Child()
    def cleanup(child):
        state.cleaned+=1;state.stop.set();child.thread.join(2)
        if state.mode=='cleanupfail':raise ValueError('owned cleanup uncertainty fixture')
    scan=lambda p:sum(q.stat().st_size for q in Path(p).rglob('*')if q.is_file())
    processes=types.SimpleNamespace(tree_bytes=scan,_cleanup=cleanup)
    compiler=types.SimpleNamespace(verify_receipt=lambda *args:None);state.compiler=compiler
    def budget(active,**kwargs):state.budgets.append(active)
    def run(guard=None,**kwargs):return w.run_one(release,grant,slot=None,index=None,gate=gate,parent={'fixture':True},allocation={'gpu_uuid':'GPU-12345678-1234-1234-1234-123456789abc'},
        runner=Runner(),processes=processes,compiler=compiler,artifacts=None,guard=guard or Guard(),budget=kwargs.pop("budget_override",budget),**kwargs)
    return state,run,root


def test_owned_gate_success_is_sealed_once_and_second_invocation_refuses(fake_run):
    state,run,root=fake_run
    result=run()
    assert result['status']=='PASS_GATE'and state.started==1 and state.cleaned==1
    assert result['stderr']['size']==0
    with pytest.raises(ValueError,match='consumed'):run()
    assert state.started==1 and(root/'claims'/'gate-validate_rewards.json').exists()


@pytest.mark.parametrize('mode',['nonzero','logcap'])
def test_owned_gate_failure_stops_no_retry_and_preserves_claim(fake_run,mode):
    from z1_training_recovery024.operations import ConsumedFailure
    state,run,root=fake_run;state.mode=mode
    with pytest.raises(ConsumedFailure):run()
    assert state.started==1 and state.cleaned>=1 and(root/'claims'/'gate-validate_rewards.json').exists()
    final=json.loads((root/'qualification'/'validate_rewards'/'supervisor-terminal.json').read_text())
    assert final['status']=='FAILED_NO_RETRY'and final['retry']is False


def test_owned_case_timeout_cleans_without_another_attempt(fake_run):
    from z1_training_recovery024.operations import ConsumedFailure
    state,run,root=fake_run;state.mode='stall'
    # Keep the allocation precheck valid, then force elapsed720s expiration.
    ticks=iter([0,0,0,0,0,0,800])
    with pytest.raises(ConsumedFailure,match='deadline'):run(clock=lambda:next(ticks,800))
    assert state.cleaned==1 and state.stop.is_set()


def test_batch_scope_and_no_scheduler_control_in_worker():
    import ast
    p=W/'scripts/z1_training_recovery024'
    for name,time in [('qualification','00:45:00'),('training','09:00:00')]:
        body=(p/(name+'.sbatch')).read_text()
        assert '--gres=gpu:1'in body and '--cpus-per-task=4'in body and '--mem=32768M'in body
        assert '--time='+time in body and '--no-requeue'in body and 'srun'in body
        assert 'sbatch 'not in body and '--array'not in body and 'GIT_PYTHON_REFRESH=quiet'in body
    tree=ast.parse((p/'worker.py').read_text())
    assert not any(isinstance(n,ast.Constant)and isinstance(n.value,str)and n.value in('sbatch','scancel','scontrol')for n in ast.walk(tree))


def test_late_case_refuses_before_consumption_or_execution(fake_run):
    state,run,root=fake_run;state.grant['expires_epoch']=1800
    before=set(root.rglob('*'))
    with pytest.raises(ValueError,match='HOLD_UNCLAIMED'):run(wall=lambda:1000)
    assert state.started==0 and set(root.rglob('*'))==before


def test_direct_child_bad_parent_refuses_before_source_or_scientific_imports(tmp_path,monkeypatch):
    from z1_training_recovery024 import worker as w,operations as o
    import time
    path=tmp_path/'intent.json';out=tmp_path/'out';private=tmp_path/'private';claim=tmp_path/'claim.json'
    c={'index':1};release={'cells':[{},c]};now=time.time()
    intent=dict(schema='z1_recovery_intent024',release=release,grant={},index=1,slot=0,gate=None,
        execution_contract_sha256='fixture',parent={'pid':12,'startticks':'1','argv':o.parent_command(0)},
        allocation={},nonce='a'*32,issued_epoch=now,deadline_epoch=now+7200,output=str(out),private=str(private),
        claim_ref={},child_argv=o.child_command(path,'INTENT_SHA256'))
    o.write_once(path,intent);pin=o.sha_file(path)
    monkeypatch.setattr(o,'validate_grant',lambda *args,**kwargs:None);monkeypatch.setattr(o,'verify_package',lambda *args:None)
    monkeypatch.setattr(w,'fresh_cells',lambda *args:[c]);monkeypatch.setattr(w,'_paths',lambda *args:('cell-01',out,private,claim,path))
    monkeypatch.setattr(o,'argv',lambda pid:o.child_command(path,pin))
    monkeypatch.setattr(o,'identity',lambda pid:{'pid':12,'startticks':'2'})
    monkeypatch.setattr(o,'verify_source',lambda *args,**kwargs:pytest.fail('source import reached before parent admission'))
    with pytest.raises(ValueError,match='parent'):w.execute_child(path,pin)
    assert not out.exists()and not claim.exists()


def test_gpu_receipt_compares_uuid_identity_not_letter_case():
    from z1_training_recovery024 import worker as w
    w.verify_gpu_record({'logical_device':0,'gpu_uuid':'GPU-12345678-1234-1234-1234-123456789abc'},
                        {'gpu_uuid':'GPU-12345678-1234-1234-1234-123456789ABC'})
    with pytest.raises(ValueError):w.verify_gpu_record({'logical_device':False,'gpu_uuid':'GPU-12345678-1234-1234-1234-123456789abc'},
                        {'gpu_uuid':'GPU-12345678-1234-1234-1234-123456789abc'})


@pytest.mark.parametrize('mode',['rawburst','privateburst','cleanupfail'])
def test_own_finalization_private_or_cleanup_failure_is_consumed_no_retry(fake_run,mode):
    from z1_training_recovery024.operations import ConsumedFailure
    state,run,root=fake_run;state.mode=mode
    with pytest.raises(ConsumedFailure):run()
    assert state.started==1 and state.cleaned>=1
    assert(root/'claims'/'gate-validate_rewards.json').exists()
    assert not any(p.name=='final.json'for p in root.rglob('*'))


def test_term_then_cleanup_alarm_during_fsync_stops_new_terminal_writes(fake_run,monkeypatch):
    import signal
    from z1_training_recovery024 import operations as o
    state,run,root=fake_run;state.mode='signal'
    initial={s:signal.getsignal(s)for s in(signal.SIGTERM,signal.SIGINT,signal.SIGALRM)}
    fsync=os.fsync;write=o.write_once;observed=[];terminals=[]
    def interrupted(fd):
        if state.cleaned:
            handler=signal.getsignal(signal.SIGALRM);observed.append(handler)
            handler(signal.SIGALRM,None)
        return fsync(fd)
    def track(path,value,**kwargs):
        if Path(path).name=='supervisor-terminal.json':terminals.append(str(path))
        return write(path,value,**kwargs)
    monkeypatch.setattr(os,'fsync',interrupted);monkeypatch.setattr(o,'write_once',track)
    with o.Signals(10000)as guard:
        with pytest.raises(o.ConsumedFailure):run(guard=guard)
    assert len(observed)==1 and callable(observed[0])and terminals==[]
    assert(root/'claims'/'gate-validate_rewards.json').exists()
    assert {s:signal.getsignal(s)for s in initial}==initial


def test_future_evaluation_total_cap_is_not_offset_by_old_materialization(tmp_path,monkeypatch):
    from z1_training_recovery024 import quota as q
    root=tmp_path.resolve();future=str(root/'future')
    monkeypatch.setattr(q,'ROOT',str(root));monkeypatch.setattr(q,'EVALUATION_ROOT',future)
    release=dict(root=str(root),evaluation_root=future,cells=[],limits=dict(reserve_bytes=256*MIB,qualification_bytes=512*MIB,control_bytes=384*MIB))
    scan=lambda path:q.EVALUATION+1 if str(path)==future else 0
    with pytest.raises(ValueError,match='total cap'):
        q.check(release,scan=scan,quota_free=lambda:10**20,other_usage=lambda:1536*MIB)


def test_external_root_removal_returns_full_pending_cap_without_false_admission_failure():
    from z1_training_recovery024 import quota as q
    def missing(path,key):raise FileNotFoundError('known completed owner removed root')
    assert q.external_usage(getxattr=missing)==0
    def denied(path,key):raise PermissionError('uncertain accounting')
    with pytest.raises(PermissionError):q.external_usage(getxattr=denied)
    before=q.required_free(training_used=0,evaluation_used=0,external_used=600*MIB)
    after=q.required_free(training_used=0,evaluation_used=0,external_used=0)
    assert after-before==600*MIB
    assert q.admit(actual_free=before+600*MIB,training_used=0,evaluation_used=0,external_used=0)==after


def test_gate_claim_fsync_failure_is_consumed_before_any_child_or_output(fake_run,monkeypatch):
    from z1_training_recovery024.operations import ConsumedFailure
    state,run,root=fake_run
    monkeypatch.setattr(os,'fsync',lambda fd:(_ for _ in()).throw(OSError('claim durability fixture')))
    with pytest.raises(ConsumedFailure):run()
    assert state.started==0 and(root/'claims'/'gate-validate_rewards.json').exists()
    assert not(root/'qualification'/'validate_rewards').exists()


def test_external_root_symlink_is_not_an_accounting_fallback(tmp_path,monkeypatch):
    from z1_training_recovery024 import quota as q
    target=tmp_path/'real';target.mkdir();alias=tmp_path/'alias';alias.symlink_to(target,target_is_directory=True)
    monkeypatch.setattr(q,'EXTERNAL_ROOT',str(alias))
    with pytest.raises(ValueError,match='symlink'):q.external_usage(getxattr=lambda *args: b'0')


def test_recorded_mixed_slot_seals_grant_and_allocation_are_exactly_joined():
    import copy
    from z1_training_recovery024 import worker as w,operations as o
    release={'fixture':'release'};grant={'issued_epoch':50,'expires_epoch':50000}
    allocation=dict(slurm_job_id='1234',gpu_uuid='GPU-12345678-1234-1234-1234-123456789abc',cuda_visible_devices='0',hostname='gn1234')
    parent=dict(pid=123,startticks='10',argv=o.parent_command(0))
    claim=dict(schema='z1_recovery_slot_claim024',release_sha256=o.digest(release),grant_sha256=o.digest(grant),
        allocation=allocation,parent=parent,nonce='a'*32,issued_epoch=150)
    current=dict(slot=0,status='COMPLETE_MIXED_PRODUCERS',trained_here=[1,2,3],retained_verified=[0],cells=[{'artifacts':{'seal':'actual'}}])
    actual=dict(current,schema='z1_recovery_slot_final024',release_sha256=o.digest(release),grant_sha256=o.digest(grant),
        allocation=allocation,parent=parent,retry=False,started_epoch=100,finished_epoch=200,elapsed_seconds=100,slurm_end_epoch=40000)
    w.validate_slot_final(release,grant,0,actual,current,claim)
    for kind in('seal','allocation','grant','clock'):
        bad=copy.deepcopy(actual)
        if kind=='seal':bad['cells'][0]['artifacts']['seal']='tampered'
        elif kind=='allocation':bad['allocation']['slurm_job_id']='999'
        elif kind=='grant':bad['grant_sha256']='a'*64
        else:bad['finished_epoch']=50001
        with pytest.raises(ValueError):w.validate_slot_final(release,grant,0,bad,current,claim)


def test_retained_original_failed_final_uses_actual_captured_status_and_ref(proposal,monkeypatch):
    import copy
    from z1_training_recovery024 import worker as w,operations as o
    capture=json.loads((W/'.superpowers/sdd/2026-10-31-z1-training-evaluation-goal023/failure-investigation024/operations-capture024.json').read_text())
    row=capture['slot_finals']['0'];actual=copy.deepcopy(row['value']);seen=[]
    monkeypatch.setattr(w,'verify_ref',lambda ref:seen.append(ref))
    monkeypatch.setattr(o,'read_json',lambda path:actual)
    ref=w.retained_failed_slot_reference(proposal,0)
    assert ref['sha256']==row['sha256']and ref['size']==row['metadata']['size']and seen==[ref]
    actual['status']='COMPLETE'
    with pytest.raises(ValueError,match='original failed-slot'):w.retained_failed_slot_reference(proposal,0)


def test_case_success_has_no_fallible_accounting_after_durable_pass(fake_run,monkeypatch):
    from z1_training_recovery024 import operations as o
    state,run,root=fake_run
    terminal=root/'qualification'/'validate_rewards'/'supervisor-terminal.json'
    def budget(active,**kwargs):
        if terminal.exists():raise ValueError('quota sampled after terminal')
        state.budgets.append(kwargs)
    # The terminal bytes must be checked before success is made durable.
    result=run(budget_override=budget)
    assert result['status']=='PASS_GATE'
    assert any(str(terminal)in row.get('pending',{})for row in state.budgets)


def test_strict_actual_slurm_end_and_last_case_sealing_headroom(monkeypatch):
    from z1_training_recovery024 import operations as o
    assert o.slurm_remaining(32400,environ={'SLURM_JOB_END_TIME':'10000'},now=9000)==1000
    for env in ({},{'SLURM_JOB_END_TIME':'unknown'},{'SLURM_JOB_END_TIME':'8999'}):
        with pytest.raises(ValueError):o.slurm_remaining(32400,environ=env,now=9000)
    o.require_allocation_window(9130,now=1000,seconds=7200,seal_seconds=600)
    with pytest.raises(ValueError,match='HOLD_UNCLAIMED'):
        o.require_allocation_window(9129.99,now=1000,seconds=7200,seal_seconds=600)


@pytest.fixture
def mixed_receipts(tmp_path,monkeypatch,proposal,request):
    import copy,types,time
    from z1_training_recovery024 import worker as w,operations as o
    options=getattr(request,'param',{});base=int(time.time())-1000 if options.get('live')else 0
    root=tmp_path.resolve()
    for name in('claims','intents','outputs','private','qualification','slots'):(root/name).mkdir()
    monkeypatch.setattr(w,'ROOT',str(root))
    release={'limits':dict(output_bytes=128*MIB,private_bytes=96*MIB),'cells':[dict(index=c['index'],slot=c['slot'],reference_index=c['reference_index'],
        category=c['category'],output=str(root/'outputs'/f'cell-{c["index"]:02d}'),
        private=str(root/'private'/f'cell-{c["index"]:02d}'))for c in proposal['cells']]}
    grant={'issued_epoch':base+50,'expires_epoch':base+100000,'external_budget_ref':{'fixture':'immutable copy'}}
    execution={'fixture':'fixed fresh execution contract'}
    monkeypatch.setattr(w,'execution_contract',lambda *args:execution)
    monkeypatch.setattr(w,'fresh_cells',lambda release,slot=None:[c for c in release['cells']if c['index']not in(0,12,16,20)and(slot is None or c['slot']==slot)])
    monkeypatch.setattr(w,'retained_failed_slot_reference',lambda *args:None)
    monkeypatch.setattr(o,'validate_grant',lambda *args,**kwargs:None)
    gates=[dict(name=n,pass_markers=['FRESH PASS'],declared_contexts={'canonical':True})for n in('validate_rewards','verify_contact_sensor','verify_reward_setup')]
    monkeypatch.setattr(w,'recipe',lambda grant:{'gates':gates})
    artifacts=types.SimpleNamespace(validate_split_reference=lambda *args:None)
    def seal_cell(release,i,**kwargs):return {'artifacts':{'index':i,'seal':'recomputed actual'},'producer':{'index':i}}
    monkeypatch.setattr(w.sealer,'seal_cell',seal_cell)
    def seal_slot(release,slot,**kwargs):return dict(slot=slot,status='COMPLETE_MIXED_PRODUCERS',**w.slot_plan(release,slot),cells=[seal_cell(release,c['index'])for c in release['cells']if c['slot']==slot])
    monkeypatch.setattr(w.sealer,'seal_slot',seal_slot)
    checked=[]
    def all30(release,cells,**kwargs):
        assert [c['index']for c in cells]==list(range(30));checked.append(30)
    monkeypatch.setattr(w.sealer,'validate_whole30_initial_matching',all30)
    def verify_compiler(contract,name,output,private):
        o.need(o.read_json(Path(output)/'compiler-options.json')==dict(manifest_sha256=o.digest(contract),case=name,private=str(private)),'compiler receipt differs')
    compiler=types.SimpleNamespace(verify_receipt=verify_compiler)
    monkeypatch.setattr(o,'verify_source',lambda *args,**kwargs:(artifacts,None,compiler))
    def parent(slot):return dict(pid=100+(9 if slot is None else slot),startticks='123',argv=o.parent_command(slot))
    def allocation(slot):return dict(slurm_job_id=str(10000+(9 if slot is None else slot)),gpu_uuid='GPU-12345678-1234-1234-1234-123456789abc',cuda_visible_devices='0',hostname='gn1234')
    def make_case(index,slot,gate=None):
        name,out,private,claim_path,intent_path=w._paths(release,index,gate)
        out.mkdir();private.mkdir()
        issue=base+(200+20*index+(2000 if slot is not None and slot>=6 else 0) if index is not None else 120+gates.index(gate)*20)
        nonce=f'{1+(index if index is not None else 30+gates.index(gate)):032x}'
        claim=dict(schema='z1_recovery_claim024',release_sha256=o.digest(release),grant_sha256=o.digest(grant),execution_contract_sha256=o.digest(execution),index=index,gate=None if gate is None else name,parent=parent(slot),allocation=allocation(slot),nonce=nonce,issued_epoch=issue)
        o.write_once(claim_path,claim)
        intent=dict(schema='z1_recovery_intent024',release=release,grant=grant,index=index,slot=slot,gate=gate,execution_contract_sha256=o.digest(execution),parent=parent(slot),allocation=allocation(slot),nonce=nonce,issued_epoch=issue,deadline_epoch=issue+(720 if gate else 7200),output=str(out),private=str(private),claim_ref=o.reference(claim_path),child_argv=o.child_command(intent_path,'INTENT_SHA256'))
        o.write_once(intent_path,intent);pin=o.sha_file(intent_path)
        child_path=root/'claims'/((name if gate is None else'gate-'+name)+'.child.json')
        o.write_once(child_path,dict(schema='z1_recovery_child024',identity=dict(pid=1000+(index or 0),startticks='456'),parent=parent(slot),argv=o.child_command(intent_path,pin),intent_sha256=pin,release_sha256=o.digest(release),nonce=nonce))
        result=dict(status='GATE_EXIT_ZERO'if gate else'COMPLETE',index=index,release_sha256=o.digest(release),execution_contract_sha256=o.digest(execution),intent_sha256=pin,nonce=nonce,parent=parent(slot),allocation=allocation(slot),execution_timing=dict(started_epoch=issue+1,finished_epoch=issue+2))
        if gate:result.pop('index')
        o.write_once(out/'child-result.json',result)
        o.write_once(out/'gpu-runtime.json',dict(logical_device=0,gpu_uuid=allocation(slot)['gpu_uuid']))
        o.write_once(out/'compiler-options.json',dict(manifest_sha256=o.digest(execution),case=name,private=str(private)))
        (out/'stdout.log').write_text('FRESH PASS');(out/'stderr.log').write_text('')
        refs=dict(child=o.reference(child_path),child_result=o.reference(out/'child-result.json'),gpu=o.reference(out/'gpu-runtime.json'),compiler=o.reference(out/'compiler-options.json'))
        o.commit_terminal(out/'supervisor-terminal.json',dict(schema='z1_recovery_case_terminal024',status='PASS',name=name,index=index,error=None,release_sha256=o.digest(release),grant_sha256=o.digest(grant),execution_contract_sha256=o.digest(execution),intent=o.reference(intent_path),exit_code=0,retry=False,records=refs,finished_epoch=issue+3),types.SimpleNamespace(live=lambda:None))
        if gate:return dict(name=name,status='PASS_GATE',declared_contexts=gate['declared_contexts'],stdout=o.reference(out/'stdout.log'),stderr=o.reference(out/'stderr.log'),compiler=refs['compiler'],child_result=refs['child_result'])
        o.write_once(out/'train-complete.json',dict(schema='z1_recovery_train_complete024',status='COMPLETE',index=index,release_sha256=o.digest(release),execution_contract_sha256=o.digest(execution),artifacts=seal_cell(release,index)['artifacts']))
    def make_final(slot,current):
        folder=root/'qualification'if slot is None else root/'slots'/f'slot-{slot}'
        folder.mkdir(exist_ok=True)
        path=root/'claims'/('qualification.json'if slot is None else f'slot-{slot}.json')
        o.write_once(path,dict(schema='z1_recovery_slot_claim024',release_sha256=o.digest(release),grant_sha256=o.digest(grant),parent=parent(slot),allocation=allocation(slot),issued_epoch=base+(110 if slot is None else 2110 if slot>=6 else 210),nonce='a'*32))
        value=dict(current,schema='z1_recovery_slot_final024',release_sha256=o.digest(release),grant_sha256=o.digest(grant),parent=parent(slot),allocation=allocation(slot),claim_ref=o.reference(path),started_epoch=base+(100 if slot is None else 2100 if slot>=6 else 200),finished_epoch=base+(190 if slot is None else 4000 if slot>=6 else 2000),elapsed_seconds=90 if slot is None else 1900,retry=False,slurm_end_epoch=base+40000)
        o.commit_terminal(folder/'final.json',value,types.SimpleNamespace(live=lambda:None))
    results=[make_case(None,None,g)for g in gates];make_final(None,dict(status='PASS_FRESH_Q3',gates=results))
    for c in release['cells']:
        if c['index']not in(0,12,16,20):make_case(c['index'],c['slot'])
    for slot in range(9):make_final(slot,seal_slot(release,slot))
    if 'empty_slot'in options:
        import shutil
        slot=options['empty_slot']
        for c in release['cells']:
            if c['slot']==slot and c['index']not in(0,12,16,20):
                i=c['index'];shutil.rmtree(c['output']);shutil.rmtree(c['private'])
                for p in(root/'claims'/f'cell-{i:02d}.json',root/'claims'/f'cell-{i:02d}.child.json',root/'intents'/f'cell-{i:02d}.json'):p.unlink()
        shutil.rmtree(root/'slots'/f'slot-{slot}');(root/'claims'/f'slot-{slot}.json').unlink()
    return types.SimpleNamespace(root=root,release=release,grant=grant,artifacts=artifacts,compiler=compiler,checked=checked)


def test_whole_campaign_replays_actual_case_gpu_and_q3_receipts(mixed_receipts):
    from z1_training_recovery024 import worker as w,operations as o
    f=mixed_receipts
    audit=w.audit_whole_campaign(f.release,f.grant,frozen_artifacts=f.artifacts)
    assert len(audit['cells'])==30 and len(audit['producer_jobs'])==9 and f.checked==[30]
    path=f.root/'outputs'/'cell-01'/'gpu-runtime.json'
    value=o.read_json(path);value['gpu_uuid']='GPU-00000000-1234-1234-1234-123456789abc'
    path.write_bytes(o.canonical(value))
    with pytest.raises(ValueError):w.audit_whole_campaign(f.release,f.grant,frozen_artifacts=f.artifacts)


@pytest.mark.parametrize('kind',['claim','intent','child','terminal','Q3claim','Q3allocation','Q3parent','predecessorgrant'])
def test_mixed_whole_audit_and_predecessor_reject_join_tampering(mixed_receipts,kind):
    from z1_training_recovery024 import worker as w,operations as o
    f=mixed_receipts
    # The same successful predecessor path is used before admitting a B slot.
    w.predecessor(f.release,f.grant,6,f.artifacts,f.compiler)
    paths={'claim':f.root/'claims'/'cell-01.json','intent':f.root/'intents'/'cell-01.json',
        'child':f.root/'claims'/'cell-01.child.json','terminal':f.root/'outputs'/'cell-01'/'supervisor-terminal.json',
        'Q3claim':f.root/'claims'/'qualification.json','Q3allocation':f.root/'qualification'/'final.json',
        'Q3parent':f.root/'qualification'/'final.json','predecessorgrant':f.root/'slots'/'slot-0'/'final.json'}
    p=paths[kind];value=o.read_json(p)
    if kind in('claim','intent','child'):value['nonce']='b'*32
    elif kind=='terminal':value['status']='FAILED_NO_RETRY'
    elif kind=='Q3claim':value['grant_sha256']='f'*64
    elif kind=='Q3allocation':value['allocation']['slurm_job_id']='123456'
    elif kind=='Q3parent':value['parent']['pid']=99999
    else:value['grant_sha256']='f'*64
    p.write_bytes(o.canonical(value))
    with pytest.raises(ValueError):w.audit_whole_campaign(f.release,f.grant,frozen_artifacts=f.artifacts)
    if kind=='predecessorgrant':
        with pytest.raises(ValueError):w.predecessor(f.release,f.grant,6,f.artifacts,f.compiler)


def test_prospective_terminal_bytes_cannot_cross_own_or_global_caps(tmp_path,monkeypatch):
    from z1_training_recovery024 import quota as q
    root=tmp_path.resolve();future=root/'future';future.mkdir()
    monkeypatch.setattr(q,'ROOT',str(root));monkeypatch.setattr(q,'EVALUATION_ROOT',str(future))
    out=root/'outputs'/'cell-01';private=root/'private'/'cell-01';out.mkdir(parents=True);private.mkdir(parents=True)
    (out/'raw').write_bytes(b'12345')
    limits=dict(output_bytes=10,private_bytes=10,reserve_bytes=256*MIB,qualification_bytes=512*MIB,control_bytes=384*MIB)
    release=dict(root=str(root),evaluation_root=str(future),cells=[dict(index=0,category='retained_completed'),dict(index=1,category='fresh',output=str(out),private=str(private))],limits=limits)
    scan=lambda path:sum(p.stat().st_size for p in Path(path).rglob('*')if p.is_file())
    pending={str(out/'supervisor-terminal.json'):6}
    with pytest.raises(ValueError,match='own output'):
        q.check(release,scan=scan,quota_free=lambda:10**20,other_usage=lambda:0,active=1,pending=pending)
    q.check(release,scan=scan,quota_free=lambda:10**20,other_usage=lambda:0,active=1,pending={str(out/'supervisor-terminal.json'):5})
    with pytest.raises(ValueError,match='own output/private'):
        q.check_active(release,scan=scan,index=1,pending_bytes=6)
    # Prospective bytes are charged once: they reduce pending reserve and free by
    # the same amount, rather than manufacturing extra quota headroom.
    base=q.required_free(training_used=5,evaluation_used=0,external_used=0)
    q.check(release,scan=scan,quota_free=lambda:base,other_usage=lambda:0,active=1,pending={str(out/'supervisor-terminal.json'):5})
    with pytest.raises(ValueError,match='HOLD'):
        q.check(release,scan=scan,quota_free=lambda:base-1,other_usage=lambda:0,active=1,pending={str(out/'supervisor-terminal.json'):5})


def test_clock_advancing_before_claim_preserves_unclaimed_paths(fake_run):
    import types
    state,run,root=fake_run
    ticks=iter([0,9500])
    guard=types.SimpleNamespace(allocation_deadline=10000,arm=lambda seconds:None,live=lambda:None,cleanup=lambda:None)
    with pytest.raises(ValueError,match='HOLD_UNCLAIMED'):run(guard=guard,clock=lambda:next(ticks))
    assert state.started==0 and not(root/'claims'/'gate-validate_rewards.json').exists()


def test_drain_remains_frequent_while_global_checks_and_owned_poll_are_bounded(fake_run,monkeypatch):
    from z1_training_recovery024 import worker as w,operations as o
    state,run,root=fake_run;state.mode='stall';state.virtual_tick=0
    counts={'drain':0,'grant':0};original=w._drain;own=[];global_checks=[]
    def grant(*args,**kwargs):counts['grant']+=1
    monkeypatch.setattr(o,'validate_grant',grant)
    check=w.quota.check_active
    def active(*args,**kwargs):own.append(state.virtual_tick);return check(*args,**kwargs)
    monkeypatch.setattr(w.quota,'check_active',active)
    def budget(active,**kwargs):global_checks.append(state.virtual_tick)
    def drain(selector,logs,bytes,**kwargs):
        kwargs['timeout']=0;original(selector,logs,bytes,**kwargs);counts['drain']+=1
        if counts['drain']==1300:state.stop.set();state.done=True
    monkeypatch.setattr(w,'_drain',drain)
    def clock():state.virtual_tick+=.05;return state.virtual_tick
    assert run(clock=clock,budget_override=budget)['status']=='PASS_GATE'
    assert state.virtual_tick>65 and counts['grant']==2
    assert len(global_checks)==5 and 30<=global_checks[1]<30.6 and 60<=global_checks[2]<60.7
    for sequence in(own[:-2],state.poll_times):
        assert 63<=len(sequence)<=68
        assert all(.999<=b-a<=1.051 for a,b in zip(sequence,sequence[1:]))


def test_supervise_commits_complete_only_after_prospective_final_accounting(mixed_receipts,monkeypatch,tmp_path):
    import time,types
    from z1_training_recovery024 import worker as w,operations as o
    f=mixed_receipts;f.grant.update(issued_epoch=time.time()-50,expires_epoch=time.time()+100000,external_budget_ref={'fixture':'immutable copy'});root=tmp_path/'unissued-supervisor-fixture';root.mkdir();(root/'claims').mkdir();(root/'slots').mkdir()
    monkeypatch.setattr(w,'ROOT',str(root))
    final=root/'slots'/'slot-0'/'final.json';calls=[]
    def budget(*args,**kwargs):
        assert not final.exists(),'fallible quota check ran after COMPLETE commit'
        calls.append(kwargs);return {'fixture':'reserved'}
    monkeypatch.setattr(w.quota,'check',budget)
    monkeypatch.setattr(o,'verify_source',lambda *args,**kwargs:(f.artifacts,types.SimpleNamespace(tree_bytes=lambda path:0),f.compiler))
    monkeypatch.setattr(o,'verify_package',lambda *args:None)
    monkeypatch.setattr(o,'argv',lambda pid:o.parent_command(0))
    monkeypatch.setattr(o,'identity',lambda pid:dict(pid=123,startticks='456'))
    monkeypatch.setattr(os,'sched_getaffinity',lambda pid:{0,1,2,3},raising=False)
    monkeypatch.setenv('SLURM_JOB_ID','10000');monkeypatch.setenv('SLURM_JOB_END_TIME',str(int(time.time())+32400))
    source=w.importlib.import_module
    def importer(name):
        if name=='scripts.z1_timing_noise020.admission':return types.SimpleNamespace(validate_allocation=lambda **kwargs:None)
        return source(name)
    monkeypatch.setattr(w.importlib,'import_module',importer)
    monkeypatch.setattr(w,'qualification_proof',lambda *args:None)
    monkeypatch.setattr(w,'_paths',lambda release,index,gate:('fixture',root/f'output-{index}',root/f'private-{index}',root/f'claim-{index}',root/f'intent-{index}'))
    monkeypatch.setattr(w,'run_one',lambda *args,**kwargs:{'status':'COMPLETE'})
    result=w.supervise(f.release,f.grant,slot=0,allocation=dict(slurm_job_id='10000'),runner=object())
    assert result['status']=='COMPLETE_MIXED_PRODUCERS',result
    assert o.read_json(final)==result
    assert any(str(final)in c.get('pending',{})for c in calls)


def test_actual_slurm_wall_clock_is_rechecked_immediately_before_claim(fake_run):
    import types
    state,run,root=fake_run
    guard=types.SimpleNamespace(allocation_deadline=100000,slurm_end_epoch=2060,arm=lambda seconds:None,live=lambda:None,cleanup=lambda:None)
    wall=iter([1000,1050,1100])
    with pytest.raises(ValueError,match='HOLD_UNCLAIMED'):run(guard=guard,clock=lambda:0,wall=lambda:next(wall))
    assert state.started==0 and not(root/'claims'/'gate-validate_rewards.json').exists()


def test_slot_admission_reserves_all_cases_and_parent_finalization():
    from z1_training_recovery024 import operations as o
    assert o.slot_seconds(4,qualify=False)==29990
    assert o.slot_seconds(3,qualify=False)==22710
    assert o.slot_seconds(3,qualify=True)==2640
    o.require_slot_window({'expires_epoch':30990},end_epoch=30990,now=1000,count=4,qualify=False)
    with pytest.raises(ValueError,match='HOLD_UNCLAIMED'):
        o.require_slot_window({'expires_epoch':30989},end_epoch=30990,now=1000,count=4,qualify=False)


def test_directory_fsync_uncertainty_never_becomes_auditable_complete(tmp_path,monkeypatch):
    import stat,types
    from z1_training_recovery024 import operations as o
    target=tmp_path/'final.json';original=os.fsync;directories=[0]
    def fsync(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            directories[0]+=1
            if directories[0]==2:raise OSError('payload directory fsync uncertainty')
        return original(fd)
    monkeypatch.setattr(os,'fsync',fsync)
    guard=types.SimpleNamespace(live=lambda:None)
    with pytest.raises(o.ConsumedFailure):o.commit_terminal(target,{'status':'COMPLETE'},guard)
    assert o.read_json(target)['status']=='COMPLETE'
    with pytest.raises(ValueError):o.verify_terminal_commit(target)
    assert Path(str(target)+'.pending').exists()and not Path(str(target)+'.committed').exists()


def test_child_exiting_at_physical_deadline_gets_only_bounded_parent_finalization(fake_run):
    state,run,root=fake_run;state.mode='lateexit';calls=[0]
    def wall():calls[0]+=1;return 1000 if calls[0]<=5 else 1720.5
    assert run(wall=wall)['status']=='PASS_GATE'
    assert state.armings==[10,780,59.5]
    # The child result, not its later observed exit, proves physical completion.
    result=json.loads((root/'qualification'/'validate_rewards'/'child-result.json').read_text())
    assert result['execution_timing']['finished_epoch']==1719.99


def test_parent_finalization_never_accepts_late_physical_result(fake_run):
    state,run,root=fake_run;state.mode='latefinish';calls=[0]
    def wall():calls[0]+=1;return 1000 if calls[0]<=5 else 1720.5
    from z1_training_recovery024.operations import ConsumedFailure
    with pytest.raises(ConsumedFailure,match='execution clock'):run(wall=wall)
    assert not Path(str(root/'qualification'/'validate_rewards'/'supervisor-terminal.json')+'.committed').exists()or json.loads((root/'qualification'/'validate_rewards'/'supervisor-terminal.json').read_text())['status']=='FAILED_NO_RETRY'


def test_successful_child_eof_drain_is_bounded_and_preserves_no_retry(fake_run):
    import time
    from z1_training_recovery024.operations import ConsumedFailure
    state,run,root=fake_run;state.mode='noeof';start=time.monotonic()
    try:
        with pytest.raises(ConsumedFailure,match='EOF drain'):run()
    finally:os.close(state.heldfd)
    assert time.monotonic()-start<3 and state.started==1


def test_pending_own_alarm_during_durability_io_is_unknown_not_pass(tmp_path,monkeypatch):
    import signal,stat
    from z1_training_recovery024 import operations as o
    path=tmp_path/'final.json';original=os.fsync;directories=[0]
    def fsync(fd):
        result=original(fd)
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            directories[0]+=1
            if directories[0]==2:os.kill(os.getpid(),signal.SIGALRM)
        return result
    monkeypatch.setattr(os,'fsync',fsync)
    with o.Signals(10000)as guard:
        with pytest.raises(o.ConsumedFailure):o.commit_terminal(path,{'status':'COMPLETE'},guard)
    with pytest.raises(ValueError,match='UNKNOWN'):o.verify_terminal_commit(path)
    assert Path(str(path)+'.pending').exists()and not Path(str(path)+'.committed').exists()


@pytest.mark.parametrize('mixed_receipts',[{'live':True,'empty_slot':0}],indirect=True)
@pytest.mark.parametrize('mode',['success','publication_alarm','publication_cancel','final_alarm','cancel','uncertain_final','late_grant','late_slurm'])
def test_real_supervise_runs_mixed_slot_and_honest_terminal_outcomes(mixed_receipts,monkeypatch,mode):
    import signal,stat,threading,time,types
    from z1_training_recovery024 import worker as w,operations as o
    f=mixed_receipts;started=[];children=[];allocation=dict(slurm_job_id='10000',gpu_uuid='GPU-12345678-1234-1234-1234-123456789abc',cuda_visible_devices='0',hostname='gn1234')
    monkeypatch.setattr(o,'verify_package',lambda *args:None)
    monkeypatch.setattr(o,'argv',lambda pid:o.parent_command(0))
    monkeypatch.setattr(o,'identity',lambda pid:dict(pid=123,startticks='456'))
    monkeypatch.setattr(os,'sched_getaffinity',lambda pid:{0,1,2,3},raising=False)
    monkeypatch.setenv('SLURM_JOB_ID','10000');monkeypatch.setenv('SLURM_JOB_END_TIME',str(int(time.time())+32400))
    importer=w.importlib.import_module
    monkeypatch.setattr(w.importlib,'import_module',lambda name:types.SimpleNamespace(validate_allocation=lambda **kwargs:None)if name=='scripts.z1_timing_noise020.admission'else importer(name))
    def scan(path):return sum(p.stat().st_size for p in Path(path).rglob('*')if p.is_file())
    def cleanup(child):child.thread.join(2);assert not child.thread.is_alive()
    processes=types.SimpleNamespace(tree_bytes=scan,_cleanup=cleanup)
    monkeypatch.setattr(o,'verify_source',lambda *args,**kwargs:(f.artifacts,processes,f.compiler))
    monkeypatch.setattr(w.quota,'check',lambda *args,**kwargs:{'fixture':'fully reserved'})
    class Child:
        def __init__(self,command):
            stdout,stderr=os.pipe(),os.pipe();self.done=False;self.error=None
            self.p=types.SimpleNamespace(stdout=os.fdopen(stdout[0],'rb',buffering=0),stderr=os.fdopen(stderr[0],'rb',buffering=0))
            def work():
                try:
                    time.sleep(.01)  # Publication occurs in the child fixture after start returns.
                    intent=o.read_json(command[-3]);i=intent['index'];out=Path(intent['output']);name=f'cell-{i:02d}';started.append(i)
                    o.write_once(f.root/'claims'/(name+'.child.json'),dict(schema='z1_recovery_child024',identity=dict(pid=1000+i,startticks='789'),parent=intent['parent'],argv=command,intent_sha256=command[-1],release_sha256=o.digest(f.release),nonce=intent['nonce']))
                    o.write_once(out/'compiler-options.json',dict(manifest_sha256=intent['execution_contract_sha256'],case=name,private=intent['private']))
                    o.write_once(out/'gpu-runtime.json',dict(logical_device=0,gpu_uuid=allocation['gpu_uuid']))
                    sealed=w.sealer.seal_cell(f.release,i,frozen_artifacts=f.artifacts)
                    o.write_once(out/'train-complete.json',dict(schema='z1_recovery_train_complete024',status='COMPLETE',index=i,release_sha256=o.digest(f.release),execution_contract_sha256=intent['execution_contract_sha256'],artifacts=sealed['artifacts']))
                    o.write_once(out/'child-result.json',dict(status='COMPLETE',index=i,release_sha256=o.digest(f.release),execution_contract_sha256=intent['execution_contract_sha256'],intent_sha256=command[-1],nonce=intent['nonce'],parent=intent['parent'],allocation=allocation,execution_timing=dict(started_epoch=intent['issued_epoch'],finished_epoch=time.time())))
                    os.write(stdout[1],b'fixture child complete\n')
                except BaseException as exc:self.error=exc
                finally:os.close(stdout[1]);os.close(stderr[1]);self.done=True
            self.thread=threading.Thread(target=work);self.thread.start()
        def poll(self):return (1 if self.error else 0)if self.done else None
    class Runner:
        def start(self,command,*args):child=Child(command);children.append(child);return child
    original_write=o.write_once;active={'payload':False};original_fsync=os.fsync
    original_rename=os.rename
    def rename(src,dest):
        result=original_rename(src,dest)
        if mode=='publication_alarm'and Path(src)==Path(str(f.root/'slots'/'slot-0'/'final.json')+'.pending'):os.kill(os.getpid(),signal.SIGALRM)
        if mode=='publication_cancel'and Path(src)==Path(str(f.root/'outputs'/'cell-01'/'supervisor-terminal.json')+'.pending'):os.kill(os.getpid(),signal.SIGTERM)
        return result
    monkeypatch.setattr(os,'rename',rename)
    def write(path,value,**kwargs):
        active['payload']=mode=='uncertain_final'and Path(path)==f.root/'slots'/'slot-0'/'final.json'
        try:
            result=original_write(path,value,**kwargs)
            if mode=='cancel'and Path(path)==f.root/'outputs'/'cell-01'/'supervisor-terminal.json':os.kill(os.getpid(),signal.SIGTERM)
            if mode=='final_alarm'and Path(path)==f.root/'slots'/'slot-0'/'final.json':os.kill(os.getpid(),signal.SIGALRM)
            return result
        finally:active['payload']=False
    def fsync(fd):
        if active['payload']and stat.S_ISDIR(os.fstat(fd).st_mode):raise OSError('final directory fsync fixture uncertainty')
        return original_fsync(fd)
    monkeypatch.setattr(o,'write_once',write);monkeypatch.setattr(os,'fsync',fsync)
    if mode=='late_grant':
        # Keep genuine Q3 already verified for this fixture; change only the live
        # authority window being admitted, with no slot/cell claim yet consumed.
        monkeypatch.setattr(w,'qualification_proof',lambda *args:None)
        f.grant['expires_epoch']=time.time()+10000  # one full case fits, entire3-case slot does not.
    if mode=='late_slurm':monkeypatch.setenv('SLURM_JOB_END_TIME',str(int(time.time())+10000))
    result=w.supervise(f.release,f.grant,slot=0,allocation=allocation,runner=Runner())
    for child in children:cleanup(child)
    final=f.root/'slots'/'slot-0'/'final.json'
    if mode in('success','publication_alarm'):
        assert result['status']=='COMPLETE_MIXED_PRODUCERS'and started==[1,2,3]
        assert result['trained_here']==[1,2,3]and result['retained_verified']==[0]
        w.completed_slot(f.release,f.grant,0,f.artifacts,f.compiler)
        audit=w.audit_whole_campaign(f.release,f.grant,frozen_artifacts=f.artifacts)
        assert len(audit['cells'])==30
    elif mode in('cancel','publication_cancel'):
        assert result['status']=='FAILED_NO_RETRY'and started==[1]
        path=f.root/'outputs'/'cell-01'/'supervisor-terminal.json'
        if mode=='publication_cancel':o.verify_terminal_commit(path)
        else:
            with pytest.raises(ValueError,match='UNKNOWN'):o.verify_terminal_commit(path)
        assert not(f.root/'claims'/'cell-02.json').exists()
    elif mode in('late_grant','late_slurm'):
        assert result['status']=='ADMISSION_REFUSED_NO_CLAIM'and started==[]
        assert not(f.root/'claims'/'slot-0.json').exists()and not final.exists()
    else:
        assert result['status']=='FAILED_NO_RETRY'and started==[1,2,3]
        assert o.read_json(final)['status']=='COMPLETE_MIXED_PRODUCERS'  # raw uncertain evidence preserved.
        with pytest.raises(ValueError,match='UNKNOWN'):o.verify_terminal_commit(final)
        with pytest.raises(ValueError,match='UNKNOWN'):w.completed_slot(f.release,f.grant,0,f.artifacts,f.compiler)


def rewrite_fixture_receipt(path,value):
    """Content-consistent test forgery, including the finite durability fence."""
    from z1_training_recovery024 import operations as o
    path.write_bytes(o.canonical(value)+b'\n')
    marker=Path(str(path)+'.committed')
    if marker.exists():marker.write_bytes(o.canonical(dict(schema='z1_recovery_terminal_commit024',terminal=o.reference(path)))+b'\n')


def rebind_fixture_job(f,slot,job):
    from z1_training_recovery024 import worker as w,operations as o
    final_path=f.root/'qualification'/'final.json'if slot is None else f.root/'slots'/f'slot-{slot}'/'final.json'
    final=o.read_json(final_path);final['allocation']['slurm_job_id']=job
    claim_path=Path(final['claim_ref']['path']);claim=o.read_json(claim_path);claim['allocation']=final['allocation'];rewrite_fixture_receipt(claim_path,claim);final['claim_ref']=o.reference(claim_path)
    cases=[(None,g)for g in w.recipe(f.grant)['gates']]if slot is None else[(c['index'],None)for c in w.fresh_cells(f.release,slot)]
    for index,gate in cases:
        name,out,private,claim_path,intent_path=w._paths(f.release,index,gate)
        intent=o.read_json(intent_path);intent['allocation']=final['allocation']
        claim=o.read_json(claim_path);claim['allocation']=final['allocation'];rewrite_fixture_receipt(claim_path,claim);intent['claim_ref']=o.reference(claim_path)
        rewrite_fixture_receipt(intent_path,intent);pin=o.sha_file(intent_path)
        child_path=f.root/'claims'/((name if gate is None else'gate-'+name)+'.child.json')
        child=o.read_json(child_path);child.update(intent_sha256=pin,argv=o.child_command(intent_path,pin));rewrite_fixture_receipt(child_path,child)
        result_path=out/'child-result.json';result=o.read_json(result_path);result.update(intent_sha256=pin,allocation=final['allocation']);rewrite_fixture_receipt(result_path,result)
        terminal_path=out/'supervisor-terminal.json';terminal=o.read_json(terminal_path);terminal['intent']=o.reference(intent_path);terminal['records']['child']=o.reference(child_path);terminal['records']['child_result']=o.reference(result_path);rewrite_fixture_receipt(terminal_path,terminal)
        if gate:
            for row in final['gates']:
                if row['name']==name:row['child_result']=o.reference(result_path)
    rewrite_fixture_receipt(final_path,final)


@pytest.mark.parametrize('kind,reason',[('duplicate_jobs','nine distinct'),('Q3job','distinct qualification job'),('Q3late','predates actual fresh Q3'),('Bearly','predates its exact new A'),('case_early','predates exclusive slot claim')])
def test_whole_audit_semantic_joins_reject_content_consistent_forgeries(mixed_receipts,kind,reason):
    from z1_training_recovery024 import worker as w,operations as o
    f=mixed_receipts
    if kind=='duplicate_jobs':rebind_fixture_job(f,1,'10000')
    elif kind=='Q3job':rebind_fixture_job(f,None,'10000')
    elif kind=='Q3late':
        path=f.root/'qualification'/'final.json';value=o.read_json(path);value['finished_epoch']=201;rewrite_fixture_receipt(path,value)
    elif kind=='Bearly':
        path=f.root/'slots'/'slot-6'/'final.json';value=o.read_json(path);value['started_epoch']=1999;rewrite_fixture_receipt(path,value)
    else:
        claim=f.root/'claims'/'slot-0.json';value=o.read_json(claim);value['issued_epoch']=221;rewrite_fixture_receipt(claim,value)
        path=f.root/'slots'/'slot-0'/'final.json';value=o.read_json(path);value['claim_ref']=o.reference(claim);rewrite_fixture_receipt(path,value)
    with pytest.raises(ValueError,match=reason):w.audit_whole_campaign(f.release,f.grant,frozen_artifacts=f.artifacts)


@pytest.mark.parametrize('kind,reason',[('clock','execution clock'),('argv','actual child PID'),('compiler','compiler receipt'),('GPU','GPU UUID')])
def test_case_semantics_replayed_after_matching_reference_hashes(mixed_receipts,kind,reason):
    from z1_training_recovery024 import worker as w,operations as o
    f=mixed_receipts;out=f.root/'outputs'/'cell-01';terminal_path=out/'supervisor-terminal.json';terminal=o.read_json(terminal_path)
    key={'clock':'child_result','argv':'child','compiler':'compiler','GPU':'gpu'}[kind]
    path=Path(terminal['records'][key]['path']);value=o.read_json(path)
    if kind=='clock':value['execution_timing']['finished_epoch']=10000
    elif kind=='argv':value['argv'][-1]='f'*64
    elif kind=='compiler':value['manifest_sha256']='f'*64
    else:value['gpu_uuid']='GPU-00000000-1234-1234-1234-123456789abc'
    rewrite_fixture_receipt(path,value);terminal['records'][key]=o.reference(path);rewrite_fixture_receipt(terminal_path,terminal)
    with pytest.raises(ValueError,match=reason):w.audit_whole_campaign(f.release,f.grant,frozen_artifacts=f.artifacts)


def test_full_intent_byte_cap_is_checked_before_exclusive_claim(fake_run):
    state,run,root=fake_run;state.release['padding']='x'*(16*MIB)
    with pytest.raises(ValueError,match='JSON cap'):run()
    assert state.started==0 and not(root/'claims'/'gate-validate_rewards.json').exists()


def test_parent_finalization_window_has_a_hard_finite_boundary(fake_run):
    from z1_training_recovery024.operations import ConsumedFailure
    state,run,root=fake_run;state.mode='lateexit';calls=[0]
    def wall():calls[0]+=1;return 1000 if calls[0]<=5 else 1780
    with pytest.raises(ConsumedFailure,match='parent finalization'):run(wall=wall)
    assert json.loads((root/'qualification'/'validate_rewards'/'supervisor-terminal.json').read_text())['status']=='FAILED_NO_RETRY'


@pytest.mark.parametrize('swallow',[False,True])
def test_training_received_stop_during_real_selector_never_becomes_pass(fake_run,monkeypatch,swallow):
    import selectors,signal
    from z1_training_recovery024 import operations as o
    state,run,root=fake_run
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
    with o.Signals(10000)as guard:
        with pytest.raises(o.ConsumedFailure):run(guard=guard)
    assert len(received)==1 and state.cleaned>=1 and(root/'claims'/'gate-validate_rewards.json').exists()
    assert json.loads((root/'qualification'/'validate_rewards'/'supervisor-terminal.json').read_text())['status']=='FAILED_NO_RETRY'


def test_failed_terminal_commit_preserves_absolute_cleanup_alarm_for_next_write(tmp_path,monkeypatch):
    import signal,stat,time
    from z1_training_recovery024 import operations as o
    failed=tmp_path/'case-final.json';slot=tmp_path/'slot-failure.json';original=os.fsync
    def blocking(fd):
        if slot.exists()and not stat.S_ISDIR(os.fstat(fd).st_mode):time.sleep(.5)
        return original(fd)
    with o.Signals(10000)as guard:
        guard.cleanup();guard.deadline=time.monotonic()+.1;signal.setitimer(signal.ITIMER_REAL,.1)
        o.commit_terminal(failed,{'status':'FAILED_NO_RETRY'},guard)
        assert 0<signal.getitimer(signal.ITIMER_REAL)[0]<=.1
        monkeypatch.setattr(os,'fsync',blocking)
        start=time.monotonic()
        with pytest.raises(TimeoutError):o.write_once(slot,{'status':'FAILED_NO_RETRY'})
        assert time.monotonic()-start<.3 and guard.expired
        with pytest.raises(o.ConsumedFailure):guard.live()
    o.verify_terminal_commit(failed)


def test_failed_commit_does_not_drain_already_pending_cleanup_alarm(tmp_path,monkeypatch):
    import signal,stat
    from z1_training_recovery024 import operations as o
    original=os.fsync;directories=[0]
    def interrupt(fd):
        result=original(fd)
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            directories[0]+=1
            if directories[0]==2:os.kill(os.getpid(),signal.SIGALRM)
        return result
    monkeypatch.setattr(os,'fsync',interrupt)
    with o.Signals(10000)as guard:
        guard.cleanup()
        with pytest.raises(o.ConsumedFailure):o.commit_terminal(tmp_path/'failed.json',{'status':'FAILED_NO_RETRY'},guard)
        assert guard.expired
        with pytest.raises(o.ConsumedFailure):guard.live()


def test_admission_elapsed_twenty_seconds_cannot_consume_a_case(fake_run):
    state,run,root=fake_run;tick=[0]
    def budget(active,**kwargs):tick[0]=20
    with pytest.raises(ValueError,match='admission budget'):run(clock=lambda:tick[0],budget_override=budget)
    assert state.armings==[10]and state.started==0 and not(root/'claims'/'gate-validate_rewards.json').exists()


def test_admission_timer_is_active_during_first_readonly_io(fake_run,monkeypatch):
    import time
    from z1_training_recovery024 import operations as o
    state,run,root=fake_run
    monkeypatch.setattr(o,'Q_ADMISSION_SECONDS',.03)
    def blocked(active,**kwargs):time.sleep(.5)
    with o.Signals(10000)as guard:
        with pytest.raises(o.SupervisorInterrupted):run(guard=guard,budget_override=blocked)
        assert guard.interrupted is not None
    assert state.started==0 and not(root/'claims'/'gate-validate_rewards.json').exists()


def test_training_late_swallowed_stop_still_cannot_publish_pass(fake_run,monkeypatch):
    import signal
    from z1_training_recovery024 import operations as o
    state,run,root=fake_run;received=[]
    def compiler(*args):
        received.append(True)
        try:signal.getsignal(signal.SIGTERM)(signal.SIGTERM,None)
        except BaseException:pass
    monkeypatch.setattr(state.compiler,'verify_receipt',compiler)
    with o.Signals(10000)as guard:
        with pytest.raises(o.ConsumedFailure):run(guard=guard)
        assert guard.interrupted==signal.SIGTERM
    assert received==[True]and json.loads((root/'qualification'/'validate_rewards'/'supervisor-terminal.json').read_text())['status']=='FAILED_NO_RETRY'


@pytest.mark.parametrize('signum',[14,15,2])
def test_pending_admission_alarm_or_user_cancel_cannot_cross_exclusive_claim(fake_run,monkeypatch,signum):
    import signal
    from z1_training_recovery024 import operations as o
    state,run,root=fake_run;original=signal.pthread_sigmask;injected=[];tick=[0]
    def mask(how,signals):
        result=original(how,signals)
        if how==signal.SIG_BLOCK and signal.SIGALRM in signals and not injected:
            injected.append(signum)
            if signum==signal.SIGALRM:tick[0]=20
            os.kill(os.getpid(),signum)
        return result
    monkeypatch.setattr(signal,'pthread_sigmask',mask)
    with o.Signals(10000)as guard:
        with pytest.raises(Exception):run(guard=guard,clock=lambda:tick[0])
    assert injected==[signum]and state.started==0
    assert not(root/'claims'/'gate-validate_rewards.json').exists()


def test_q3_at_entire_reserved_boundary_still_has_final_publication_time(tmp_path,monkeypatch):
    import types
    from z1_training_recovery024 import worker as w,operations as o
    root=tmp_path.resolve();(root/'claims').mkdir();tick=[60.];arms=[]
    monkeypatch.setattr(w,'ROOT',str(root))
    monkeypatch.setattr(w,'time',types.SimpleNamespace(time=lambda:tick[0],monotonic=lambda:tick[0]))
    monkeypatch.setattr(o,'time',types.SimpleNamespace(monotonic=lambda:tick[0]))
    monkeypatch.setattr(o,'validate_grant',lambda *args,**kwargs:None);monkeypatch.setattr(o,'verify_package',lambda *args:None)
    monkeypatch.setattr(o,'verify_source',lambda *args,**kwargs:(None,types.SimpleNamespace(tree_bytes=lambda path:0),None))
    monkeypatch.setattr(o,'argv',lambda pid:o.parent_command(None));monkeypatch.setattr(o,'identity',lambda pid:dict(pid=123,startticks='456'))
    monkeypatch.setattr(os,'sched_getaffinity',lambda pid:{0,1,2,3},raising=False)
    monkeypatch.setenv('SLURM_JOB_ID','10009');monkeypatch.setenv('SLURM_JOB_END_TIME','2700')
    importer=w.importlib.import_module
    monkeypatch.setattr(w.importlib,'import_module',lambda name:types.SimpleNamespace(validate_allocation=lambda **kwargs:None)if name=='scripts.z1_timing_noise020.admission'else importer(name))
    monkeypatch.setattr(w.quota,'check',lambda *args,**kwargs:{'fixture':'reserved'})
    gates=[{'name':n}for n in('validate_rewards','verify_contact_sensor','verify_reward_setup')]
    monkeypatch.setattr(w,'recipe',lambda grant:{'gates':gates})
    def run(*args,**kwargs):tick[0]+=720+60+getattr(o,'Q_ADMISSION_SECONDS',o.ADMISSION_SECONDS);return dict(name=kwargs['gate']['name'],status='PASS_GATE')
    monkeypatch.setattr(w,'run_one',run)
    arm=o.Signals.arm
    def observed(self,seconds):arms.append(seconds);return arm(self,seconds)
    monkeypatch.setattr(o.Signals,'arm',observed)
    original_write=o.write_once
    def publish(path,value,**kwargs):
        if Path(path)==root/'qualification'/'final.json':tick[0]+=29
        return original_write(path,value,**kwargs)
    monkeypatch.setattr(o,'write_once',publish)
    result=w.supervise({},dict(issued_epoch=0,expires_epoch=100000,external_budget_ref={}),slot=None,
        allocation=dict(slurm_job_id='10009'),runner=object())
    assert result['status']=='PASS_FRESH_Q3',result
    assert arms==[30]and tick[0]==2459
    assert 2700-tick[0]>=60+180


@pytest.mark.parametrize('mixed_receipts',[{'live':True,'empty_slot':0}],indirect=True)
@pytest.mark.parametrize('late_kind',['stop','cleanup_timeout'])
def test_postclaim_signal_escaping_guard_exit_is_never_admission_refused(mixed_receipts,monkeypatch,late_kind):
    import signal
    from z1_training_recovery024 import operations as o
    f=mixed_receipts;old={s:signal.getsignal(s)for s in(signal.SIGTERM,signal.SIGINT,signal.SIGALRM)}
    real=signal.signal;injected=[]
    def restore(sig,handler):
        if sig==signal.SIGTERM and handler==old[sig]and(f.root/'slots'/'slot-0'/'final.json').exists()and not injected:
            injected.append(True)
            if late_kind=='cleanup_timeout':
                try:signal.getsignal(sig)(sig,None)
                except o.SupervisorInterrupted:signal.getsignal(signal.SIGALRM)(signal.SIGALRM,None)
            else:signal.getsignal(sig)(sig,None)
        return real(sig,handler)
    monkeypatch.setattr(signal,'signal',restore)
    try:
        with pytest.raises(o.SupervisorInterrupted if late_kind=='stop'else TimeoutError)as caught:
            test_real_supervise_runs_mixed_slot_and_honest_terminal_outcomes(f,monkeypatch,'success')
        assert injected==[True]and getattr(caught.value,'claim_consumed',False)is True
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        for sig,handler in old.items():real(sig,handler)


@pytest.mark.parametrize('cleanup',[False,True])
def test_terminal_directory_fsync_never_masks_active_deadline(tmp_path,monkeypatch,cleanup):
    import signal,stat,time
    from z1_training_recovery024 import operations as o
    target=tmp_path/'final.json';original_write=o.write_once;original_fsync=os.fsync;active=[False]
    def write(path,value,**kwargs):
        active[0]=Path(path)==target
        try:return original_write(path,value,**kwargs)
        finally:active[0]=False
    def blocked(fd):
        if active[0]and stat.S_ISDIR(os.fstat(fd).st_mode):time.sleep(.5)
        return original_fsync(fd)
    monkeypatch.setattr(o,'write_once',write);monkeypatch.setattr(os,'fsync',blocked)
    with o.Signals(10000)as guard:
        if cleanup:guard.cleanup();guard.deadline=time.monotonic()+.05
        signal.setitimer(signal.ITIMER_REAL,.05)
        start=time.monotonic()
        with pytest.raises(o.ConsumedFailure):o.commit_terminal(target,{'status':'FAILED_NO_RETRY'if cleanup else'COMPLETE'},guard)
        assert time.monotonic()-start<.3
    assert Path(str(target)+'.pending').exists()and not Path(str(target)+'.committed').exists()


def test_alarm_after_acknowledged_marker_publication_reconciles_known_result(tmp_path,monkeypatch):
    import signal
    from z1_training_recovery024 import operations as o
    path=tmp_path/'final.json';rename=os.rename
    def published(src,dest):
        result=rename(src,dest);os.kill(os.getpid(),signal.SIGALRM);return result
    monkeypatch.setattr(os,'rename',published)
    with o.Signals(10000)as guard:
        o.commit_terminal(path,{'status':'COMPLETE'},guard)
        assert guard.committed_path==str(path)and guard.interrupted is None
    o.verify_terminal_commit(path)


def test_preclaim_escape_keeps_admission_classification():
    from z1_training_recovery024 import operations as o
    with pytest.raises(o.SupervisorInterrupted)as caught:
        with o.Signals(1000):raise o.SupervisorInterrupted('preclaim fixture')
    assert getattr(caught.value,'claim_consumed',False)is False


def test_admission_finish_never_cancels_an_existing_cleanup_deadline(fake_run):
    import signal
    from z1_training_recovery024 import operations as o
    state,run,root=fake_run
    def budget(active,**kwargs):
        try:signal.getsignal(signal.SIGTERM)(signal.SIGTERM,None)
        except o.SupervisorInterrupted:pass
    with o.Signals(10000)as guard:
        with pytest.raises(ValueError):run(guard=guard,budget_override=budget)
        assert guard.deadline is not None and signal.getitimer(signal.ITIMER_REAL)[0]>0
    assert state.started==0 and not(root/'claims'/'gate-validate_rewards.json').exists()
