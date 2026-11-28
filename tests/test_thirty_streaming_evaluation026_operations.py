"""Pure storage/conservation tests; no physics, models, Slurm, or remote writes."""
import importlib
import os
from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from z1_thirty_streaming_evaluation026 import operations as op, capacity as cap

def scan(path):
    path=Path(path)
    if not path.exists():return 0
    if path.is_file():return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob('*')if p.is_file())

@pytest.fixture
def tree(tmp_path,monkeypatch):
    parent=tmp_path/'evaluation';root=parent/'stream026';root.mkdir(parents=True)
    training=tmp_path/'training';training.mkdir()
    monkeypatch.setattr(op.a,'PARENT_ROOT',str(parent))
    monkeypatch.setattr(op.a,'RECOVERY_ROOT',str(training))
    return {'root':str(root),'limits':op.a.LIMITS},parent,training

def test_both_cases_share_cell_and_distinct_cells_never_share_binding():
    release={'root':'/synthetic/stream026'}
    assert op.binding_paths(release,0)==op.binding_paths(release,1)
    assert len({op.binding_paths(release,i)[0] for i in range(60)})==30
    for i in (-1,60,True):
        with pytest.raises(ValueError):op.binding_paths(release,i)

def test_streaming_admission_retains_every_unused_training_byte():
    required=cap.required_free(evaluation_used=123,training_used=456,external_used=789,training_terminal=False)
    assert cap.admit_whole_scope(actual_free=required,evaluation_used=123,training_used=456,external_used=789,
        training_terminal=False,outstanding_other_reserve=0)==required
    with pytest.raises(ValueError,match='quota'):
        cap.admit_whole_scope(actual_free=required-1,evaluation_used=123,training_used=456,external_used=789,
            training_terminal=False,outstanding_other_reserve=0)
    assert required-cap.required_free(evaluation_used=123,training_used=456,external_used=789,
        training_terminal=True)==cap.TRAINING_BYTES-456

def test_parent_charge_includes_old_controls_once_and_actual_training(tree):
    release,parent,training=tree
    (parent/'old-control.json').write_bytes(b'x'*137)
    (Path(release['root'])/'new-control.json').write_bytes(b'x'*79)
    (training/'data').write_bytes(b'x'*501)
    expected=cap.required_free(evaluation_used=216,training_used=501,external_used=cap.EXTERNAL_CAP)
    assert op.check_budget(release,quota_free=lambda:expected,scan=scan,external_usage=lambda:cap.EXTERNAL_CAP)==216
    with pytest.raises(ValueError,match='quota'):
        op.check_budget(release,quota_free=lambda:expected-1,scan=scan,external_usage=lambda:cap.EXTERNAL_CAP)

def test_superseded_claim_never_receives_fresh_scope_credit(tree):
    release,parent,_=tree;(parent/'claims').mkdir();(parent/'claims'/'consumed').write_bytes(b'x')
    with pytest.raises(ValueError,match='superseded'):
        op.check_budget(release,quota_free=lambda:10**20,scan=scan,external_usage=lambda:0)

def test_combined_prospective_controls_are_checked_before_write(tree):
    release,parent,_=tree;release=release|{'limits':dict(release['limits'],control_bytes=10)}
    (parent/'old').write_bytes(b'x'*6);(Path(release['root'])/'new').write_bytes(b'x'*3)
    op._check_control_reservation(release,scan,1)
    with pytest.raises(ValueError,match='combined control'):
        op._check_control_reservation(release,scan,2)

def test_early_snapshot_does_not_consume_final_closure(tree):
    release,_,_=tree;root=Path(release['root']);result={'status':'INCOMPLETE_NO_RETRY','outcomes':[]}
    op.write_closure(release,result,quota_free=lambda:10**20,scan=scan,phase='early')
    assert (root/'preliminary-closure.json').exists()and not(root/'closure.json').exists()
    with pytest.raises(ValueError,match='consumed'):
        op.write_closure(release,result,quota_free=lambda:10**20,scan=scan,phase='early')
    op.write_closure(release,result,quota_free=lambda:10**20,scan=scan,phase='final')
    assert (root/'closure.json').exists()

def test_unclaimed_scope_still_conserves_sixty_and_requires_fullproof(tree,monkeypatch):
    release,_,_=tree;grant={'release_sha256':op.digest(release)}
    monkeypatch.setattr(op.a,'validate_release',lambda value:None)
    monkeypatch.setattr(op.producer,'verify_package',lambda value:None)
    result=op.close_scope(release,grant,audit_case=lambda *args:pytest.fail('no physical cases'))
    assert result['case_count']==60 and result['nominal_bank_starts']==1920
    assert result['status']=='INCOMPLETE_NO_RETRY'and result['full30_verified']is False
    assert result['outcome_counts']=={'HOLD_UNCLAIMED':60}
    assert result['binding_refs']=={}

def test_canary_reads_own_binding_before_any_other_case(tree,monkeypatch):
    release,_,_=tree;seen=[]
    monkeypatch.setattr(op,'read_binding',lambda r,g,index:(seen.append(index)or{'cases':[None]*60},{}))
    with pytest.raises(ValueError,match='postwrite'):
        op.verify_canary(release,{}, {'cell_index':29})
    assert seen==[0]

def test_exclusive_claim_keeps_failed_fsync_consumed(tmp_path,monkeypatch):
    import os
    path=tmp_path/'claim'
    monkeypatch.setattr(os,'fsync',lambda fd:(_ for _ in()).throw(OSError('synthetic failed fsync')))
    with pytest.raises(OSError):op.consume_claim(path,{'synthetic':True})
    assert path.exists()
    with pytest.raises(FileExistsError):op.consume_claim(path,{'synthetic':True})


@pytest.fixture
def supervisor_fixture(tmp_path,monkeypatch):
    """In-memory owned child with real bounded pipes; no process/model/physics."""
    import threading
    import time
    import types
    from z1_thirty_streaming_evaluation026 import operations as op, measurement
    from z1_thirty_streaming_evaluation026.files import reference, write_once, digest
    from z1_thirty_streaming_evaluation026.release import LIMITS
    root=(tmp_path/'evaluation'/'stream026').resolve();root.mkdir(parents=True)
    monkeypatch.setattr(op.a,'PARENT_ROOT',str(root.parent))
    monkeypatch.setattr(op.a,'RECOVERY_ROOT',str(tmp_path/'training'))
    for folder in ('claims','intents','outputs','private'):(root/folder).mkdir()
    release=dict(root=str(root),package_root=str(root/'package'),limits=LIMITS)
    grant=dict(expires_epoch=time.time()+36000)
    resolved={'cases':[{'fixture':True}]}
    binding_path,receipt_path=op.binding_paths(release,0);binding_path.parent.mkdir(parents=True)
    write_once(binding_path,resolved); resolved_ref=reference(binding_path)
    write_once(receipt_path,dict(outstanding_other_reserve=0))
    monkeypatch.setattr(op,'external_bytes',lambda:cap.EXTERNAL_CAP)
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

@pytest.mark.parametrize('mismatch,phase,complete',[(False,'final',True),(True,'final',False),(False,'early',False)])
def test_full_pass_scope_still_requires_all_thirty_immutable_joins(tree,monkeypatch,mismatch,phase,complete):
    from z1_thirty_streaming_evaluation026.files import write_once,reference,digest
    release,_,_=tree;root=Path(release['root']);grant={'release_sha256':digest(release),'issued_epoch':1}
    monkeypatch.setattr(op.a,'validate_release',lambda value:None)
    monkeypatch.setattr(op.a,'validate_grant',lambda *args,**kwargs:None)
    monkeypatch.setattr(op.producer,'verify_package',lambda value:None)
    def verify_full(r,g,proof,*,early_resolved=None):
        for cell,resolved in early_resolved.items():
            op.need(resolved['cell_seals'][cell]==proof['cell_seals'][cell],'synthetic immutable mismatch')
    monkeypatch.setattr(op.producer,'verify_full30_proof',verify_full)
    monkeypatch.setattr(op,'verify_output_guard',lambda *args:None)
    bindings={};reads=[]
    for cell in range(30):
        path,_=op.binding_paths(release,2*cell);path.parent.mkdir(parents=True)
        write_once(path,{'synthetic_cell':cell});bindings[cell]=reference(path)
    seals={str(cell):{'synthetic_seal':cell}for cell in range(30)}
    write_once(root/'bindings'/'full30-proof.json',{'cell_seals':seals})
    def read(r,g,index):
        cell=index//2;reads.append(cell)
        seal={'synthetic_seal':-1}if mismatch and cell==21 else seals[str(cell)]
        return {'cell_seals':{str(cell):seal}},bindings[cell]
    monkeypatch.setattr(op,'read_binding',read)
    audit=lambda intent,path:{'status':'PASS_FILE_AUDIT_ONLY','attempts':32,'index':intent['index'],'raw_files':{}}
    for index in range(60):
        paths=op.case_paths(release,index);paths['output'].mkdir(parents=True)
        paths['claim'].parent.mkdir(exist_ok=True);paths['intent'].parent.mkdir(exist_ok=True)
        write_once(paths['claim'],{'synthetic':True});write_once(paths['intent'],{'index':index})
        write_once(paths['output']/'file-audit.json',audit({'index':index},None))
        write_once(paths['output']/'final.json',{'status':'PASS','index':index,'release_sha256':digest(release),
            'grant_sha256':digest(grant),'resolved_sha256':bindings[index//2]['sha256'],
            'intent':reference(paths['intent']),'audit':reference(paths['output']/'file-audit.json')})
    result=op.close_scope(release,grant,audit_case=audit,phase=phase)
    assert result['passed_cases']==60 and len(result['binding_refs'])==60
    assert (result['status']=='COMPLETE_FILE_AUDIT_ONLY')is complete
    assert result['full30_verified']is (not mismatch)
    assert result['phase']==phase
    assert set(reads)==set(range(30))

@pytest.fixture
def bound_phase(tree,monkeypatch):
    """Synthetic scientific verifier seam; real binder files and quota arithmetic."""
    import types
    release,parent,training=tree
    release=release|{'package_root':str(Path(release['root'])/'package'/'synthetic026')}
    grant={'issued_epoch':1,'expires_epoch':1000}
    monkeypatch.setattr(op.a,'validate_grant',lambda *args,**kwargs:None)
    def verify(r,g,resolved,index):
        op.need(resolved['cell_index']==index//2,'synthetic wrong cell')
        op.need(len(resolved['cases'])==60 and sum(v is not None for v in resolved['cases'])==2,'synthetic two cases')
        return resolved
    monkeypatch.setattr(op.producer,'validate_resolved_cell',verify)
    original=op.importlib.import_module
    monkeypatch.setattr(op.importlib,'import_module',lambda name,*args:types.SimpleNamespace(tree_bytes=scan)if name=='scripts.z1_timing_noise020.processes'else original(name,*args))
    monkeypatch.setattr(op.time,'time',lambda:101)
    cells={}
    for cell in op.a.EARLY_CELLS:
        cases=[None]*60
        for index in(2*cell,2*cell+1):cases[index]={'synthetic_index':index}
        cells[str(cell)]={'cell_index':cell,'phase':'early','cases':cases}
    batch={'cells':cells,'full30_proof':None}
    writer={'pid':1234,'startticks':'12345','slurm_job_id':'123456','hostname':'cn0001',
            'argv':[op.PYTHON,'-B','-I','-S',release['package_root']+'/bootstrap.py','binder','--phase','early']}
    def bind():
        return op.bind_completed(release,grant,phase='early',now=100,quota_free=lambda:64*1024**3,
            collect=lambda *args,**kwargs:batch,scan=scan,writer=writer,external_usage=lambda:cap.EXTERNAL_CAP)
    return release,grant,bind


def test_read_binding_uses_real_admission_receipt_and_rejects_quota_tamper(bound_phase):
    release,grant,bind=bound_phase
    assert bind()['status']=='BOUND_PHASE'
    resolved,ref=op.read_binding(release,grant,1)
    assert resolved['cell_index']==0 and ref['path']==str(op.binding_paths(release,0)[0])
    receipt_path=op.binding_paths(release,0)[1];receipt=op.read_json(receipt_path)
    expected=cap.required_free(evaluation_used=receipt['evaluation_used'],training_used=receipt['training_used'],
        external_used=receipt['external_used'],training_terminal=False,outstanding_other_reserve=receipt['outstanding_other_reserve'])
    assert receipt['required_free']==expected
    receipt['required_free']-=1;receipt_path.write_bytes(op.canonical(receipt)+b'\n')
    with pytest.raises(ValueError,match='quota arithmetic'):
        op.read_binding(release,grant,0)


@pytest.mark.parametrize('mutation,match',[
    ('phase','receipt'),('flagless-writer','writer'),('other-phase-writer','writer'),('other-cell','receipt')])
def test_read_binding_rejects_phase_cell_and_writer_mismatches(bound_phase,mutation,match):
    release,grant,bind=bound_phase;bind()
    receipt_path=op.binding_paths(release,2)[1];receipt=op.read_json(receipt_path)
    if mutation=='phase':receipt['phase']='late'
    elif mutation=='flagless-writer':receipt['writer']['argv'].remove('-B')
    elif mutation=='other-phase-writer':receipt['writer']['argv'][-1]='late'
    else:receipt['cell_index']=0
    receipt_path.write_bytes(op.canonical(receipt)+b'\n')
    with pytest.raises(ValueError,match=match):op.read_binding(release,grant,2)


def test_binder_consumed_phase_rerun_fails_before_any_write(bound_phase,monkeypatch):
    release,grant,bind=bound_phase;bind();root=Path(release['root'])
    before={str(p.relative_to(root)):p.read_bytes()for p in root.rglob('*')if p.is_file()}
    writes=[];real_write=op.write_once
    def write(*args,**kwargs):writes.append(args[0]);return real_write(*args,**kwargs)
    monkeypatch.setattr(op,'write_once',write)
    with pytest.raises(ValueError,match='already consumed'):bind()
    after={str(p.relative_to(root)):p.read_bytes()for p in root.rglob('*')if p.is_file()}
    assert writes==[] and before==after


@pytest.mark.parametrize('existing_part',[0,1])
def test_midphase_preexisting_partial_binding_blocks_all_publication(bound_phase,monkeypatch,existing_part):
    release,grant,bind=bound_phase;root=Path(release['root'])
    # Cell13 is reached only after five earlier cells have passed preflight.
    path=op.binding_paths(release,26)[existing_part];path.parent.mkdir(parents=True)
    op.write_once(path,{'synthetic_preserved_evidence':True})
    before={str(p.relative_to(root)):p.read_bytes()for p in root.rglob('*')if p.is_file()}
    writes=[];real_write=op.write_once
    def write(*args,**kwargs):writes.append(args[0]);return real_write(*args,**kwargs)
    monkeypatch.setattr(op,'write_once',write)
    with pytest.raises(ValueError,match='already consumed'):bind()
    after={str(p.relative_to(root)):p.read_bytes()for p in root.rglob('*')if p.is_file()}
    assert writes==[]and before==after
    assert not op.binding_paths(release,0)[0].exists()


def test_retained025_package_archive_controls_count_once_in_026_categories(tree):
    release,parent,training=tree;root=Path(release['root']);retained=parent/'stream025'
    for base,package,archive,control in ((parent,11,13,17),(retained,19,23,29),(root,31,37,41)):
        (base/'package').mkdir(exist_ok=True,parents=True);(base/'package'/'payload').write_bytes(b'x'*package)
        (base/'archives').mkdir(exist_ok=True);(base/'archives'/'payload').write_bytes(b'x'*archive)
        (base/'control.json').write_bytes(b'x'*control)
    categories=op.reservation_categories(release,scan)
    assert categories=={'packages':61,'archives':73,'controls':87}
    assert scan(parent)==sum(categories.values())==221
    free=cap.required_free(evaluation_used=221,training_used=0,external_used=cap.EXTERNAL_CAP)
    assert op.check_budget(release,quota_free=lambda:free,scan=scan,external_usage=lambda:cap.EXTERNAL_CAP)==221


@pytest.mark.parametrize('category,cap_key',[('package','package_bytes'),('archives','archive_bytes'),('control','control_bytes')])
def test_retained025_category_overshoot_cannot_hide_in_other_allowance(tree,category,cap_key):
    release,parent,_=tree;retained=parent/'stream025';retained.mkdir()
    limits=dict(release['limits']);limits[cap_key]=10;release=release|{'limits':limits}
    if category=='control':(retained/'evidence.json').write_bytes(b'x'*11)
    else:
        (retained/category).mkdir();(retained/category/'payload').write_bytes(b'x'*11)
    with pytest.raises(ValueError,match='combined'):
        op.check_budget(release,quota_free=lambda:10**20,scan=scan,external_usage=lambda:cap.EXTERNAL_CAP)


@pytest.mark.parametrize('category',['claims','outputs','private'])
def test_retained025_physical_consumption_blocks_fresh026_admission(tree,category):
    release,parent,_=tree;path=parent/'stream025'/category;path.mkdir(parents=True)
    (path/'unexpected-evidence').write_bytes(b'x')
    with pytest.raises(ValueError,match='superseded'):
        op.check_budget(release,quota_free=lambda:10**20,scan=scan,external_usage=lambda:cap.EXTERNAL_CAP)


def test_retained025_prospective_controls_do_not_charge_package_as_metadata(tree):
    release,parent,_=tree;retained=parent/'stream025';(retained/'package').mkdir(parents=True)
    (retained/'package'/'payload').write_bytes(b'x'*100)
    (retained/'evidence.json').write_bytes(b'x'*9)
    release=release|{'limits':dict(release['limits'],control_bytes=10)}
    op._check_control_reservation(release,scan,1)
    with pytest.raises(ValueError,match='combined control'):op._check_control_reservation(release,scan,2)


def test_operations_uses_single_lifecycle_owner_on_initial_and_repeat_verification(tmp_path,monkeypatch):
    frozen={'python':{'path':sys.executable,'resolved':str(Path(sys.executable).resolve()),'sha256':'a'*64}}
    release={'producer_manifest':{'path':str(tmp_path/'synthetic.json')}}
    monkeypatch.setattr(op,'PYTHON',sys.executable)
    monkeypatch.setattr(op.a,'PRODUCER_SHA','a'*64)
    monkeypatch.setattr(op.a,'validate_grant',lambda *args,**kwargs:None)
    monkeypatch.setattr(op.producer,'verify_package',lambda *args:None)
    monkeypatch.setattr(op,'sha_file',lambda path:'a'*64)
    monkeypatch.setattr(op,'read_json',lambda path:frozen)
    monkeypatch.setattr(op.producer,'validate_producer',lambda value:value)
    monkeypatch.setattr(op.producer,'verified_recovery',lambda *args:{})
    monkeypatch.setattr(op.producer,'verified_recovery_grant',lambda *args:None)
    calls=[]
    monkeypatch.setattr(op.producer,'ensure_frozen_producer_modules',lambda value:calls.append(value),raising=False)
    monkeypatch.setattr(op.producer,'frozen_producer_modules',lambda value:pytest.fail('operations bypassed lifecycle owner'))
    assert op.verify_inputs(release,{},now=1,initialize=True)is frozen
    assert op.verify_inputs(release,{},now=2,initialize=False)is frozen
    assert calls==[frozen,frozen]


@pytest.mark.parametrize('command,phase',[('binder','early'),('closure','early'),('closure','final')])
def test_file_only_main_uses_explicit_budget_without_scientific_entry(command,phase,monkeypatch):
    import types
    from z1_thirty_streaming_evaluation026 import __main__ as entry
    release={'package_root':'/synthetic/package026'};grant={};timers=[];writes=[]
    monkeypatch.setattr(entry.sys,'flags',types.SimpleNamespace(isolated=1,no_site=1,dont_write_bytecode=1))
    monkeypatch.setattr(entry.sys,'executable',op.PYTHON)
    monkeypatch.setattr(entry.signal,'pthread_sigmask',lambda *args:None)
    monkeypatch.setattr(entry.resource,'setrlimit',lambda *args:None)
    monkeypatch.setattr(entry.a,'validate_cpu_allocation',lambda *args:None)
    monkeypatch.setattr(entry.os,'sched_getaffinity',lambda pid:{0,1},raising=False)
    monkeypatch.setattr(entry.op,'process_argv',lambda pid:[op.PYTHON,'-B','-I','-S',release['package_root']+'/bootstrap.py',command,'--phase',phase])
    monkeypatch.setattr(entry.signal,'getsignal',lambda *args:None)
    monkeypatch.setattr(entry.signal,'signal',lambda *args:None)
    monkeypatch.setattr(entry.signal,'setitimer',lambda kind,seconds:timers.append(seconds))
    monkeypatch.setattr(entry.op,'supervise_case',lambda *args,**kwargs:pytest.fail('file-only entered science'))
    monkeypatch.setattr(entry.op,'execute_child',lambda *args,**kwargs:pytest.fail('file-only entered child'))
    monkeypatch.setattr(entry.op,'bind_completed',lambda *args,**kwargs:{'status':'BOUND_PHASE'})
    monkeypatch.setattr(entry.op,'close_scope',lambda *args,**kwargs:{'status':'INCOMPLETE_NO_RETRY'})
    monkeypatch.setattr(entry.op,'write_closure',lambda *args,**kwargs:writes.append(kwargs['phase']))
    status=entry.main([command,'--phase',phase],release=release,grant=grant)
    assert timers==[entry.a.LIMITS['file_only_seconds'],0]==[7200,0]
    assert status==(0 if command=='binder'else 1)
    assert writes==([]if command=='binder'else[phase])


def test_file_only_sbatch_limits_match_explicit_release_budget():
    import re
    package=Path(op.__file__).parent
    for name in ('binder','closure'):
        body=(package/(name+'.sbatch')).read_text()
        time=re.search(r'^#SBATCH --time=(\d+):(\d+):(\d+)$',body,re.M)
        assert time and sum(int(x)*factor for x,factor in zip(time.groups(),(3600,60,1)))==op.a.LIMITS['file_only_batch_seconds']==8100
        assert '#SBATCH --cpus-per-task=2' in body and '#SBATCH --mem=8192M' in body
    assert op.a.LIMITS['file_only_seconds']==7200
    assert op.a.LIMITS['case_seconds']==7200 and op.a.LIMITS['batch_seconds']==8100
