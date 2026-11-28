"""Finite retained/fresh slot execution. No scheduler or retry path."""
import importlib
import os
from pathlib import Path
import selectors
import signal
import subprocess
import sys
import time
import uuid
from . import operations as o,quota
from .files import canonical,digest,need,verify_ref
from .producers import execution_contract,fresh_cells,slot_receipt,prior_initial_reference
from .science import ROOT,RETAINED,OLD_SHA
from . import sealer


def slot_plan(release,slot):
    need(type(slot)is int and 0<=slot<9,'finite slot required')
    cells=[c for c in release['cells']if c['slot']==slot]
    return dict(trained_here=[c['index']for c in cells if c['index']not in RETAINED],
                retained_verified=[c['index']for c in cells if c['index']in RETAINED])


def recipe(grant):
    value=o.read_json(grant['qualification_recipe_ref']['path'])
    need(value.get('schema')=='z1_thirty_qualification_recipe020'
         and [g['name']for g in value['gates']]==['validate_rewards','verify_contact_sensor','verify_reward_setup'],
         'exact fresh three canonical qualification gates required')
    return value


def qualification_proof(release,grant,compiler):
    root=Path(ROOT)/'qualification';o.verify_terminal_commit(root/'final.json');final=o.read_json(root/'final.json')
    need(final.get('status')=='PASS_FRESH_Q3'and final.get('release_sha256')==digest(release)
         and final.get('grant_sha256')==digest(grant),'fresh bound Q3 PASS required')
    gates=recipe(grant)['gates'];need(len(final.get('gates',[]))==3,'full Q3 result required')
    contract=execution_contract(release,1)
    claim_ref=final.get('claim_ref');verify_ref(claim_ref)
    need(claim_ref['path']==str(root.parent/'claims'/'qualification.json'),'Q3 exclusive claim path differs')
    validate_slot_final(release,grant,None,final,dict(status='PASS_FRESH_Q3',gates=final['gates']),o.read_json(claim_ref['path']))
    for gate,result in zip(gates,final['gates']):
        need(set(result)=={'name','status','declared_contexts','stdout','stderr','compiler','child_result'},'closed Q3 gate receipt required')
        need(result.get('name')==gate['name']and result.get('status')=='PASS_GATE'and result.get('declared_contexts')==gate['declared_contexts'],'Q3 scope differs')
        expected={'stdout':root/gate['name']/'stdout.log','stderr':root/gate['name']/'stderr.log',
                  'compiler':root/gate['name']/'compiler-options.json','child_result':root/gate['name']/'child-result.json'}
        for key,path in expected.items():
            need(result[key]['path']==str(path),'fresh Q3 result path differs')
            o.verify_output_ref(result[key])
        actual=o.read_json(result['child_result']['path'])
        need(actual.get('status')=='GATE_EXIT_ZERO'and actual.get('release_sha256')==digest(release)
             and actual.get('execution_contract_sha256')==digest(contract),'fresh Q3 child result lineage differs')
        compiler.verify_receipt(contract,gate['name'],root/gate['name'],root/(gate['name']+'-private'))
        body=Path(result['stdout']['path']).read_text()+Path(result['stderr']['path']).read_text()
        need(all(marker in body for marker in gate['pass_markers']),'actual qualification marker missing')
        validate_case_receipts(release,grant,None,None,gate,final,compiler)
    return final


def completion(release,index,artifacts):
    if index in RETAINED:retained_failed_slot_reference(release,index)
    sealed=sealer.seal_cell(release,index,frozen_artifacts=artifacts)
    if index not in RETAINED:
        actual=o.read_json(Path(release['cells'][index]['output'])/'train-complete.json')
        expected=dict(schema='z1_recovery_train_complete024',status='COMPLETE',index=index,
            release_sha256=digest(release),execution_contract_sha256=digest(execution_contract(release,index)),
            artifacts=sealed['artifacts'])
        need(canonical(actual)==canonical(expected),'fresh completion/execution seal differs')
    return sealed


def predecessor(release,grant,slot,artifacts,compiler):
    if slot<6:return
    completed_slot(release,grant,slot-6,artifacts,compiler)
    for c in fresh_cells(release,slot):
        ref=completion(release,c['reference_index'],artifacts)['artifacts']
        artifacts.validate_split_reference(c,ref)


def _paths(release,index,gate):
    root=Path(ROOT)
    if gate is None:
        c=release['cells'][index];name=f'cell-{index:02d}'
        return name,Path(c['output']),Path(c['private']),root/'claims'/(name+'.json'),root/'intents'/(name+'.json')
    name=gate['name']
    return name,root/'qualification'/name,root/'qualification'/(name+'-private'),root/'claims'/('gate-'+name+'.json'),root/'intents'/('gate-'+name+'.json')


def _drain(selector,logs,counts,*,enforce=True,guard=None,timeout=.05):
    for key,_ in selector.select(timeout):
        body=os.read(key.fileobj.fileno(),65536)
        if not body:selector.unregister(key.fileobj);key.fileobj.close();continue
        if guard is not None:guard.live()
        logs[key.data].write(body);counts[key.data]+=len(body)
        if enforce:need(counts[key.data]<=16*quota.MIB,'own log byte cap exceeded')


def run_one(release,grant,*,slot,index,gate,parent,allocation,runner,processes,compiler,artifacts,
            guard,budget,clock=time.monotonic,wall=time.time):
    """Exactly one fresh cell or canonical gate. Claim fsync failure stays consumed."""
    admission_seconds=o.Q_ADMISSION_SECONDS if gate else o.ADMISSION_SECONDS
    admission_start=clock();o.require_running(guard);guard.arm(admission_seconds)
    name,output,private,claim_path,intent_path=_paths(release,index,gate)
    need(index not in RETAINED,'retained policies must never execute')
    need(not any(os.path.lexists(p)for p in(output,private,claim_path,intent_path)),'fresh case paths already consumed')
    needed=720 if gate else 7200
    budget(index);issued=wall();o.require_window(grant,now=issued,seconds=needed)
    o.require_allocation_window(guard.allocation_deadline,now=clock(),seconds=needed,seal_seconds=0 if gate else 600)
    if getattr(guard,'slurm_end_epoch',None)is not None:
        o.require_allocation_window(guard.slurm_end_epoch,now=issued,seconds=needed,seal_seconds=0 if gate else 600)
    execution=execution_contract(release,1 if gate else index)
    intent=dict(schema='z1_recovery_intent024',release=release,grant=grant,index=index,slot=slot,gate=gate,
        execution_contract_sha256=digest(execution),parent=parent,allocation=allocation,nonce=uuid.uuid4().hex,
        issued_epoch=issued,deadline_epoch=issued+needed,output=str(output),private=str(private),claim_ref=None,
        child_argv=o.child_command(intent_path,'INTENT_SHA256'))
    child=None;claimed=False;logs={};selector=selectors.DefaultSelector();counts={'stdout':0,'stderr':0};error=None;exit_code=None
    try:
        # Fresh clock/headroom check is adjacent to exclusive consumption.
        o.validate_grant(release,grant,now=wall())
        issued=wall();o.require_window(grant,now=issued,seconds=needed)
        o.require_allocation_window(guard.allocation_deadline,now=clock(),seconds=needed,seal_seconds=0 if gate else 600)
        if getattr(guard,'slurm_end_epoch',None)is not None:
            o.require_allocation_window(guard.slurm_end_epoch,now=issued,seconds=needed,seal_seconds=0 if gate else 600)
        intent['issued_epoch']=issued;intent['deadline_epoch']=issued+needed
        claim=dict(schema='z1_recovery_claim024',release_sha256=digest(release),grant_sha256=digest(grant),
            execution_contract_sha256=intent['execution_contract_sha256'],index=index,gate=None if gate is None else gate['name'],
            parent=parent,allocation=allocation,nonce=intent['nonce'],issued_epoch=issued)
        intent['claim_ref']=o.planned_ref(claim_path,claim)
        o.planned_ref(intent_path,intent)  # Actual full bytes checked before consumption.
        mask=signal.pthread_sigmask(signal.SIG_BLOCK,set())
        try:
            signal.pthread_sigmask(signal.SIG_BLOCK,{signal.SIGTERM,signal.SIGINT,signal.SIGALRM})
            o.require_running(guard)
            need(getattr(guard,'deadline',None)is None,'HOLD_UNCLAIMED: cleanup is active')
            o.finish_admission()
            checked=wall();o.require_window(grant,now=checked,seconds=needed)
            o.require_allocation_window(guard.allocation_deadline,now=clock(),seconds=needed,seal_seconds=0 if gate else 600)
            if getattr(guard,'slurm_end_epoch',None)is not None:
                o.require_allocation_window(guard.slurm_end_epoch,now=checked,seconds=needed,seal_seconds=0 if gate else 600)
            o.require_running(guard)
            need(clock()-admission_start<admission_seconds,'HOLD_UNCLAIMED: case admission budget exceeded')
            guard.arm(intent['deadline_epoch']+60-wall())
            try:o.write_once(claim_path,claim);claimed=True
            except BaseException as exc:claimed=getattr(exc,'claim_consumed',False);raise
            finally:guard.claim_consumed=getattr(guard,'claim_consumed',False)or claimed
            need(intent['claim_ref']==o.reference(claim_path),'actual exclusive claim bytes differ')
            o.write_once(intent_path,intent)
            output.mkdir(mode=0o700);env=o.private_environment(private,os.environ)
            logs={n:open(output/(n+'.log'),'xb',buffering=0)for n in('stdout','stderr')}
            child=runner.start(o.child_command(intent_path,o.sha_file(intent_path)),env,subprocess.PIPE,subprocess.PIPE)
            for n,stream in(('stdout',child.p.stdout),('stderr',child.p.stderr)):
                os.set_blocking(stream.fileno(),False);selector.register(stream,selectors.EVENT_READ,n)
        finally:signal.pthread_sigmask(signal.SIG_SETMASK,mask)
        start=clock();next_own=start;next_global=start+30;next_poll=start
        while True:
            _drain(selector,logs,counts,guard=guard)
            o.require_running(guard)
            tick=clock();now=wall()
            if tick>=next_poll or now>=intent['deadline_epoch']:
                exit_code=child.poll();next_poll=tick+1
                o.require_running(guard)
            if exit_code is not None:break
            need(tick-start<needed and now<intent['deadline_epoch']and now<grant['expires_epoch'],'case deadline exceeded')
            if tick>=next_own:
                quota.check_active(release,scan=processes.tree_bytes,index=index,output=output,private=private)
                next_own=tick+1
            if tick>=next_global:budget(index);next_global=tick+30
        finalization_seconds=min(60,intent['deadline_epoch']+60-wall())
        need(finalization_seconds>0,'parent finalization deadline exceeded')
        guard.arm(finalization_seconds)
        processes._cleanup(child);child=None
        drain_deadline=clock()+1
        while selector.get_map():
            guard.live();need(clock()<drain_deadline,'successful child EOF drain exceeded one second')
            _drain(selector,logs,counts,guard=guard,timeout=.01)
        need(exit_code==0,'child failed; no retry or next cell')
        result=o.read_json(output/'child-result.json')
        validate_child_result(intent,o.sha_file(intent_path),result)
        quota.check_active(release,scan=processes.tree_bytes,index=index,output=output,private=private)
        budget(index);o.validate_grant(release,grant,now=wall());o.verify_source(release)
        compiler.verify_receipt(execution,name,output,private)
        gpu=o.read_json(output/'gpu-runtime.json')
        verify_gpu_record(gpu,allocation)
        if gate:
            body=(output/'stdout.log').read_text()+(output/'stderr.log').read_text()
            need(all(m in body for m in gate['pass_markers']),'fresh Q gate markers missing')
            result=dict(name=name,status='PASS_GATE',declared_contexts=gate['declared_contexts'],
                stdout=o.reference(output/'stdout.log'),stderr=o.reference(output/'stderr.log'),
                compiler=o.reference(output/'compiler-options.json'),child_result=o.reference(output/'child-result.json'))
        else:completion(release,index,artifacts)
    except BaseException as exc:
        error=type(exc).__name__+': '+str(exc);guard.cleanup()
        if child is not None:
            try:processes._cleanup(child)
            except BaseException as cleanup:error+='; cleanup '+str(cleanup)
            child=None
        deadline=time.monotonic()+1
        try:
            while selector.get_map():
                guard.live();need(time.monotonic()<deadline,'stopped pipe drain timeout')
                _drain(selector,logs,counts,enforce=False,guard=guard,timeout=.01)
        except BaseException as drain:error+='; drain '+str(drain)
    finally:
        for stream in logs.values():
            try:guard.live();stream.flush();guard.live();os.fsync(stream.fileno())
            except BaseException as exc:error=error or 'log durability '+str(exc)
            finally:stream.close()
        selector.close()
    if not claimed:raise ValueError('ADMISSION_REFUSED_NO_CLAIM: '+str(error))
    guard.live()
    if error and not output.is_dir():raise o.ConsumedFailure(error)
    terminal=dict(schema='z1_recovery_case_terminal024',status='FAILED_NO_RETRY'if error else'PASS',
        name=name,index=index,error=error,release_sha256=digest(release),grant_sha256=digest(grant),
        execution_contract_sha256=digest(execution),intent=o.reference(intent_path),exit_code=exit_code,retry=False)
    terminal_path=output/'supervisor-terminal.json'
    if not error and getattr(guard,'interrupted',None)is not None:
        error='SupervisorInterrupted: received allocation signal '+str(guard.interrupted)
        terminal.update(status='FAILED_NO_RETRY',error=error)
    if not error:
        child_path=Path(ROOT)/'claims'/((name if gate is None else'gate-'+name)+'.child.json')
        terminal.update(finished_epoch=wall(),records=dict(child=o.reference(child_path),
            child_result=o.reference(output/'child-result.json'),gpu=o.reference(output/'gpu-runtime.json'),
            compiler=o.reference(output/'compiler-options.json')))
        pending=o.terminal_reservation(terminal_path,terminal)
        try:
            need(wall()<intent['deadline_epoch']+60,'parent finalization deadline exceeded')
            quota.check_active(release,scan=processes.tree_bytes,index=index,output=output,private=private,pending_bytes=sum(pending.values()))
            budget(index,pending=pending)
            need(wall()<intent['deadline_epoch']+60,'parent finalization deadline exceeded')
        except BaseException as exc:raise o.ConsumedFailure('terminal reservation failed: '+str(exc))from exc
    guard.live()
    try:o.commit_terminal(terminal_path,terminal,guard)
    except BaseException:
        if error or getattr(guard,'committed_path',None)!=str(terminal_path):raise
    if error:raise o.ConsumedFailure(error)
    return result  # No fallible quota/clock operation after durable PASS.


def supervise(release,grant,*,slot,allocation=None,runner=None,quota_free=quota.ceph_free,other_usage=quota.external_usage):
    """One qualification or fixed slot; retained policies are sealed, never run."""
    start=time.monotonic();started_epoch=time.time();qualify=slot is None;work=Path(ROOT)/('qualification'if qualify else'slots/slot-'+str(slot))
    claimed=False;trained=[];retained=[];gates=[];artifacts=processes=compiler=None;error=None;result=None;initial_budget=None
    seconds=2700 if qualify else 32400
    remaining=o.slurm_remaining(seconds,environ=os.environ,now=time.time())
    with o.Signals(remaining,slurm_end_epoch=int(os.environ['SLURM_JOB_END_TIME']))as guard:
        try:
            o.validate_grant(release,grant,now=time.time());o.verify_package(grant)
            artifacts,processes,compiler=o.verify_source(release,initialize=True)
            admission=importlib.import_module('scripts.z1_timing_noise020.admission')
            facts=dict(environ=os.environ,hostname=__import__('socket').gethostname().split('.')[0],affinity=os.sched_getaffinity(0),
                executable=sys.executable,resolved_executable=str(Path(sys.executable).resolve()),hash_fn=o.sha_file)
            admission.validate_allocation(**facts)
            need(o.argv(os.getpid())==o.parent_command(slot),'exact parent argv differs')
            if allocation is None:
                allocation=importlib.import_module('scripts.z1_credit_critic_campaign').allocation_identity()
            need(allocation['slurm_job_id']==os.environ.get('SLURM_JOB_ID'),'Slurm identity differs')
            parent=dict(o.identity(os.getpid()),argv=o.argv(os.getpid()))
            if not qualify:
                qualification_proof(release,grant,compiler);predecessor(release,grant,slot,artifacts,compiler)
                for i in slot_plan(release,slot)['retained_verified']:completion(release,i,artifacts);retained.append(i)
            cases=recipe(grant)['gates']if qualify else fresh_cells(release,slot)
            for c in cases:
                i=None if qualify else c['index'];gate=c if qualify else None
                _,output,private,claim,intent=_paths(release,i,gate)
                need(not any(os.path.lexists(p)for p in(output,private,claim,intent)),'case path already consumed')
            def budget(active,**kwargs):return quota.check(release,scan=processes.tree_bytes,quota_free=quota_free,other_usage=other_usage,active=active,**kwargs)
            initial_budget=budget(None)
            need(not os.path.lexists(work),'slot already consumed')
            runner=processes._Runner()if runner is None else runner
            claim=Path(ROOT)/'claims'/('qualification.json'if qualify else f'slot-{slot}.json')
            slot_issued=time.time()
            o.require_slot_window(grant,end_epoch=guard.slurm_end_epoch,now=slot_issued,count=len(cases),qualify=qualify)
            need(guard.allocation_deadline-time.monotonic()>=o.slot_seconds(len(cases),qualify=qualify),'HOLD_UNCLAIMED: entire slot monotonic window insufficient')
            mask=signal.pthread_sigmask(signal.SIG_BLOCK,set())
            try:
                signal.pthread_sigmask(signal.SIG_BLOCK,{signal.SIGTERM,signal.SIGINT,signal.SIGALRM})
                o.require_running(guard)
                need(not signal.sigpending()&{signal.SIGTERM,signal.SIGINT,signal.SIGALRM},'HOLD_UNCLAIMED: pending allocation signal')
                try:o.write_once(claim,dict(schema='z1_recovery_slot_claim024',release_sha256=digest(release),grant_sha256=digest(grant),
                        parent=parent,allocation=allocation,issued_epoch=slot_issued,nonce=uuid.uuid4().hex));claimed=True
                except BaseException as exc:claimed=getattr(exc,'claim_consumed',False);raise
                finally:guard.claim_consumed=claimed
            finally:signal.pthread_sigmask(signal.SIG_SETMASK,mask)
            work.mkdir(mode=0o700)
            for c in cases:
                index=None if qualify else c['index'];gate=c if qualify else None
                outcome=run_one(release,grant,slot=slot,index=index,gate=gate,parent=parent,allocation=allocation,
                    runner=runner,processes=processes,compiler=compiler,artifacts=artifacts,guard=guard,budget=budget)
                if qualify:gates.append(outcome)
                else:trained.append(index)
                o.require_running(guard)
                need(not guard.cancel_requested,'cancellation after durable case; no further physical cell')
            o.require_running(guard)
            guard.arm((0 if qualify else 600)+o.PUBLICATION_SECONDS)
            if qualify:result=dict(status='PASS_FRESH_Q3',gates=gates)
            else:
                result=sealer.seal_slot(release,slot,frozen_artifacts=artifacts)
                need(result['trained_here']==trained and result['retained_verified']==retained,'mixed slot partition differs')
            result.update(schema='z1_recovery_slot_final024',release_sha256=digest(release),grant_sha256=digest(grant),slurm_end_epoch=int(os.environ['SLURM_JOB_END_TIME']),
                          allocation=allocation,parent=parent,claim_ref=o.reference(claim),started_epoch=started_epoch,finished_epoch=time.time(),
                          elapsed_seconds=time.monotonic()-start,retry=False,quota_at_claim=initial_budget,
                          quota_before_terminal=budget(None),external_commitment=dict(origin_path=quota.EXTERNAL_ROOT+'/configs/budget.json',
                          origin_sha256=o.EXTERNAL_BUDGET_SHA,immutable_copy=grant['external_budget_ref'],cap_bytes=quota.EXTERNAL_CAP))
            final_path=work/'final.json'
            budget(None,pending=o.terminal_reservation(final_path,result))
            guard.live();o.commit_terminal(final_path,result,guard)
            return result
        except BaseException as exc:
            if result is not None and guard.committed_path==str(work/'final.json'):return result
            error=type(exc).__name__+': '+str(exc)
            if not claimed:return dict(status='ADMISSION_REFUSED_NO_CLAIM',error=error)
            guard.cleanup();guard.live()
            failure=dict(schema='z1_recovery_slot_final024',status='FAILED_NO_RETRY',error=error,
                release_sha256=digest(release),grant_sha256=digest(grant),trained_here=trained,retained_verified=retained,
                allocation=allocation,retry=False,quota_at_claim=initial_budget)
            if work.is_dir()and not(work/'final.json').exists():guard.live();o.write_once(work/'final.json',failure)
            return failure


def execute_child(intent_path,intent_sha):
    """Only this fully checked claimed path can call original factories/control gates."""
    for stream in(sys.stdout,sys.stderr):
        if hasattr(stream,'reconfigure'):stream.reconfigure(line_buffering=True,write_through=True)
    need(o.sha_file(intent_path)==intent_sha,'intent SHA differs')
    intent=o.read_json(intent_path);release=intent['release'];grant=intent['grant']
    fields={'schema','release','grant','index','slot','gate','execution_contract_sha256','parent','allocation',
            'nonce','issued_epoch','deadline_epoch','output','private','claim_ref','child_argv'}
    need(set(intent)==fields and intent['schema']=='z1_recovery_intent024','exact recovery child intent required')
    o.validate_grant(release,grant,now=time.time());o.verify_package(grant)
    index,gate=intent['index'],intent['gate']
    need(index not in RETAINED,'retained policy execution prohibited')
    if gate is None:need(release['cells'][index]in fresh_cells(release,intent['slot']),'fresh cell outside slot')
    else:need(index is None and gate in recipe(grant)['gates']and intent['slot']is None,'gate outside fresh Q3')
    name,output,private,claim,path=_paths(release,index,gate)
    need(str(path)==str(intent_path)and intent['output']==str(output)and intent['private']==str(private),'child paths differ')
    need(o.argv(os.getpid())==o.child_command(path,intent_sha)
         and intent['child_argv']==o.child_command(path,'INTENT_SHA256'),'exact child argv differs')
    parent=intent['parent'];actual=o.identity(os.getppid())
    need(actual=={k:parent[k]for k in('pid','startticks')}and o.argv(parent['pid'])==parent['argv']==o.parent_command(intent['slot']),'living parent identity/argv differs')
    need(intent['issued_epoch']<=time.time()<intent['deadline_epoch']<=grant['expires_epoch']
         and intent['deadline_epoch']-intent['issued_epoch']==(720 if gate else 7200),'case clock differs')
    need(uuid.UUID(hex=intent['nonce']).hex==intent['nonce'],'nonce differs')
    verify_ref(intent['claim_ref']);need(intent['claim_ref']['path']==str(claim),'claim path differs')
    expected=dict(schema='z1_recovery_claim024',release_sha256=digest(release),grant_sha256=digest(grant),
        execution_contract_sha256=intent['execution_contract_sha256'],index=index,gate=None if gate is None else gate['name'],
        parent=parent,allocation=intent['allocation'],nonce=intent['nonce'],issued_epoch=intent['issued_epoch'])
    need(o.read_json(claim)==expected,'exclusive claim lineage differs')
    artifacts,_,compiler=o.verify_source(release,initialize=True)
    admission=importlib.import_module('scripts.z1_timing_noise020.admission')
    admission.validate_allocation(environ=os.environ,hostname=__import__('socket').gethostname().split('.')[0],affinity=os.sched_getaffinity(0),
        executable=sys.executable,resolved_executable=str(Path(sys.executable).resolve()),hash_fn=o.sha_file)
    runtime=importlib.import_module('scripts.z1_credit_critic_campaign')
    need(runtime.allocation_identity()==intent['allocation'],'child Slurm/GPUUUID/allocation differs')
    import ctypes
    need(ctypes.CDLL(None).prctl(1,signal.SIGTERM)==0 and os.getppid()==parent['pid'],'parent-death binding unavailable')
    o.verify_private(private,os.environ)
    execution=execution_contract(release,1 if gate else index)
    need(digest(execution)==intent['execution_contract_sha256'],'actual deterministic execution contract differs')
    o.write_once(Path(ROOT)/'claims'/((name if not gate else'gate-'+name)+'.child.json'),
        dict(schema='z1_recovery_child024',identity=o.identity(os.getpid()),parent=parent,argv=o.argv(os.getpid()),
             intent_sha256=intent_sha,release_sha256=digest(release),nonce=intent['nonce']))
    os.chdir(private);sys.pycache_prefix=str(private/'pycache');sys.path.insert(1,o.SITE)
    execution_started=time.time();compiler.configure(execution,private,output,name)
    try:
        import torch
        o.write_once(output/'gpu-runtime.json',runtime.verify_cuda_device(torch,intent['allocation']))
        torch.set_num_threads(4);torch.set_num_interop_threads(4)
        if gate:
            original_worker=importlib.import_module('scripts.z1_timing_noise020.worker')
            original_worker.run_qualification_gate(execution,gate,compiler_private=private)
            result=dict(status='GATE_EXIT_ZERO')
        else:
            import src.tasks
            from scripts.train import run_train
            family=admission.FAMILIES[release['cells'][index]['family']]
            adapter=importlib.import_module(family);cell=release['cells'][index];local=cell['training_index']
            need(adapter.cell_for_index(local)==cell['training_cell'],'frozen scientific cell differs')
            for module in runtime.RUNTIME_MODULES.values():importlib.import_module(module)
            runtime.verify_import_origins(execution,Path(release['source_root']))
            task,cfg=adapter.build_train_config(local)
            ref=prior_initial_reference(release,index)
            if ref is not None:reference=o.read_json(ref['path'])
            elif cell['reference_index']!=index:
                completion(release,cell['reference_index'],artifacts)
                reference=o.read_json(Path(release['cells'][cell['reference_index']]['output'])/'initial-state.json')
            else:reference=None
            o.validate_grant(release,grant,now=time.time());need(time.time()<intent['deadline_epoch'],'expired before scientific path')
            compiler.verify_configured(execution,private)
            with adapter.selected_checkpoint_saves(local,output),adapter.matched_initial_state_gate(local,output,enable_trace=True,reference_initial_state=reference):
                compiler.verify_configured(execution,private);run_train(task,cfg,output/'train')
            sealed=sealer.seal_cell(release,index,frozen_artifacts=artifacts)
            complete=dict(schema='z1_recovery_train_complete024',status='COMPLETE',index=index,
                release_sha256=digest(release),execution_contract_sha256=digest(execution),artifacts=sealed['artifacts'])
            o.write_once(output/'train-complete.json',complete);result=dict(status='COMPLETE',index=index)
        compiler.verify_configured(execution,private)
        runtime.verify_import_origins(execution,Path(release['source_root']))
        o.validate_grant(release,grant,now=time.time());need(time.time()<intent['deadline_epoch'],'child exceeded case deadline')
        result.update(release_sha256=digest(release),execution_contract_sha256=digest(execution),intent_sha256=intent_sha,
            nonce=intent['nonce'],parent=parent,allocation=intent['allocation'],
            execution_timing=dict(started_epoch=execution_started,finished_epoch=time.time()))
        validate_child_result(intent,intent_sha,result)
        o.write_once(output/'child-result.json',result);return result
    except BaseException as exc:
        if not(output/'failure.json').exists():o.write_once(output/'failure.json',dict(status='FAILED_NO_RETRY',error=str(exc),release_sha256=digest(release)))
        raise


def audit_whole_campaign(release,grant,*,frozen_artifacts):
    """Read-only future binder seam; no old failed slot can impersonate completion."""
    o.validate_grant(release,grant,now=grant['issued_epoch'])  # Historical file audit, never execution admission.
    _,_,compiler=o.verify_source(release)
    q3=qualification_proof(release,grant,compiler)
    slots=[];job_ids=[];finals=[]
    for slot in range(9):
        actual,current=completed_slot(release,grant,slot,frozen_artifacts,compiler)
        need(q3['finished_epoch']<=actual['started_epoch'],'training predates actual fresh Q3')
        job_ids.append(actual['allocation']['slurm_job_id']);slots.append(current);finals.append(actual)
    need(len(set(job_ids))==9,'nine distinct new allocation jobs required')
    need(q3['allocation']['slurm_job_id']not in job_ids,'fresh Q3 needs its distinct qualification job')
    for slot in range(6,9):need(finals[slot-6]['finished_epoch']<=finals[slot]['started_epoch'],'B slot predates its exact new A predecessor')
    cells=[completion(release,i,frozen_artifacts)['artifacts']for i in range(30)]
    sealer.validate_whole30_initial_matching(release,cells,frozen_artifacts=frozen_artifacts)
    return dict(status='FULL30_MIXED_VERIFIED_NO_AUTHORITY',retained_verified=list(RETAINED),trained_here=[c['index']for c in fresh_cells(release)],slots=slots,cells=cells,producer_jobs=job_ids)


def validate_child_result(intent,pin,result):
    import math
    expected=dict(status='GATE_EXIT_ZERO'if intent['gate']else'COMPLETE',release_sha256=digest(intent['release']),
        execution_contract_sha256=intent['execution_contract_sha256'],intent_sha256=pin,nonce=intent['nonce'],
        parent=intent['parent'],allocation=intent['allocation'])
    if intent['gate']is None:expected['index']=intent['index']
    need(set(result)==set(expected)|{'execution_timing'}and all(canonical(result.get(k))==canonical(v)for k,v in expected.items()),'bound child result identity differs')
    timing=result.get('execution_timing',{});start,finish=timing.get('started_epoch'),timing.get('finished_epoch')
    need(set(timing)=={'started_epoch','finished_epoch'}and all(type(v)in(int,float)and math.isfinite(v)for v in(start,finish))
         and intent['issued_epoch']<=start<=finish<=intent['deadline_epoch']<=intent['grant']['expires_epoch'],
         'original child execution clock differs')


def validate_case_receipts(release,grant,index,slot,gate,final,compiler):
    """Historical file-only join, shared by Q3, predecessors and whole30 closure."""
    import math
    name,output,private,claim_path,intent_path=_paths(release,index,gate)
    intent=o.read_json(intent_path);pin=o.sha_file(intent_path)
    fields={'schema','release','grant','index','slot','gate','execution_contract_sha256','parent','allocation',
            'nonce','issued_epoch','deadline_epoch','output','private','claim_ref','child_argv'}
    execution=execution_contract(release,1 if gate else index)
    expected=dict(schema='z1_recovery_intent024',release=release,grant=grant,index=index,slot=slot,gate=gate,
        execution_contract_sha256=digest(execution),parent=final['parent'],allocation=final['allocation'],
        output=str(output),private=str(private),child_argv=o.child_command(intent_path,'INTENT_SHA256'))
    need(set(intent)==fields and all(canonical(intent.get(k))==canonical(v)for k,v in expected.items()),'case intent/slot/allocation differs')
    need(type(intent['nonce'])is str and uuid.UUID(hex=intent['nonce']).hex==intent['nonce'],'case nonce differs')
    issue,end=intent['issued_epoch'],intent['deadline_epoch'];seconds=720 if gate else 7200
    need(all(type(v)in(int,float)and math.isfinite(v)for v in(issue,end))
         and final['started_epoch']<=issue<=final['finished_epoch']
         and grant['issued_epoch']<=issue and end-issue==seconds and end+60+60<=grant['expires_epoch'],
         'case original authority/slot clock differs')
    need(issue>=o.read_json(final['claim_ref']['path'])['issued_epoch'],'case predates exclusive slot claim')
    o.require_allocation_window(final['slurm_end_epoch'],now=issue,seconds=seconds,seal_seconds=0 if gate else 600)
    verify_ref(intent['claim_ref']);need(intent['claim_ref']['path']==str(claim_path),'case claim path differs')
    expected_claim=dict(schema='z1_recovery_claim024',release_sha256=digest(release),grant_sha256=digest(grant),
        execution_contract_sha256=digest(execution),index=index,gate=None if gate is None else name,
        parent=final['parent'],allocation=final['allocation'],nonce=intent['nonce'],issued_epoch=issue)
    need(canonical(o.read_json(claim_path))==canonical(expected_claim),'case exclusive claim lineage differs')
    o.verify_terminal_commit(output/'supervisor-terminal.json')
    terminal=o.read_json(output/'supervisor-terminal.json')
    expected_terminal=dict(schema='z1_recovery_case_terminal024',status='PASS',name=name,index=index,error=None,
        release_sha256=digest(release),grant_sha256=digest(grant),execution_contract_sha256=digest(execution),
        intent=o.reference(intent_path),exit_code=0,retry=False)
    need(set(terminal)==set(expected_terminal)|{'records','finished_epoch'}
         and all(canonical(terminal.get(k))==canonical(v)for k,v in expected_terminal.items()),'case terminal identity/PASS differs')
    finish=terminal['finished_epoch']
    need(type(finish)in(int,float)and math.isfinite(finish)and issue<=finish<=final['finished_epoch']and finish<end+60,'case terminal clock differs')
    child_path=Path(ROOT)/'claims'/((name if gate is None else'gate-'+name)+'.child.json')
    paths=dict(child=child_path,child_result=output/'child-result.json',gpu=output/'gpu-runtime.json',compiler=output/'compiler-options.json')
    need(set(terminal['records'])==set(paths),'closed case provenance references required')
    for key,path in paths.items():
        ref=terminal['records'][key];need(ref['path']==str(path),'case provenance path differs');o.verify_output_ref(ref)
    child=o.read_json(child_path)
    expected_child=dict(schema='z1_recovery_child024',parent=final['parent'],argv=o.child_command(intent_path,pin),
        intent_sha256=pin,release_sha256=digest(release),nonce=intent['nonce'])
    identity=child.get('identity',{})
    need(set(child)==set(expected_child)|{'identity'}and all(canonical(child.get(k))==canonical(v)for k,v in expected_child.items())
         and set(identity)=={'pid','startticks'}and type(identity['pid'])is int and identity['pid']>1
         and identity['pid']!=final['parent']['pid']and type(identity['startticks'])is str and identity['startticks'].isdigit(),
         'actual child PID/startticks/argv/nonce differs')
    result=o.read_json(output/'child-result.json');validate_child_result(intent,pin,result)
    need(result['execution_timing']['finished_epoch']<=finish,'case terminal predates actual child finish')
    verify_gpu_record(o.read_json(output/'gpu-runtime.json'),final['allocation'])
    compiler.verify_receipt(execution,name,output,private)


def completed_slot(release,grant,slot,artifacts,compiler):
    o.verify_terminal_commit(Path(ROOT)/'slots'/f'slot-{slot}'/'final.json')
    actual=o.read_json(Path(ROOT)/'slots'/f'slot-{slot}'/'final.json')
    current=sealer.seal_slot(release,slot,frozen_artifacts=artifacts)
    ref=actual.get('claim_ref');verify_ref(ref)
    need(ref['path']==str(Path(ROOT)/'claims'/f'slot-{slot}.json'),'mixed slot claim path differs')
    claim=o.read_json(ref['path']);validate_slot_final(release,grant,slot,actual,current,claim)
    for c in fresh_cells(release,slot):
        validate_case_receipts(release,grant,c['index'],slot,None,actual,compiler)
        need(o.read_json(Path(c['output'])/'supervisor-terminal.json')['finished_epoch']>=claim['issued_epoch'],'case predates slot claim')
    return actual,current


def verify_gpu_record(record,allocation):
    need(type(record.get('logical_device'))is int and record['logical_device']==0,'actual logical GPU receipt differs')
    need(uuid.UUID(record['gpu_uuid'].removeprefix('GPU-'))==uuid.UUID(allocation['gpu_uuid'].removeprefix('GPU-')),'actual GPU UUID receipt differs')


OLD_FAILED_SLOT_REFS = {0: {'path': '/cephhome/eunikhilr/campaigns/z1-training-thirty-20261030-v2/slots/slot-0/final.json', 'size': 912, 'sha256': '068c34b218392a6ec64ad769ed5ca8cace47a9cee93058066bb701f63f7ee33a'}, 3: {'path': '/cephhome/eunikhilr/campaigns/z1-training-thirty-20261030-v2/slots/slot-3/final.json', 'size': 939, 'sha256': '8a8fe459135de8531d1578e47d8946e2ee2efce1276ec00ce08fffdd5c78e311'}, 4: {'path': '/cephhome/eunikhilr/campaigns/z1-training-thirty-20261030-v2/slots/slot-4/final.json', 'size': 938, 'sha256': '0a3db1be76cfbf8d0eb3b25e741d7dfdb9a0534d4537cda35ed3475b6f34bcfe'}, 5: {'path': '/cephhome/eunikhilr/campaigns/z1-training-thirty-20261030-v2/slots/slot-5/final.json', 'size': 938, 'sha256': '817193f994115acd4f053c64194731627ecb1f5cf5d75ff623697532c30253b0'}}
OLD_FAILED_SLOT_JOBS = {0: '48951832', 3: '48951838', 4: '48951839', 5: '48951840'}

def retained_failed_slot_reference(release,index):
    need(index in RETAINED,'retained failed-slot provenance only')
    slot=release['cells'][index]['slot'];ref=OLD_FAILED_SLOT_REFS[slot]
    verify_ref(ref);actual=o.read_json(ref['path'])
    need(actual.get('schema')=='z1_thirty_slot020'and actual.get('status')=='FAILED_NO_RETRY'
         and actual.get('manifest_sha256')==OLD_SHA and actual.get('slot')==slot
         and actual.get('job_id')==OLD_FAILED_SLOT_JOBS[slot]and index in actual.get('completed',[])
         and actual.get('error')=='ValueError: quota floor/future reservation exceeded',
         'actual original failed-slot lineage differs')
    return dict(ref)


def validate_slot_final(release,grant,slot,actual,recomputed,claim):
    """Exact saved science seals plus claimed new job/grant/parent/time identity."""
    import math,re
    need(actual.get('schema')=='z1_recovery_slot_final024'and actual.get('release_sha256')==digest(release)
         and actual.get('grant_sha256')==digest(grant)and actual.get('retry')is False,
         'mixed final grant/schema differs')
    need(all(canonical(actual.get(k))==canonical(v)for k,v in recomputed.items()),'recorded mixed science seals differ')
    need(claim.get('schema')=='z1_recovery_slot_claim024'and claim.get('release_sha256')==digest(release)
         and claim.get('grant_sha256')==digest(grant),'mixed slot claim grant differs')
    allocation=actual.get('allocation');need(type(allocation)is dict and allocation==claim.get('allocation'),'mixed allocation/claim differs')
    need(set(allocation)=={'slurm_job_id','gpu_uuid','cuda_visible_devices','hostname'}
         and re.fullmatch('[1-9][0-9]*',allocation.get('slurm_job_id',''))
         and re.fullmatch('(?:[0-9]+|GPU-[0-9a-fA-F-]+)',allocation.get('cuda_visible_devices',''))
         and type(allocation.get('hostname'))is str and bool(allocation['hostname']),
         'actual new Slurm/GPU allocation identity required')
    uuid.UUID(allocation['gpu_uuid'].removeprefix('GPU-'))
    parent=actual.get('parent');need(type(parent)is dict and parent==claim.get('parent')
         and set(parent)=={'pid','startticks','argv'}and type(parent['pid'])is int and parent['pid']>1
         and type(parent['startticks'])is str and parent['startticks'].isdigit()
         and parent['argv']==o.parent_command(slot),'new parent PID/startticks/argv differs')
    need(type(claim.get('nonce'))is str and uuid.UUID(hex=claim['nonce']).hex==claim['nonce'],'slot claim nonce differs')
    start,issue,finish=actual.get('started_epoch'),claim.get('issued_epoch'),actual.get('finished_epoch')
    elapsed=actual.get('elapsed_seconds')
    need(all(type(v)in(int,float)and math.isfinite(v)for v in(start,issue,finish,elapsed))
         and grant['issued_epoch']<=start<=issue<=finish<grant['expires_epoch']
         and 0<=elapsed<=(2700 if slot is None else 32400)and finish-start<=(2700 if slot is None else 32400),
         'original slot authority/execution clock differs')
    end=actual.get('slurm_end_epoch')
    need(type(end)is int and end>finish+180,'stored actual Slurm end/margin differs')
    o.require_slot_window(grant,end_epoch=end,now=issue,count=len(recomputed['gates']if slot is None else recomputed['trained_here']),qualify=slot is None)
