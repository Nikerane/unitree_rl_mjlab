"""Finite sequential allocation worker; no scheduler, retries or imports of ML."""
import importlib
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time
from . import admission as a,compiler
from .processes import process_identity, _Runner, _cleanup, tree_bytes

PREPARATION='/cephhome/eunikhilr/campaigns/z1-training-thirty-20261030-preparation022'
CACHE_KEYS=('XDG_CACHE_HOME','TORCH_HOME','TRITON_CACHE_DIR','NUMBA_CACHE_DIR','MPLCONFIGDIR',
            'PYTHONPYCACHEPREFIX','TMPDIR','TMP','TEMP','WARP_CACHE_PATH','CUDA_CACHE_PATH','TORCHINDUCTOR_CACHE_DIR')

def adapter_module(family):
    a.need(family in a.FAMILIES,'unknown training family')
    return importlib.import_module(a.FAMILIES[family])
def case_command(release,intent_path,intent_sha):
    return [a.PYTHON,'-B','-I','-S',release['source_root']+'/scripts/z1_timing_noise020/__main__.py',
            '--intent',str(intent_path),'--intent-sha',intent_sha]
def budget(release,quota_free):
    root=Path(release['root']);limits=release['limits'];prep=tree_bytes(PREPARATION)
    a.need(prep<=128*a.MIB,'preparation archive/control cap exceeded')
    used=tree_bytes(root)+prep;classified=0
    for cell in release['cells']:
        output,private=tree_bytes(cell['output']),tree_bytes(cell['private'])
        a.need(output<=limits['output_bytes'],f"cell output cap: path={cell['output']} measured_bytes={output} cap_bytes={limits['output_bytes']}")
        a.need(private<=limits['private_bytes'],f"cell private cap: path={cell['private']} measured_bytes={private} cap_bytes={limits['private_bytes']}")
        classified+=output+private
    qualification=tree_bytes(root/'qualification')
    a.need(qualification<=limits['qualification_bytes'],'qualification cap exceeded')
    for folder in (root/'batchlogs',Path(PREPARATION)/'batchlogs'):
        if folder.exists():
            for p in folder.iterdir():a.need(a.regular_path(p).stat().st_size<=512*1024,'outer batch log cap exceeded')
    a.need(used-classified-qualification<=limits['control_bytes'],'source/control cap exceeded')
    free=quota_free();a.need(type(free) is int and free>=a.required_free(used),'quota floor/future reservation exceeded')
    return used

def sample_private(private,cap,state,*,now):
    """Bounded sampled peak, including all scratch; not a continuous peak claim."""
    private=Path(private);measured=tree_bytes(private)
    categories={name:tree_bytes(private/name) for name in ('cache','tmp','pycache','mpl')}
    categories['other']=max(0,measured-sum(categories.values()))
    state['samples']=state.get('samples',0)+1
    if 'peak_bytes' not in state or measured>=state['peak_bytes']:
        state.update(path=str(private),peak_bytes=measured,cap_bytes=cap,at_seconds=now,
                     categories=categories,semantics='SAMPLED_PRIVATE_BYTES_NOT_CONTINUOUS_PEAK')
    a.need(measured<=cap,f'private cap: path={private} measured_bytes={measured} cap_bytes={cap} categories={categories}')
    return measured

def verify_gpu_record(path,identity):
    import uuid
    record=a.read_json(path)
    a.need(type(record.get('logical_device')) is int and record['logical_device']==0,'logical GPU receipt differs')
    a.need(uuid.UUID(record['gpu_uuid'].removeprefix('GPU-'))==uuid.UUID(identity['gpu_uuid'].removeprefix('GPU-')),'actual GPU receipt differs')
    return record

def read_recipe(release):
    ref=release['qualification_recipe_ref'];a.verify_inventory({'recipe':ref});recipe=a.read_json(ref['path'])
    a.need(set(recipe)=={'schema','gates'} and recipe['schema']=='z1_thirty_qualification_recipe020','qualification recipe schema differs')
    names=('validate_rewards','verify_contact_sensor','verify_reward_setup')
    a.need(type(recipe['gates']) is list and len(recipe['gates'])==3,'exact three qualification gates required')
    for gate,name in zip(recipe['gates'],names):
        a.need(set(gate)=={'name','script','argv','pass_markers','declared_contexts'} and gate['name']==name,'gate fields differ')
        script=Path(gate['script'])
        a.need(not script.is_absolute() and '..' not in script.parts and script.name==name+'.py'
               and gate['script'] in release['source_files'],'gate script outside frozen source')
        a.need(type(gate['argv']) is list and all(type(x) is str for x in gate['argv']),'gate argv differs')
        a.need(type(gate['pass_markers']) is list and gate['pass_markers'] and all(type(x) is str and x for x in gate['pass_markers']),'PASS markers required')
    return recipe

def qualification_proof(release):
    receipt=a.read_json(Path(release['root'])/'qualification/final.json')
    a.need(receipt.get('status')=='PASS' and receipt.get('manifest_sha256')==a.digest(release)
           and receipt.get('recipe_sha256')==release['qualification_recipe_ref']['sha256'],'genuine bound qualification PASS required')
    recipe=read_recipe(release)
    a.need(len(receipt.get('gates',[]))==3 and type(receipt.get('job_id')) is str and receipt['job_id'].isdigit(),'qualification receipt incomplete')
    for gate,evidence in zip(recipe['gates'],receipt['gates']):
        a.need(evidence['name']==gate['name'] and evidence['exit_code']==0 and evidence['declared_contexts']==gate['declared_contexts'],'gate receipt mismatch')
        output=Path(release['root'])/'qualification'/gate['name']
        private=Path(release['root'])/'qualification'/(gate['name']+'-private')
        compiler.verify_receipt(release,gate['name'],output,private)
        from .artifacts import file_ref
        a.need(evidence.get('compiler')==file_ref(output/'compiler-options.json'),'qualification compiler binding differs')
        a.verify_inventory({'stdout':evidence['stdout'],'stderr':evidence['stderr'],'compiler':evidence['compiler']})
        body=Path(evidence['stdout']['path']).read_text()+Path(evidence['stderr']['path']).read_text()
        a.need(all(marker in body for marker in gate['pass_markers']),'qualification PASS marker missing')
    return receipt

def predecessor_proof(release,slot):
    # Three independent C slots plus three A -> B seed chains admit at most6.
    if slot<6:return
    from .artifacts import seal_slot,validate_split_reference
    previous=slot-6
    receipt=a.read_json(Path(release['root'])/'slots'/f'slot-{previous}'/'final.json')
    a.need(receipt.get('status')=='COMPLETE' and receipt.get('manifest_sha256')==a.digest(release),'predecessor allocation incomplete')
    artifacts=seal_slot(release,previous)
    a.need(receipt.get('artifacts')==artifacts,'predecessor final artifact proof differs')
    controls={result['index']:result for result in artifacts['cells']}
    for cell in a.slot_cells(release,slot):
        reference=a.reference_index(cell)
        a.need(reference in controls,'matching A50 control missing')
        validate_split_reference(cell,controls[reference])
    proof=a.read_json(release['split_equivalence_ref']['path'])
    a.need(proof.get('status')=='PASS' and proof.get('scope')=='split_alpha1_matches_A50'
           and proof.get('source_files_sha256')==a.digest(release['source_files']),'split equivalence proof differs')


def configure_sys_path(release):
    import sysconfig
    a.need(not any(k=='src' or k.startswith(('src.','mjlab','torch','mujoco')) for k in sys.modules),'ambient scientific imports forbidden')
    stdlib=Path(sysconfig.get_path('stdlib')).resolve();allowed=[]
    for path in sys.path:
        if not path or 'site-packages' in path or 'dist-packages' in path:continue
        p=Path(path).resolve()
        if p==stdlib or stdlib in p.parents or p.suffix=='.zip':allowed.append(str(p))
    sys.path[:]=[release['source_root'],'/cephhome/eunikhilr/repos/unitree_rl_mjlab/.venv/lib/python3.12/site-packages',*allowed]

def private_environment(private,environ):
    private=Path(private);a.need(not os.path.lexists(private),'private path already consumed');private.mkdir(mode=0o700)
    env=dict(environ)
    for name in ('cache','tmp','mpl','pycache'):(private/name).mkdir()
    for key in CACHE_KEYS:
        group='tmp' if key in ('TMPDIR','TMP','TEMP') else 'mpl' if key=='MPLCONFIGDIR' else 'pycache' if key=='PYTHONPYCACHEPREFIX' else 'cache'
        env[key]=str(private/group)
    return env

def verify_private(private,environ):
    for key in CACHE_KEYS:
        group='tmp' if key in ('TMPDIR','TMP','TEMP') else 'mpl' if key=='MPLCONFIGDIR' else 'pycache' if key=='PYTHONPYCACHEPREFIX' else 'cache'
        p=Path(private)/group
        a.need(p.is_dir() and not p.is_symlink() and environ.get(key)==str(p),'private cache binding differs')

def _supervise(release,approval,*,slot,now,quota_free,allocation,runner=None,clock=time.monotonic,
               started_at=None,parent_identity=None,seal=None,poll_interval=1.):
    start=clock() if started_at is None else started_at;entered=clock()
    qualification=slot is None;name='qualification' if qualification else f'slot-{slot}'
    completed=[];child=None;error=None;artifacts=None;signals={};status='FAILED_NO_RETRY'
    claimed=False;work=None;active_private=None;private_peaks={}
    try:
        a.need(threading.current_thread() is threading.main_thread(),'main thread supervisor required')
        a.need(signal.getitimer(signal.ITIMER_REAL)==(0.,0.),'existing timer conflicts')
        def stop(signum,frame):
            for sig in signals:signal.signal(sig,signal.SIG_IGN)
            raise InterruptedError('allocation signal '+str(signum))
        for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGALRM):signals[sig]=signal.signal(sig,stop)
        a.need(a.validate_release(release,now,approval).authorized,'root approval required')
        root=Path(release['root']);work=root/'qualification' if qualification else root/'slots'/name
        wall=release['limits']['qualification_seconds' if qualification else 'allocation_seconds']
        signal.setitimer(signal.ITIMER_REAL,max(.001,wall-release['limits']['cleanup_seconds']-(clock()-start)))
        a.validate_allocation(**allocation['facts'])
        a.verify_inventory(a.inventory_for(release));a.verify_source_closure(release)
        budget(release,quota_free)
        if qualification:cases=read_recipe(release)['gates']
        else:qualification_proof(release);predecessor_proof(release,slot);cases=a.slot_cells(release,slot)
        parent=parent_identity or process_identity(os.getpid())
        parent_command=[x.decode() for x in Path('/proc/self/cmdline').read_bytes().split(b'\0')[:-1]]
        a.need(parent_command[:4]==[a.PYTHON,'-B','-I','-S'],'parent exact -B -I -S argv required')
        claim=root/'claims'/(name+'.json')
        a.need(not os.path.lexists(claim) and not os.path.lexists(work),'slot or qualification already consumed')
        for case in cases:
            cid=case['name'] if qualification else f"cell-{case['index']:02d}"
            paths=[root/'intents'/(cid+'.json'),root/'claims'/(cid+'.json'),root/'claims'/(cid+'.child.json')]
            if not qualification:paths.extend(Path(case[k]) for k in ('output','private'))
            a.need(not any(os.path.lexists(path) for path in paths),'child paths already consumed')
        def check():
            a.validate_release(release,now+clock()-entered,approval)
            a.need(clock()-start<wall-release['limits']['cleanup_seconds'],'outer allocation timeout')
            if active_private is not None:
                cid,private,cap=active_private
                sample_private(private,cap,private_peaks.setdefault(cid,{}),now=clock()-start)
            budget(release,quota_free)
        check()
        # All read-only admission finished before capability preparation or writes.
        # The GPU query has already finished in the bootstrap.
        runner=runner or _Runner()
        (root/'claims').mkdir(exist_ok=True)
        mask=signal.pthread_sigmask(signal.SIG_BLOCK,set(signals))
        try:
            fd=os.open(claim,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
            claimed=True  # O_EXCL succeeded: even a later write/fsync failure consumes it.
            with os.fdopen(fd,'wb') as stream:
                stream.write(a.canonical(dict(parent=parent,allocation=allocation['identity'],manifest_sha256=a.digest(release)))+b'\n')
                stream.flush();os.fsync(stream.fileno())
        finally:signal.pthread_sigmask(signal.SIG_SETMASK,mask)
        work.parent.mkdir(exist_ok=True);work.mkdir(mode=0o700)
        for folder in ('intents','outputs','private'):(root/folder).mkdir(exist_ok=True)
        for case in cases:
            check();case_start=clock();cid=case['name'] if qualification else f"cell-{case['index']:02d}"
            output=work/cid if qualification else Path(case['output']);private=work/(cid+'-private') if qualification else Path(case['private'])
            output.mkdir(mode=0o700);env=private_environment(private,os.environ|dict(allocation['facts']['environ']))
            active_private=(cid,private,release['limits']['gate_private_bytes' if qualification else 'private_bytes'])
            intent=dict(schema='z1_thirty_intent020',release=release,approval=approval,slot=slot,case=case,
                        output=str(output),private=str(private),parent=parent,parent_command=parent_command,allocation=allocation['identity'])
            path=root/'intents'/(cid+'.json');pin=a.digest(intent);command=case_command(release,path,pin)
            a.claim_once(root/'claims'/(cid+'.json'),dict(intent_sha256=pin,command=command,parent=parent))
            a.claim_once(path,intent)
            limit=release['limits']['gate_seconds' if qualification else 'case_seconds']
            signal.setitimer(signal.ITIMER_REAL,max(.001,min(limit,wall-release['limits']['cleanup_seconds']-(clock()-start))))
            with (output/'stdout.log').open('xb') as stdout,(output/'stderr.log').open('xb') as stderr:
                mask=signal.pthread_sigmask(signal.SIG_BLOCK,set(signals))
                try:child=runner.start(command,env,stdout,stderr)
                finally:signal.pthread_sigmask(signal.SIG_SETMASK,mask)
                while True:
                    check();a.need(clock()-case_start<limit,'case timeout')
                    if qualification:
                        a.need(tree_bytes(output)<=release['limits']['gate_log_bytes'],'gate log cap')
                    code=child.poll()
                    if code is not None:break
                    if poll_interval:time.sleep(poll_interval)
                _cleanup(child);child=None
                for stream in (stdout,stderr):stream.flush();os.fsync(stream.fileno())
            check();a.need(type(code) is int and code==0,'child failure: no retry or next child')
            verify_gpu_record(output/'gpu-runtime.json',allocation['identity'])
            signal.setitimer(signal.ITIMER_REAL,max(.001,wall-release['limits']['cleanup_seconds']-(clock()-start)))
            from .artifacts import file_ref,seal_cell
            if qualification:
                compiler.verify_receipt(release,cid,output,private)
                body=(output/'stdout.log').read_text()+(output/'stderr.log').read_text()
                a.need(all(m in body for m in case['pass_markers']),'gate PASS markers missing')
                result=dict(name=cid,exit_code=code,declared_contexts=case['declared_contexts'],stdout=file_ref(output/'stdout.log'),stderr=file_ref(output/'stderr.log'),compiler=file_ref(output/'compiler-options.json'))
            else:
                result=(seal or seal_cell)(release,case['index'])
                receipt=a.read_json(output/'train-complete.json')
                a.need(receipt.get('status')=='COMPLETE' and receipt.get('index')==case['index'] and receipt.get('artifacts')==result and receipt.get('manifest_sha256')==a.digest(release),'child/parent seal mismatch')
                from .artifacts import compare_initial
                reference=a.reference_index(case)
                if reference!=case['index']:
                    control=(seal or seal_cell)(release,reference)
                    if case['family']=='split_credit':
                        from .artifacts import validate_split_reference
                        validate_split_reference(case,control)
                    compare_initial(result,control,full=case['family']=='split_credit')
            completed.append(result)
            with (work/'progress.jsonl').open('ab') as stream:
                stream.write(a.canonical(dict(case=cid,status='COMPLETE'))+b'\n');stream.flush();os.fsync(stream.fileno())
        if not qualification:
            from .artifacts import seal_slot
            artifacts=seal_slot(release,slot)
        status='PASS' if qualification else 'COMPLETE'
    except BaseException as exc:error=type(exc).__name__+': '+str(exc)
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        if child is not None:
            try:_cleanup(child)
            except BaseException as exc:error=(error or '')+'; cleanup '+repr(exc);status='FAILED_NO_RETRY'
        for sig,old in signals.items():signal.signal(sig,old)
        if not claimed:status='ADMISSION_REFUSED_NO_CLAIM'
        final=dict(schema='z1_thirty_qualification020' if qualification else 'z1_thirty_slot020',status=status,error=error,
                   manifest_sha256=a.digest(release),job_id=allocation['identity']['slurm_job_id'],private_peak_samples=private_peaks)
        if qualification:final.update(recipe_sha256=release['qualification_recipe_ref']['sha256'],gates=completed)
        else:final.update(slot=slot,completed=[r['index'] for r in completed],artifacts=artifacts)
        if claimed and work.is_dir():a.claim_once(work/'final.json',final)
        else:print(a.canonical(final).decode(),file=sys.stderr,flush=True)
    return final

def supervise(release,approval,*,slot,**kwargs):
    a.slot_cells(release,slot)
    return _supervise(release,approval,slot=slot,**kwargs)
def qualify(release,approval,**kwargs):return _supervise(release,approval,slot=None,**kwargs)

def verify_child_binding(intent,*,actual_parent,actual_parent_command,actual_argv,identity):
    a.need(set(intent)=={'schema','release','approval','slot','case','output','private','parent','parent_command','allocation'}
           and intent['schema']=='z1_thirty_intent020','intent fields differ')
    release=intent['release'];case=intent['case'];qualification=intent['slot'] is None
    if qualification:
        a.need(case in read_recipe(release)['gates'],'gate outside recipe');cid=case['name']
        output=Path(release['root'])/'qualification'/cid;private=Path(release['root'])/'qualification'/(cid+'-private')
    else:
        a.need(case in a.slot_cells(release,intent['slot']),'cell outside slot');cid=f"cell-{case['index']:02d}"
        output,private=Path(case['output']),Path(case['private'])
    a.need(intent['output']==str(output) and intent['private']==str(private),'intent output/private differs')
    pin=a.digest(intent);expected=case_command(release,Path(release['root'])/'intents'/(cid+'.json'),pin)
    claim=a.read_json(Path(release['root'])/'claims'/(cid+'.json'))
    a.need(claim==dict(intent_sha256=pin,command=expected,parent=intent['parent']),'claim binding differs')
    a.need(actual_argv==expected[4:],'child exact argv differs')
    a.need(intent['parent']==actual_parent and intent['parent_command']==actual_parent_command
           and actual_parent_command[:4]==[a.PYTHON,'-B','-I','-S'],'live parent identity/argv differs')
    a.need(identity==intent['allocation'],'child allocation/job/GPU differs')
    return cid

def run_qualification_gate(release,gate,*,loader=None,origin_verifier=None,compiler_private=None):
    """Import the frozen gate without calling main until origins are verified."""
    import runpy
    script=Path(release['source_root'])/gate['script']
    prior=sys.argv;sys.argv=[str(script),*gate['argv']]
    try:
        namespace=(loader or runpy.run_path)(str(script),run_name='_z1_qualification_gate020')
        if origin_verifier is None:
            from scripts.z1_credit_critic_campaign import RUNTIME_MODULES,verify_import_origins
            # Bind every reviewed runtime role before environment construction.
            for name in RUNTIME_MODULES.values():importlib.import_module(name)
            origin_verifier=verify_import_origins
        origin_verifier(release,Path(release['source_root']))
        if compiler_private is not None:compiler.verify_configured(release,compiler_private)
        main=namespace.get('main');a.need(callable(main),'qualification main missing')
        try:code=main()
        except SystemExit as exc:code=exc.code
        a.need(code is None or type(code) is int and code==0,'qualification script failed')
    finally:sys.argv=prior


def child_main(intent,*,allocation):
    release=intent['release'];a.need(a.validate_release(release,time.time(),intent['approval']).authorized,'root approval required')
    a.validate_allocation(**allocation['facts']);a.verify_inventory(a.inventory_for(release));a.verify_source_closure(release)
    parent=os.getppid();command=[x.decode() for x in Path(f'/proc/{parent}/cmdline').read_bytes().split(b'\0')[:-1]]
    cid=verify_child_binding(intent,actual_parent=process_identity(parent),actual_parent_command=command,actual_argv=sys.argv,identity=allocation['identity'])
    import ctypes
    a.need(ctypes.CDLL(None).prctl(1,signal.SIGTERM)==0 and os.getppid()==parent,'parent death binding failed')
    verify_private(intent['private'],os.environ)
    a.validate_release(release,time.time(),intent['approval'])
    a.claim_once(Path(release['root'])/'claims'/(cid+'.child.json'),dict(pid=os.getpid(),parent=intent['parent'],manifest_sha256=a.digest(release)))
    sys.pycache_prefix=str(Path(intent['private'])/'pycache');os.chdir(intent['private'])
    configure_sys_path(release)
    compiler.configure(release,Path(intent['private']),Path(intent['output']),cid)
    if intent['slot'] is None:
        # Warp's explicit setting must precede scene construction even in gates.
        import torch
        from scripts.z1_credit_critic_campaign import verify_cuda_device
        a.claim_once(Path(intent['output'])/'gpu-runtime.json',verify_cuda_device(torch,intent['allocation']))
        run_qualification_gate(release,intent['case'],compiler_private=Path(intent['private']))
        return dict(status='GATE_EXIT_ZERO')
    output=Path(intent['output']);cell=intent['case'];local=cell['training_index']
    try:
        from scripts.z1_credit_critic_campaign import verify_cuda_device,verify_import_origins
        import torch
        a.claim_once(output/'gpu-runtime.json',verify_cuda_device(torch,intent['allocation']))
        torch.set_num_threads(4);torch.set_num_interop_threads(4)
        import src.tasks  # frozen task registration, only after complete admission
        from scripts.train import run_train
        adapter=adapter_module(cell['family'])
        a.need(adapter.cell_for_index(local)==cell['training_cell'],'scientific adapter cell differs')
        for name in ('scripts.train',a.FAMILIES[cell['family']]):
            a.need(Path(sys.modules[name].__file__).resolve()==Path(release['source_root'])/Path(*name.split('.')).with_suffix('.py'),'adapter origin escaped frozen source')
        verify_import_origins(release,Path(release['source_root']))
        compiler.verify_configured(release,Path(intent['private']))
        task,cfg=adapter.build_train_config(local)
        reference_index=a.reference_index(cell)
        reference=None if reference_index==cell['index'] else a.read_json(Path(release['cells'][reference_index]['output'])/'initial-state.json')
        with adapter.selected_checkpoint_saves(local,output),adapter.matched_initial_state_gate(local,output,enable_trace=True,reference_initial_state=reference):
            compiler.verify_configured(release,Path(intent['private']))
            run_train(task,cfg,output/'train')
        from .artifacts import seal_cell
        result=dict(status='COMPLETE',index=cell['index'],manifest_sha256=a.digest(release),artifacts=seal_cell(release,cell['index']))
        a.claim_once(output/'train-complete.json',result);return result
    except BaseException as exc:
        a.claim_once(output/'failure.json',dict(status='FAILED_NO_RETRY',error=repr(exc)[:4096],manifest_sha256=a.digest(release)))
        raise
