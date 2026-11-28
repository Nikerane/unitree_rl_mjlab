"""Finite CPU binder/supervisor. Standard library until a claimed isolated child.

No job submission, retry, checkpoint loading or physical operation lives here.
Root supplies the separate frozen release and grant before queuing the finite DAG.
"""
import importlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import socket
import sys
import threading
import time
import uuid
from . import release as a, producer
from .capacity import admit_whole_scope
from .files import canonical, digest, need, read_json, reference, regular_path, sha_file, verify_ref, write_once

PYTHON = '/cephhome/eunikhilr/repos/unitree_rl_mjlab/.venv/bin/python'
SITE = '/cephhome/eunikhilr/repos/unitree_rl_mjlab/.venv/lib/python3.12/site-packages'
CACHE_KEYS = ('XDG_CACHE_HOME','TORCH_HOME','TRITON_CACHE_DIR','NUMBA_CACHE_DIR','MPLCONFIGDIR',
              'PYTHONPYCACHEPREFIX','TMPDIR','TMP','TEMP','WARP_CACHE_PATH','CUDA_CACHE_PATH',
              'TORCHINDUCTOR_CACHE_DIR','TORCH_EXTENSIONS_DIR')


def binding_paths(release,index):
    need(type(index)is int and 0<=index<60,'case index differs')
    root=Path(release['root'])/'bindings'/f'cell-{index//2:02d}'
    return root/'resolved.json',root/'bind-complete.json'


def validate_resolved(release,grant,resolved,index=None):
    if index is None:index=2*resolved['cell_index']
    return producer.validate_resolved_cell(release,grant,resolved,index)


def bind_completed(release, grant, *, phase, now, quota_free, other_reserve=0,
                   collect=None, scan=None, writer=None, external_usage=None):
    """Publish immutable per-cell certificates; early data never claims whole-slot success."""
    a.validate_grant(release,grant,now=now)
    collect=producer.collect_completed_cells if collect is None else collect
    batch=collect(release,grant,phase=phase,now=now)
    cells=batch['cells'];expected={str(i//2)for i in a.indices_for_phase(phase)}
    need(set(cells)==expected,'closed phase cell bindings required')
    processes=importlib.import_module('scripts.z1_timing_noise020.processes')
    scan=processes.tree_bytes if scan is None else scan
    if writer is None:
        writer=dict(process_identity(os.getpid()),argv=process_argv(os.getpid()),
                    slurm_job_id=os.environ.get('SLURM_JOB_ID'),hostname=socket.gethostname())
    pending=[]
    for key,resolved in sorted(cells.items(),key=lambda x:int(x[0])):
        index=2*int(key);validate_resolved(release,grant,resolved,index)
        path,receipt_path=binding_paths(release,index)
        need(not os.path.lexists(path)and not os.path.lexists(receipt_path),'cell binding already consumed')
        used=check_budget(release,quota_free=quota_free,scan=scan,other_reserve=other_reserve,external_usage=external_usage)
        training=scan(a.RECOVERY_ROOT);external=external_bytes()if external_usage is None else external_usage()
        free=quota_free();required=admit_whole_scope(actual_free=free,evaluation_used=used,
            training_used=training,external_used=external,training_terminal=False,outstanding_other_reserve=other_reserve)
        issued=time.time();a.validate_grant(release,grant,now=issued)
        receipt=dict(schema='z1_streaming_cell_binding026',status='BOUND_QUOTA_ADMITTED',cell_index=int(key),phase=phase,
            release_sha256=digest(release),grant_sha256=digest(grant),resolved_sha256=digest(resolved),
            issued_epoch=issued,started_epoch=now,producer_terminal=False,training_terminal=False,
            actual_free=free,evaluation_used=used,training_used=training,external_used=external,
            outstanding_other_reserve=other_reserve,required_free=required,writer=writer,writer_nonce=uuid.uuid4().hex)
        pending.append((path,resolved,receipt_path,receipt))
    proof=batch['full30_proof']
    need((phase=='late')==(proof is not None),'late phase requires full30 proof')
    if proof is not None:producer.verify_full30_proof(release,grant,proof)
    total=sum(len(canonical(v))+1+len(canonical(r))+1 for _,v,_,r in pending)
    if proof is not None:total+=len(canonical(proof))+1
    _check_control_reservation(release,scan,total)
    # Reserve exactly the prospective payload, while holding BOTH remaining T and E.
    used=check_budget(release,quota_free=quota_free,scan=scan,other_reserve=other_reserve,external_usage=external_usage)
    admit_whole_scope(actual_free=quota_free()-total,evaluation_used=used+total,
        training_used=scan(a.RECOVERY_ROOT),external_used=external_bytes()if external_usage is None else external_usage(),
        training_terminal=False,outstanding_other_reserve=other_reserve)
    a.validate_grant(release,grant,now=time.time())
    for path,resolved,receipt_path,receipt in pending:
        path.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        write_once(path,resolved);write_once(receipt_path,receipt)
    if proof is not None:write_once(Path(release['root'])/'bindings'/'full30-proof.json',proof)
    return dict(schema='z1_streaming_phase_binding026',status='BOUND_PHASE',phase=phase,
                cells=sorted(map(int,cells)),full30_proof_published=proof is not None)


def reservation_categories(release,scan):
    """Classify legacy024, retained025 and fresh026 once inside one E envelope."""
    root=Path(release['root']);parent=Path(a.PARENT_ROOT);retained=parent/'stream025'
    need(root.parent==parent and root.name=='stream026','fresh reserved root differs')
    controls=packages=archives=0
    for base in (parent,retained,root):
        if not os.path.lexists(base):continue
        need(base.is_dir()and not base.is_symlink(),'regular reservation namespace required')
        packages+=scan(base/'package');archives+=scan(base/'archives')
        for path in base.iterdir():
            if path.name in ('outputs','private','package','archives'):continue
            if base==parent and path.name in ('stream025','stream026'):continue
            need(not path.is_symlink(),'reservation control symlink forbidden')
            controls+=scan(path)if path.is_dir()else regular_path(path).stat().st_size
    return dict(controls=controls,packages=packages,archives=archives)


def _check_control_reservation(release,scan,pending):
    categories=reservation_categories(release,scan)
    need(categories['controls']+pending<=release['limits']['control_bytes'],'prospective combined control cap exceeded')
    need(scan(Path(a.PARENT_ROOT))+pending<=release['limits']['total_bytes'],'prospective combined E cap exceeded')


def consume_claim(path, claim):
    """The one O_EXCL consumption point. An fsync failure stays consumed."""
    body = canonical(claim)+b'\n'
    need(len(body) <= 65536, 'claim byte cap exceeded')
    path = Path(path)
    need(path.is_absolute() and not any(p.is_symlink() for p in (path,*path.parents)), 'claim path differs')
    fd = os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    try:
        with os.fdopen(fd,'wb') as stream:
            stream.write(body);stream.flush();os.fsync(stream.fileno())
        directory = os.open(path.parent,os.O_RDONLY)
        try:os.fsync(directory)
        finally:os.close(directory)
    except BaseException as exc:
        exc.claim_consumed = True
        raise


def check_budget(release, *, quota_free, scan, other_reserve=0, active_index=None, external_usage=None, training_terminal=False):
    """Charge all actual bytes; each supervisor enforces its own local caps.

    Retained peer overshoot consumes the existing shared contingency. It never
    disappears from used/remaining quota or becomes a peer's local cap failure.
    Binder/default checks all local caps before any case has begun.
    """
    root = Path(release['root']); limits = release['limits']
    need(active_index is None or type(active_index) is int and 0 <= active_index < 60, 'active case index differs')
    classified = 0; overshoot = 0
    expected_names = {f'eval-{index:03d}' for index in range(60)}
    for category in ('outputs','private'):
        container = root/category
        if os.path.lexists(container):
            need(container.is_dir() and not container.is_symlink(), 'regular case container required')
            for path in container.iterdir():
                need(path.name in expected_names and path.is_dir() and not path.is_symlink(),
                     'unknown case container entry: '+str(path))
    for index in range(60):
        for category,cap in (('outputs',limits['raw_bytes']),('private',limits['private_bytes'])):
            path = root/category/f'eval-{index:03d}'
            size = scan(path)
            if active_index is None or index == active_index:
                need(size <= cap, f'{category} cap exceeded: {path} {size}/{cap}')
            overshoot += max(0,size-cap)
            classified += size
        for name in ('stdout.log','stderr.log'):
            log = root/'outputs'/f'eval-{index:03d}'/name
            if os.path.lexists(log) and (active_index is None or index == active_index):
                need(log.is_file() and not log.is_symlink() and log.stat().st_size <= limits[name.split('.')[0]+'_bytes'],
                     'case log cap exceeded: '+str(log))
    need(overshoot <= limits['reserve_bytes'], 'retained case overshoot exceeds shared contingency')
    package = scan(root/'package'); archives = scan(root/'archives')
    need(package <= limits['package_bytes'] and archives <= limits['archive_bytes'], 'package/archive byte cap exceeded')
    # Do not subtract independently timed scans from an older whole-root scan:
    # a peer's finalization burst can otherwise create fictional negative controls.
    controls = 0
    for path in root.iterdir():
        if path.name in ('outputs','private','package','archives'):continue
        need(not path.is_symlink(), 'control symlink forbidden')
        controls += scan(path) if path.is_dir() else regular_path(path).stat().st_size
    need(controls <= limits['control_bytes'], 'control byte cap exceeded')
    parent=Path(a.PARENT_ROOT)
    need(parent==root.parent,'reserved evaluation parent differs')
    for previous in (parent,parent/'stream025'):
        need(not previous.is_symlink(),'retained namespace symlink forbidden')
        for name in ('outputs','private','claims'):
            need(scan(previous/name)==0,'superseded evaluation has consumed evidence')
    categories=reservation_categories(release,scan)
    need(categories['packages']<=limits['package_bytes'],'combined package cap exceeded')
    need(categories['archives']<=limits['archive_bytes'],'combined archive cap exceeded')
    need(categories['controls']<=limits['control_bytes'],'combined control cap exceeded')
    used=scan(parent)
    need(used<=limits['total_bytes'],'combined evaluation envelope exceeded')
    external=external_bytes() if external_usage is None else external_usage()
    admit_whole_scope(actual_free=quota_free(), evaluation_used=used,
                      outstanding_other_reserve=other_reserve,training_terminal=training_terminal,external_used=external,
                      training_used=scan(a.RECOVERY_ROOT))
    return used


def actual_quota_free(root='/cephhome/eunikhilr'):
    """Ceph quota xattrs, never filesystem df or historical free-space records."""
    need(str(root) == '/cephhome/eunikhilr', 'exact user quota root required')
    maximum = os.getxattr(root, 'ceph.quota.max_bytes').decode('ascii')
    current = os.getxattr(root, 'ceph.dir.rbytes').decode('ascii')
    need(maximum.isdigit() and current.isdigit() and int(maximum) == 100*1024**3, 'Ceph quota xattrs required')
    need(int(current) <= int(maximum), 'Ceph quota already exceeded')
    return int(maximum)-int(current)


def verify_inputs(release, grant, *, now, initialize=False):
    """Complete immutable input inventory before any scientific import/write."""
    a.validate_grant(release, grant, now=now)
    producer.verify_package(release)
    path = Path(release['producer_manifest']['path'])
    need(sha_file(path) == a.PRODUCER_SHA, 'producer manifest SHA differs')
    frozen = producer.validate_producer(read_json(path))
    python = frozen['python']
    need(python['path'] == PYTHON and str(Path(PYTHON).resolve()) == python['resolved']
         and sha_file(python['resolved']) == python['sha256'], 'qualified Python identity differs')
    # One lifecycle owner authenticates first import and every cached reuse.
    producer.ensure_frozen_producer_modules(frozen)
    recovery=producer.verified_recovery(release)
    producer.verified_recovery_grant(release,recovery)
    return frozen


def process_identity(pid):
    need(type(pid) is int and pid > 0, 'PID required')
    fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
    need(len(fields) >= 20 and fields[19].isdigit(), 'process startticks missing')
    return dict(pid=pid,startticks=fields[19])


def process_argv(pid):
    return [part.decode() for part in Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')[:-1]]


def parent_command(release, index):
    return [PYTHON,'-B','-I','-S',release['package_root']+'/bootstrap.py',
            'case','--index',str(index)]


def child_command(release, intent_path, intent_sha):
    return [PYTHON,'-B','-I','-S',release['package_root']+'/bootstrap.py',
            'child','--intent',str(intent_path),'--intent-sha',intent_sha]


def validate_parent_invocation(release, index, *, argv, environment, hostname, affinity):
    a.case_for_index(index)
    a.validate_cpu_allocation(environment, hostname, affinity)
    need(argv == parent_command(release,index), 'parent exact argv differs')
    if index:
        need(environment.get('SLURM_ARRAY_TASK_ID') == str(index)
             and environment.get('SLURM_ARRAY_JOB_ID','').isdigit(), 'array index/job differs')
    else:
        need(environment.get('SLURM_ARRAY_TASK_ID') in (None,''), 'canary is not an array member')


def case_paths(release,index):
    a.case_for_index(index)
    root = Path(release['root']); name = f'eval-{index:03d}'
    return dict(output=root/'outputs'/name, private=root/'private'/name,
                claim=root/'claims'/(name+'.json'), intent=root/'intents'/(name+'.json'),
                child_claim=root/'claims'/(name+'.child.json'))


def private_environment(private, environ):
    private = Path(private)
    need(not os.path.lexists(private), 'private path already consumed')
    private.mkdir(mode=0o700)
    for name in ('cache','tmp','mpl','pycache'):(private/name).mkdir(mode=0o700)
    env = {k:v for k,v in environ.items() if k not in ('PYTHONPATH','PYTHONHOME','LD_PRELOAD','LD_LIBRARY_PATH')}
    for key in CACHE_KEYS:
        group = 'tmp' if key in ('TMPDIR','TMP','TEMP') else 'mpl' if key == 'MPLCONFIGDIR' else 'pycache' if key == 'PYTHONPYCACHEPREFIX' else 'cache'
        env[key] = str(private/group)
    env.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
    return env


def verify_private(private, environment):
    for key in CACHE_KEYS:
        group = 'tmp' if key in ('TMPDIR','TMP','TEMP') else 'mpl' if key == 'MPLCONFIGDIR' else 'pycache' if key == 'PYTHONPYCACHEPREFIX' else 'cache'
        p = Path(private)/group
        need(p.is_dir() and not p.is_symlink() and environment.get(key) == str(p), 'private cache routing differs: '+key)


def read_binding(release, grant, index):
    """Authenticate exactly this cell's immutable certificate; never update earlier bindings."""
    a.validate_grant(release,grant,now=grant['issued_epoch'])
    path,receipt_path=binding_paths(release,index)
    resolved_ref=reference(path);resolved=read_json(path)
    validate_resolved(release,grant,resolved,index)
    receipt=read_json(receipt_path)
    need(receipt.get('schema')=='z1_streaming_cell_binding026'and receipt.get('status')=='BOUND_QUOTA_ADMITTED'
         and receipt.get('cell_index')==index//2 and receipt.get('phase')==a.phase_for_index(index)
         and receipt.get('release_sha256')==digest(release)and receipt.get('grant_sha256')==digest(grant)
         and receipt.get('resolved_sha256')==digest(resolved)and receipt.get('producer_terminal')is False
         and receipt.get('training_terminal')is False,'cell binding receipt differs')
    started,stamp=receipt.get('started_epoch'),receipt.get('issued_epoch')
    need(type(started)in(int,float)and type(stamp)in(int,float)
         and grant['issued_epoch']<=started<=stamp<grant['expires_epoch'],'cell binding clock differs')
    writer=receipt.get('writer',{})
    expected=[PYTHON,'-B','-I','-S',release['package_root']+'/bootstrap.py','binder','--phase',receipt['phase']]
    need(type(writer.get('pid'))is int and writer['pid']>1 and type(writer.get('startticks'))is str
         and writer['startticks'].isdigit()and type(writer.get('slurm_job_id'))is str
         and writer['slurm_job_id'].isdigit()and writer.get('argv')==expected and type(writer.get('hostname'))is str,
         'cell binding writer differs')
    need(uuid.UUID(hex=receipt.get('writer_nonce','')).hex==receipt['writer_nonce'],'cell binding nonce differs')
    required=admit_whole_scope(actual_free=receipt['actual_free'],evaluation_used=receipt['evaluation_used'],
        training_used=receipt['training_used'],external_used=receipt['external_used'],training_terminal=False,
        outstanding_other_reserve=receipt['outstanding_other_reserve'])
    need(receipt.get('required_free')==required,'cell binding quota arithmetic differs')
    return resolved,resolved_ref


def verify_canary(release, grant, resolved):
    """A status string is insufficient: rerun the genuine complete file audit."""
    resolved,_=read_binding(release,grant,0)
    root = Path(release['root']); output = root/'outputs'/'eval-000'
    need(not os.path.lexists(root/'claims'/'eval-000.terminal-rejected.json'), 'canary terminal guard rejected')
    need((output/'terminal-guard.json').is_file(), 'canary postwrite guard missing')
    guard = read_json(output/'terminal-guard.json')
    need(guard.get('status') == 'PASS_POSTWRITE_GUARD' and guard.get('index') == 0, 'canary postwrite guard missing')
    verify_ref(guard['final'],expected_path=output/'final.json')
    final = read_json(output/'final.json')
    need(final.get('status') == 'PASS' and final.get('index') == 0
         and final.get('release_sha256') == digest(release)
         and final.get('grant_sha256') == digest(grant)
         and final.get('resolved_sha256') == sha_file(binding_paths(release,0)[0]), 'genuine bound canary PASS required')
    intent_ref = final['intent']; verify_ref(intent_ref,expected_path=root/'intents'/'eval-000.json')
    intent = read_json(intent_ref['path'])
    need(intent['index'] == 0 and canonical(intent['binding']) == canonical(resolved['cases'][0]), 'canary intent differs')
    verify_ref(final['audit'],expected_path=output/'file-audit.json')
    saved = read_json(final['audit']['path'])
    from .measurement import audit_case
    audit = audit_case(intent,output)
    need(audit.get('status') == 'PASS_FILE_AUDIT_ONLY' and audit.get('attempts') == 32, 'canary genuine file audit differs')
    verify_output_guard(release,0)
    compare_audit_replay(saved,audit)
    return final


def build_intent(release, grant, resolved, resolved_ref, *, index, parent, slurm, now, nonce):
    require_case_window(grant,now=now)
    from .records import record_for_binding
    paths = case_paths(release,index); binding = resolved['cases'][index]
    claim = dict(schema='z1_thirty_evaluation_claim023',status='CLAIMED_ONCE',release_sha256=digest(release),
        grant_sha256=digest(grant),resolved_sha256=resolved_ref['sha256'],index=index,nonce=nonce,parent=parent,
        slurm=slurm,issued_epoch=now)
    intent = dict(schema='z1_thirty_evaluation_intent023',release=release,grant=grant,resolved_ref=resolved_ref,
        binding=binding,record=record_for_binding(binding,resolved['source_manifest_sha256']),index=index,
        output=str(paths['output']),private=str(paths['private']),claim_ref=None,parent=parent,child_argv=None,
        slurm=slurm,nonce=nonce,issued_epoch=now,deadline_epoch=now+a.LIMITS['case_seconds'],
        elapsed_limit_seconds=a.LIMITS['case_seconds'])
    return intent, claim


def _claim_intent(paths, intent, claim):
    # Consumption precedes every output, private directory and intent write.
    consume_claim(paths['claim'],claim)
    try:
        return _write_intent(paths,intent)
    except BaseException as exc:
        exc.claim_consumed = True
        raise


def _write_intent(paths,intent):
    intent['claim_ref'] = reference(paths['claim'])
    # argv includes the SHA of the final intent; avoid impossible self-reference:
    # child_argv is a template whose final digest is fixed by the parent launcher.
    intent['child_argv'] = child_command(intent['release'],paths['intent'],'INTENT_SHA256')
    write_once(paths['intent'],intent)
    return child_command(intent['release'],paths['intent'],sha_file(paths['intent']))


def supervise_case(release, grant, index, *, quota_free, other_reserve=0, runner=None,
                   clock=time.monotonic, wall_clock=time.time, poll_interval=.25):
    """One attempt, one claim, no retry. Pure callers may inject owned runners."""
    import selectors
    import subprocess
    start = clock(); epoch = wall_clock(); child = None; claimed = False
    paths = case_paths(release,index); old_signals = {}; selector = selectors.DefaultSelector()
    logs = {}; totals = {'stdout':0,'stderr':0}; saved_error = None; audit = None; intent = None; child_result = None
    processes = None; exit_code = None; admission_status = 'ADMISSION_REFUSED'
    original_timer = signal.getitimer(signal.ITIMER_REAL)
    cleanup_state = {'deadline':None,'expired':False,'interrupted':None}
    def cleanup_stop(signum, frame):
        cleanup_state['expired'] = True
        raise CleanupDeadlineExpired('cleanup deadline expired; consumed outcome UNKNOWN')
    def cleanup_live():
        deadline = cleanup_state['deadline']
        if cleanup_state['expired'] or deadline is not None and time.monotonic() >= deadline:
            cleanup_state['expired'] = True
            raise CleanupDeadlineExpired('cleanup deadline expired; consumed outcome UNKNOWN')
    def begin_cleanup():
        if cleanup_state['deadline'] is None:
            cleanup_state['deadline'] = time.monotonic()+a.LIMITS['cleanup_seconds']
            for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,signal.SIG_IGN)
            signal.signal(signal.SIGALRM,cleanup_stop)
            signal.setitimer(signal.ITIMER_REAL,a.LIMITS['cleanup_seconds'])
    def running():
        cleanup_live()
        if cleanup_state['interrupted'] is not None:
            raise SupervisorInterrupted('received allocation signal '+str(cleanup_state['interrupted']))
    try:
        try:
            need(threading.current_thread() is threading.main_thread(), 'supervisor main thread required')
            need(original_timer == (0.,0.), 'existing timer conflicts')
            def stop(signum, frame):
                cleanup_state['interrupted']=signum
                begin_cleanup()
                raise SupervisorInterrupted('allocation signal '+str(signum))
            old_signals.update({sig:signal.getsignal(sig) for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGALRM)})
            for sig in old_signals:signal.signal(sig,stop)
            signal.setitimer(signal.ITIMER_REAL,a.LIMITS['case_seconds'])
            a.validate_grant(release,grant,now=epoch)
            validate_parent_invocation(release,index,argv=process_argv(os.getpid()),environment=os.environ,
                                       hostname=socket.gethostname().split('.')[0],affinity=os.sched_getaffinity(0))
            frozen = verify_inputs(release,grant,now=wall_clock(),initialize=True)
            processes = importlib.import_module('scripts.z1_timing_noise020.processes')
            need(Path(processes.__file__) == Path(frozen['source_root'])/'scripts/z1_timing_noise020/processes.py',
                 'process backend escaped frozen source')
            resolved, resolved_ref = read_binding(release,grant,index)
            other_reserve = max(other_reserve,read_json(binding_paths(release,index)[1])['outstanding_other_reserve'])
            if index:verify_canary(release,grant,resolved)
            for parent_dir in ('claims','intents','outputs','private'):
                p = Path(release['root'])/parent_dir
                need(p.is_dir() and not any(q.is_symlink() for q in (p,*p.parents)), 'precreated execution directory required')
            need(not any(os.path.lexists(p) for p in paths.values()), 'case path already consumed')
            def check():
                running()
                now = max(wall_clock(),epoch+clock()-start)
                a.validate_grant(release,grant,now=now)
                need(clock()-start < a.LIMITS['case_seconds'], 'case elapsed deadline exceeded')
                check_budget(release,quota_free=quota_free,scan=processes.tree_bytes,other_reserve=other_reserve,active_index=index)
            check()
            # Prove Linux subreaper/pidfd/ECHILD before the consumption point.
            runner = processes._Runner() if runner is None else runner
            parent = process_identity(os.getpid()); parent['argv'] = process_argv(os.getpid())
            slurm = {key:os.environ.get(env) for key,env in (('job_id','SLURM_JOB_ID'),
                ('array_job_id','SLURM_ARRAY_JOB_ID'),('array_task_id','SLURM_ARRAY_TASK_ID'))}
            intent, claim = build_intent(release,grant,resolved,resolved_ref,index=index,parent=parent,
                                       slurm=slurm,now=wall_clock(),nonce=uuid.uuid4().hex)
            check()
            mask = signal.pthread_sigmask(signal.SIG_BLOCK,set(old_signals))
            try:
                # Mark consumption even if fsync fails after O_EXCL created this file.
                try:
                    issued = max(wall_clock(),epoch+clock()-start)
                    require_case_window(grant,now=issued)
                    intent['issued_epoch'] = claim['issued_epoch'] = issued
                    intent['deadline_epoch'] = issued+a.LIMITS['case_seconds']
                    command = _claim_intent(paths,intent,claim)
                    claimed = True
                except BaseException as exc:
                    claimed = getattr(exc,'claim_consumed',False)
                    raise
                paths['output'].mkdir(mode=0o700)
                env = private_environment(paths['private'],os.environ)
                for name in ('stdout','stderr'):
                    logs[name] = open(paths['output']/(name+'.log'),'xb',buffering=0)
                child = runner.start(command,env,subprocess.PIPE,subprocess.PIPE)
                for name,stream in (('stdout',child.p.stdout),('stderr',child.p.stderr)):
                    os.set_blocking(stream.fileno(),False)
                    selector.register(stream,selectors.EVENT_READ,name)
            finally:signal.pthread_sigmask(signal.SIG_SETMASK,mask)
            while True:
                drain_logs(selector,logs,totals,poll_interval); check()
                exit_code = child.poll()
                if exit_code is not None:break
            processes._cleanup(child)
            child = None
            while selector.get_map():drain_logs(selector,logs,totals,0)
            need(exit_code == 0, 'child nonzero exit '+str(exit_code))
            check()
            verify_inputs(release,grant,now=wall_clock())
            validate_resolved(release,grant,resolved)
            verify_ref(resolved_ref,expected_path=binding_paths(release,index)[0])
            compiler = importlib.import_module('scripts.z1_timing_noise020.compiler')
            compiler.verify_receipt(frozen,f'eval-{index:03d}',paths['output'],paths['private'])
            child_result = read_json(paths['output']/'child-result.json')
            need(child_result.get('status') == 'RAW_REVIEW_REQUIRED' and child_result.get('attempts') == 32,
                 'child raw result incomplete')
            write_once(paths['output']/'worker-result.json',child_result)
            from .measurement import audit_case
            audit = audit_case(intent,paths['output'])
            need(audit.get('status') == 'PASS_FILE_AUDIT_ONLY' and audit.get('attempts') == 32
                 and audit.get('index') == index, 'genuine complete file audit required')
            write_once(paths['output']/'file-audit.json',audit)
            check()
        except BaseException as exc:
            saved_error = type(exc).__name__+': '+str(exc)
            if isinstance(exc,InsufficientCaseWindow):admission_status = 'HOLD_UNCLAIMED'
            if old_signals:begin_cleanup()
            if child is not None:
                try:processes._cleanup(child)
                except BaseException as cleanup:saved_error += '; '+type(cleanup).__name__+': '+str(cleanup)
                child = None
            # Once the owned tree is stopped, preserve all bytes already in pipes.
            try:
                drain_deadline = time.monotonic()+1
                while selector.get_map():
                    need(time.monotonic() < drain_deadline, 'stopped log pipes did not close')
                    cleanup_live()
                    drain_logs(selector,logs,totals,.01,enforce=False)
            except BaseException as exc:saved_error += '; log drain: '+str(exc)
        finally:
            for stream in logs.values():
                try:
                    cleanup_live();stream.flush()
                    cleanup_live();os.fsync(stream.fileno())
                except BaseException as exc:saved_error = saved_error or ('log durability: '+str(exc))
                finally:stream.close()
            selector.close()
        try:
            if not claimed:
                return dict(status=admission_status,index=index,error=saved_error,claim_consumed=False)
            cleanup_live()
            if saved_error is None and cleanup_state['interrupted'] is not None:
                saved_error='SupervisorInterrupted: received allocation signal '+str(cleanup_state['interrupted'])
            final = dict(schema='z1_thirty_evaluation_final023',status='PASS' if saved_error is None else 'FAILED_NO_RETRY',
                index=index,error=saved_error,release_sha256=digest(release),grant_sha256=digest(grant),
                resolved_sha256=resolved_ref['sha256'],attempts=32 if saved_error is None else None,
                claim_consumed=True,retry=False,exit_code=exit_code,elapsed_seconds=clock()-start,
                intent=reference(paths['intent']) if paths['intent'].is_file() else None,
                audit=reference(paths['output']/'file-audit.json') if saved_error is None else None)
            # A post-claim crash is never an invitation to retry. If output creation itself
            # failed, preserve the terminal in controls without overwriting any artifact.
            terminal = paths['output']/'final.json' if paths['output'].is_dir() else Path(release['root'])/'claims'/f'eval-{index:03d}.failed.json'
            if saved_error is None:
                # Reserve the terminal plus the bounded postwrite witness within raw16.
                pending = len(canonical(final))+1+65536
                if processes.tree_bytes(paths['output'])+pending > a.LIMITS['raw_bytes']:
                    saved_error = 'terminal raw reservation exceeded'
                    final.update(status='FAILED_NO_RETRY',error=saved_error,audit=None,attempts=None)
            cleanup_live()
            write_once(terminal,final,cap=65536)
            if saved_error is None:
                try:
                    running()
                    check_budget(release,quota_free=quota_free,scan=processes.tree_bytes,other_reserve=other_reserve,active_index=index)
                    from .measurement import raw_inventory
                    inventory,total = raw_inventory(paths['output'])
                    guard = dict(schema='z1_thirty_evaluation_terminal_guard023',status='PASS_POSTWRITE_GUARD',
                                 index=index,final=reference(terminal),release_sha256=digest(release),
                                 raw_files=inventory,raw_bytes_before_guard=total)
                    running()
                    write_once(paths['output']/'terminal-guard.json',guard,cap=65536)
                    check_budget(release,quota_free=quota_free,scan=processes.tree_bytes,other_reserve=other_reserve,active_index=index)
                    running()
                except BaseException as exc:
                    final = dict(final,status='FAILED_NO_RETRY',error='post-terminal guard: '+str(exc))
                    cleanup_live()
                    write_once(Path(release['root'])/'claims'/f'eval-{index:03d}.terminal-rejected.json',
                               dict(status='FAILED_NO_RETRY',error=final['error']),cap=65536)
            return final
        except BaseException as exc:
            raise ConsumedCaseFailure('consumed case terminal persistence failed: '+str(exc)) from exc
    except BaseException as exc:
        if claimed and not isinstance(exc,ConsumedCaseFailure):
            raise ConsumedCaseFailure('consumed case cleanup/persistence outcome UNKNOWN: '+str(exc)) from exc
        raise
    finally:
        if old_signals:
            signal.setitimer(signal.ITIMER_REAL,0)
            for sig,handler in old_signals.items():signal.signal(sig,handler)

def validate_child_invocation(intent, intent_path, intent_sha, *, environment=None, argv=None,
                              identity=None, parent_identity=None, parent_argv=None, now=None):
    """Direct invocations cannot bypass a living exact bound parent and claim."""
    environment = os.environ if environment is None else environment
    now = time.time() if now is None else now
    release = intent['release']; grant = intent['grant']; index = intent['index']
    a.validate_grant(release,grant,now=now)
    paths = case_paths(release,index)
    need(str(intent_path) == str(paths['intent']) and sha_file(intent_path) == intent_sha, 'intent path/SHA differs')
    need(intent['schema'] == 'z1_thirty_evaluation_intent023' and intent['output'] == str(paths['output'])
         and intent['private'] == str(paths['private']), 'child execution paths differ')
    need(intent['issued_epoch'] <= now < intent['deadline_epoch'] <= grant['expires_epoch']
         and intent['deadline_epoch']-intent['issued_epoch'] <= a.LIMITS['case_seconds']
         and intent['elapsed_limit_seconds'] == a.LIMITS['case_seconds'], 'child deadline differs')
    need(type(intent['nonce']) is str and uuid.UUID(hex=intent['nonce']).hex == intent['nonce'], 'nonce differs')
    command = child_command(release,intent_path,intent_sha)
    need((process_argv(os.getpid()) if argv is None else argv) == command, 'child exact argv differs')
    need(intent['child_argv'] == child_command(release,intent_path,'INTENT_SHA256'), 'bound child argv differs')
    parent = intent['parent']
    actual_parent = process_identity(os.getppid()) if parent_identity is None else parent_identity
    need(actual_parent == {k:parent[k] for k in ('pid','startticks')}, 'living parent PID/startticks differs')
    actual_argv = process_argv(parent['pid']) if parent_argv is None else parent_argv
    need(actual_argv == parent['argv'] == parent_command(release,index), 'parent exact argv differs')
    slurm = {key:environment.get(env) for key,env in (('job_id','SLURM_JOB_ID'),
        ('array_job_id','SLURM_ARRAY_JOB_ID'),('array_task_id','SLURM_ARRAY_TASK_ID'))}
    need(slurm == intent['slurm'], 'child Slurm identity differs')
    verify_ref(intent['claim_ref'],expected_path=paths['claim'])
    claim = read_json(paths['claim'])
    resolved = read_json(verify_ref(intent['resolved_ref'],expected_path=binding_paths(release,index)[0]))
    expected = dict(schema='z1_thirty_evaluation_claim023',status='CLAIMED_ONCE',release_sha256=digest(release),
        grant_sha256=digest(grant),resolved_sha256=intent['resolved_ref']['sha256'],index=index,nonce=intent['nonce'],
        parent=parent,slurm=slurm,issued_epoch=intent['issued_epoch'])
    need(canonical(claim) == canonical(expected), 'exclusive claim contents differ')
    need(canonical(intent['binding']) == canonical(resolved['cases'][index]), 'child binding differs')
    verify_private(paths['private'],environment)
    return paths


def execute_child(intent_path, intent_sha):
    """Only entry reaching the already qualified physical integration."""
    import resource
    for stream in (sys.stdout,sys.stderr):
        if hasattr(stream,'reconfigure'):stream.reconfigure(line_buffering=True,write_through=True)
    need(sha_file(intent_path) == intent_sha, 'intent SHA differs before read')
    intent = read_json(intent_path)
    release = intent['release']; grant = intent['grant']
    # Everything below this line is still stdlib and read-only until the exact
    # parent, allocation, claim, full package and producer are authenticated.
    paths = validate_child_invocation(intent,intent_path,intent_sha)
    a.validate_cpu_allocation(os.environ,socket.gethostname().split('.')[0],os.sched_getaffinity(0))
    frozen = verify_inputs(release,grant,now=time.time(),initialize=True)
    _,bound_ref=read_binding(release,grant,intent['index'])
    need(canonical(bound_ref)==canonical(intent['resolved_ref']),'child immutable binder reference differs')
    a.validate_grant(release,grant,now=time.time())
    need(not os.path.lexists(paths['child_claim']), 'child invocation already consumed')
    resource.setrlimit(resource.RLIMIT_FSIZE,(a.LIMITS['raw_bytes'],a.LIMITS['raw_bytes']))
    write_once(paths['child_claim'],dict(schema='z1_thirty_evaluation_child023',nonce=intent['nonce'],
        intent_sha256=intent_sha,identity=process_identity(os.getpid()),parent=intent['parent'],
        argv=process_argv(os.getpid())),cap=65536)
    # -S avoids ambient site startup; only the qualified pinned site is added.
    sys.path.insert(1,SITE)
    compiler = importlib.import_module('scripts.z1_timing_noise020.compiler')
    compiler.configure(frozen,paths['private'],paths['output'],f"eval-{intent['index']:03d}")
    compiler.verify_configured(frozen,paths['private'])
    from .integration import execute_claimed_intent
    result = execute_claimed_intent(intent)
    compiler.verify_configured(frozen,paths['private'])
    runtime = importlib.import_module('scripts.z1_credit_critic_campaign')
    runtime.verify_import_origins(frozen,Path(frozen['source_root']))
    a.validate_grant(release,grant,now=time.time())
    write_once(paths['output']/'child-result.json',result)
    return result


def close_scope(release, grant, *, audit_case=None, phase='final'):
    """File-only conservation ledger. Missing and failed cases remain visible."""
    need(phase in ('early','final'),'closure phase differs')
    a.validate_release(release)
    need(grant.get('release_sha256') == digest(release), 'closure release/grant join differs')
    producer.verify_package(release)
    root = Path(release['root']); outcomes = []; total_pass = 0; binding_refs = {}
    if audit_case is None:
        from .measurement import audit_case
    for index in range(60):
        paths = case_paths(release,index); output = paths['output']; status = 'HOLD_UNCLAIMED'; error = None
        consumed = os.path.lexists(paths['claim']); file_audit = None
        if consumed:
            status = 'INCOMPLETE_CONSUMED_NO_RETRY'
        try:
            rejected = root/'claims'/f'eval-{index:03d}.terminal-rejected.json'
            failure = root/'claims'/f'eval-{index:03d}.failed.json'
            if rejected.exists() or failure.exists():
                status = 'FAILED_NO_RETRY'; error = read_json(rejected if rejected.exists() else failure).get('error')
            elif (output/'final.json').exists():
                final = read_json(output/'final.json')
                need(consumed and final.get('index') == index and final.get('release_sha256') == digest(release)
                     and final.get('grant_sha256') == digest(grant), 'terminal scope differs')
                if final.get('status') == 'FAILED_NO_RETRY':
                    status = 'FAILED_NO_RETRY'; error = final.get('error')
                else:
                    need(final.get('status') == 'PASS', 'unknown terminal status')
                    a.validate_grant(release,grant,now=grant['issued_epoch'])
                    _,bound_ref=read_binding(release,grant,index)
                    binding_refs[str(index)]=bound_ref
                    need(final.get('resolved_sha256')==bound_ref['sha256'],'closure immutable binder reference differs')
                    verify_output_guard(release,index)
                    verify_ref(final['intent'],expected_path=paths['intent']); intent = read_json(paths['intent'])
                    verify_ref(final['audit'],expected_path=output/'file-audit.json')
                    file_audit = audit_case(intent,output)
                    need(file_audit.get('status') == 'PASS_FILE_AUDIT_ONLY' and file_audit.get('attempts') == 32
                         and file_audit.get('index') == index, 'complete32 file audit required')
                    # Measurement audit raw inventory can grow only by explicitly
                    # allowed supervisor records, whose refs are checked above.
                    compare_audit_replay(read_json(final['audit']['path']),file_audit)
                    status = 'PASS'; total_pass += 1
        except BaseException as exc:
            status = 'FAILED_FILE_AUDIT_NO_RETRY' if consumed else 'HOLD_INVALID_UNCLAIMED'
            error = type(exc).__name__+': '+str(exc)
        outcomes.append(dict(index=index,status=status,nominal_bank_starts=32,claim_consumed=consumed,
                             error=error,file_audit=file_audit))
    full30_verified=False;full30_error=None;full30_ref=None
    try:
        full30_ref=reference(root/'bindings'/'full30-proof.json')
        proof=read_json(root/'bindings'/'full30-proof.json',cap=32*a.MIB)
        all_resolved={}
        for cell in range(30):
            resolved,_=read_binding(release,grant,2*cell)
            all_resolved[str(cell)]=resolved
        producer.verify_full30_proof(release,grant,proof,early_resolved=all_resolved)
        full30_verified=True
    except BaseException as exc:full30_error=type(exc).__name__+': '+str(exc)
    counts = {}
    for item in outcomes:counts[item['status']] = counts.get(item['status'],0)+1
    need(len(outcomes) == 60 and sum(x['nominal_bank_starts'] for x in outcomes) == 1920,
         'finite sixty/1920 conservation failed')
    return dict(schema='z1_thirty_evaluation_closure023',phase=phase,status='COMPLETE_FILE_AUDIT_ONLY' if phase=='final' and total_pass == 60 and full30_verified else 'INCOMPLETE_NO_RETRY',
        release_sha256=digest(release),grant_sha256=digest(grant),case_count=60,nominal_bank_starts=1920,
        passed_cases=total_pass,passed_nominal_starts=32*total_pass,outcome_counts=counts,outcomes=outcomes,
        automatic_retry=False,raw_preserved=True,independent_backup_claimed=False,binding_refs=binding_refs,full30_proof_ref=full30_ref,
        full30_verified=full30_verified,full30_error=full30_error)


def compare_audit_replay(saved, current):
    """Replay preserves physical results and every previously inventoried byte."""
    mutable_inventory = {'raw_files','raw_bytes_before_audit'}
    need(canonical({k:v for k,v in saved.items() if k not in mutable_inventory}) ==
         canonical({k:v for k,v in current.items() if k not in mutable_inventory}), 'saved measurement/provenance differs')
    for name,ref in saved['raw_files'].items():
        need(current['raw_files'].get(name) == ref, 'previously audited raw bytes changed: '+name)


def verify_output_guard(release,index):
    from .measurement import raw_inventory
    output = case_paths(release,index)['output']
    guard = read_json(output/'terminal-guard.json',cap=65536)
    need(guard.get('schema') == 'z1_thirty_evaluation_terminal_guard023'
         and guard.get('status') == 'PASS_POSTWRITE_GUARD' and guard.get('index') == index
         and guard.get('release_sha256') == digest(release), 'bound postwrite guard differs')
    verify_ref(guard['final'],expected_path=output/'final.json')
    actual,total = raw_inventory(output)
    actual.pop('terminal-guard.json')
    need(canonical(actual) == canonical(guard['raw_files'])
         and sum(ref['size'] for ref in actual.values()) == guard['raw_bytes_before_guard'],
         'final raw inventory drift or unknown file')
    return guard


def drain_logs(selector,logs,totals,timeout,*,enforce=True):
    """Drain both owned pipes. Never truncate a failing block or discard tail."""
    for key,_ in selector.select(timeout):
        body = os.read(key.fileobj.fileno(),65536)
        if not body:
            selector.unregister(key.fileobj);key.fileobj.close();continue
        logs[key.data].write(body);totals[key.data] += len(body)
        if enforce:
            need(totals[key.data] <= a.LIMITS[key.data+'_bytes'], key.data+' byte cap exceeded')


class ConsumedCaseFailure(RuntimeError):
    """A consumed physical attempt can never be reported as admission refusal."""
    claim_consumed = True


class SupervisorInterrupted(RuntimeError):
    """Application cancellation must not be swallowed as selector EINTR."""


class InsufficientCaseWindow(ValueError):
    """Queued case stays unclaimed when its complete reviewed window cannot fit."""


def require_case_window(grant, *, now):
    remaining = grant['expires_epoch']-now
    if not remaining >= a.LIMITS['case_seconds']+a.LIMITS['cleanup_seconds']:
        raise InsufficientCaseWindow('HOLD: full 7200s case plus 60s cleanup authority window required')


class CleanupDeadlineExpired(TimeoutError):
    """Stop new persistence attempts after an interrupted cleanup deadline."""


SACCT='/usr/bin/sacct'
SACCT_VERSION='slurm 25.05.8-BullSequana.1.1'


def validate_job_ids(jobs):
    import re
    need(type(jobs)is list and len(jobs)==9 and len(set(jobs))==9
         and all(type(j)is str and re.fullmatch('[1-9][0-9]*',j)for j in jobs),'exact nine unique actual new producer jobs required')
    need(not set(jobs)&set(a.PRODUCER_JOBS),'old failed producer jobs cannot authorize recovery E')


def validate_terminal_snapshot(snapshot,jobs):
    validate_job_ids(jobs)
    need(type(snapshot)is dict and snapshot.get('schema')=='z1_recovery_terminal_jobs024'
         and snapshot.get('executable')==SACCT and snapshot.get('version')==SACCT_VERSION
         and snapshot.get('producer_jobs')==jobs and type(snapshot.get('observed_epoch'))in(int,float)
         and math.isfinite(snapshot['observed_epoch'])and snapshot['observed_epoch']>=0,
         'authentic bounded terminal snapshot required')
    rows=snapshot.get('rows')
    need(type(rows)is dict and set(rows)==set(jobs)
         and all(row=={'state':'COMPLETED','exit_code':'0:0'}for row in rows.values()),
         'HOLD_NO_CLAIM: all nine new allocations must be COMPLETED/0:0')
    return snapshot


def verify_training_terminal(jobs,*,run=subprocess.run,now=time.time):
    validate_job_ids(jobs)
    version=run([SACCT,'--version'],capture_output=True,text=True,timeout=5)
    need(version.returncode==0 and len(version.stdout)<=128 and len(version.stderr)<=4096
         and version.stdout.strip()==SACCT_VERSION,'qualified sacct executable/version unavailable')
    command=[SACCT,'-X','--jobs='+','.join(jobs),'--format=JobIDRaw,State,ExitCode','--parsable2','--noheader']
    output=run(command,capture_output=True,text=True,timeout=10)
    need(output.returncode==0 and len(output.stdout)<=4096 and len(output.stderr)<=4096,'bounded terminal accounting unavailable')
    rows={}
    for line in output.stdout.splitlines():
        fields=[v.strip()for v in line.split('|')]
        need(len(fields)==3 and fields[0]in jobs and fields[0]not in rows,'duplicate/step/foreign accounting row')
        rows[fields[0]]={'state':fields[1],'exit_code':fields[2]}
    result=dict(schema='z1_recovery_terminal_jobs024',executable=SACCT,version=SACCT_VERSION,
                producer_jobs=jobs,observed_epoch=now(),rows=rows)
    return validate_terminal_snapshot(result,jobs)


def external_bytes():
    # The recovery package was separately pinned before this call. Its immutable
    # budget copy was authenticated through verified_recovery_grant.
    module=importlib.import_module('z1_training_recovery024.quota')
    return module.external_usage()


def write_closure(release,result,*,quota_free,scan=None,phase='final'):
    """Prospective metadata-only terminal write, even for all60 HOLD outcomes.

    Its bytes consume the existing E envelope, not a new physical commitment.
    Never release unused training reservation or require future E funding here.
    """
    need(phase in ('early','final'),'closure phase differs')
    root=Path(release['root']);path=root/('preliminary-closure.json' if phase=='early' else 'closure.json')
    need(not os.path.lexists(path),'closure already consumed')
    body=canonical(result)+b'\n'
    need(len(body)<=16*a.MIB,'closure JSON cap exceeded')
    if scan is None:
        def scan(target):
            target=Path(target)
            if not os.path.lexists(target):return 0
            need(not target.is_symlink(),'closure tree symlink forbidden')
            if target.is_file():return regular_path(target).stat().st_size
            need(target.is_dir(),'closure regular tree required')
            total=0
            for entry in target.rglob('*'):
                need(not entry.is_symlink(),'closure tree symlink forbidden')
                if not entry.is_dir():total+=regular_path(entry).stat().st_size
            return total
    used=scan(root);controls=0
    for entry in root.iterdir():
        need(not entry.is_symlink(),'closure control symlink forbidden')
        if entry.name not in ('outputs','private','package','archives'):controls+=scan(entry)
    pending=len(body)
    need(controls+pending<=release['limits']['control_bytes'],'prospective closure control cap exceeded')
    _check_control_reservation(release,scan,pending)
    free=quota_free()
    need(type(free) is int and free>=release['limits']['quota_floor']+pending,
         'closure metadata cannot preserve single quota floor')
    # Terminal durable commit. No quota/authority check follows successful write.
    write_once(path,result,cap=16*a.MIB)
    return result
