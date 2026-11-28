"""Finite recovery admission and lifecycle primitives. UNISSUED until root+user grants."""
import importlib
import math
import os
from pathlib import Path
import re
import signal
import socket
import stat
import sys
import threading
import time
import uuid
from .files import canonical,decode,digest,need,verify_ref
from .release import validate_release
from .science import ROOT,RETAINED,REPLACEMENTS
from .producers import fresh_cells,require_replacement_approval

PYTHON='/cephhome/eunikhilr/repos/unitree_rl_mjlab/.venv/bin/python'
SITE='/cephhome/eunikhilr/repos/unitree_rl_mjlab/.venv/lib/python3.12/site-packages'
PACKAGE=ROOT+'/package/z1_training_recovery024'
RECIPE_SHA='b575085691a1d64d73c3362b998f5a1b73037e12eb61396a57aae70c1660cca4'
EXTERNAL_BUDGET_SHA='bdded694cd33db1d1ce6c65a0fd2a82ac42c936574127b609e3eb1efa3492256'
CACHE_KEYS=('XDG_CACHE_HOME','TORCH_HOME','TRITON_CACHE_DIR','NUMBA_CACHE_DIR','MPLCONFIGDIR',
    'PYTHONPYCACHEPREFIX','TMPDIR','TMP','TEMP','WARP_CACHE_PATH','CUDA_CACHE_PATH',
    'TORCHINDUCTOR_CACHE_DIR','TORCH_EXTENSIONS_DIR')
ADMISSION_SECONDS=20
Q_ADMISSION_SECONDS=10
PUBLICATION_SECONDS=30


def regular(path):
    p=Path(path);need(p.is_absolute()and '..'not in p.parts and not any(q.is_symlink()for q in(p,*p.parents)),'canonical nonsymlink file required')
    need(stat.S_ISREG(p.stat().st_mode),'regular file required');return p

def sha_file(path):
    import hashlib
    h=hashlib.sha256()
    with regular(path).open('rb')as stream:
        for block in iter(lambda:stream.read(1024**2),b''):h.update(block)
    return h.hexdigest()

def read_json(path,cap=16*1024**2):
    p=regular(path);need(p.stat().st_size<=cap,'JSON cap exceeded');return decode(p.read_bytes())

def reference(path):
    p=regular(path);return dict(path=str(p),size=p.stat().st_size,sha256=sha_file(p))


def planned_ref(path,value):
    import hashlib
    body=canonical(value)+b'\n';need(len(body)<=16*1024**2,'JSON cap exceeded before consumption')
    return dict(path=str(path),size=len(body),sha256=hashlib.sha256(body).hexdigest())


def terminal_reservation(path,value):
    ref=planned_ref(path,value)
    fence=dict(schema='z1_recovery_terminal_commit024',terminal=ref)
    return {str(path):ref['size'],str(path)+'.pending':len(canonical(fence))+1}


def commit_terminal(path,value,guard):
    """A finite durability fence, not authority. Uncertainty remains visible."""
    path=Path(path);pending=Path(str(path)+'.pending');committed=Path(str(path)+'.committed')
    need(not any(os.path.lexists(p)for p in(path,pending,committed)),'terminal/fence already consumed')
    fence=dict(schema='z1_recovery_terminal_commit024',terminal=planned_ref(path,value))
    mask=None
    try:
        if value.get('status')!='FAILED_NO_RETRY':require_running(guard)
        # Durability I/O stays interruptible. A timeout here preserves pending,
        # never a committed success. Only publication/bookkeeping is masked.
        guard.live();write_once(pending,fence);guard.live();write_once(path,value);guard.live()
        if value.get('status')!='FAILED_NO_RETRY':require_running(guard)
        mask=signal.pthread_sigmask(signal.SIG_BLOCK,set())
        signal.pthread_sigmask(signal.SIG_BLOCK,{signal.SIGTERM,signal.SIGINT,signal.SIGALRM})
        guard.live()
        if value.get('status')!='FAILED_NO_RETRY':require_running(guard)
        need(not signal.sigpending()&{signal.SIGTERM,signal.SIGINT,signal.SIGALRM},
             'terminal interrupted before publication; durability UNKNOWN')
        # Only an acknowledged payload file AND directory fsync can publish this
        # marker. Its rename may be lost on host crash; that causes HOLD, never PASS.
        need(not os.path.lexists(committed),'committed fence already exists')
        os.rename(pending,committed);guard.committed_path=str(path)
        if getattr(guard,'deadline',None)is None:
            signal.setitimer(signal.ITIMER_REAL,0)
            if signal.SIGALRM in signal.sigpending():signal.sigwait({signal.SIGALRM})
        else:
            # A FAILED case may be followed by one slot-failure write. Preserve
            # the original absolute cleanup bound; never consume its alarm.
            signal.setitimer(signal.ITIMER_REAL,max(.001,guard.deadline-time.monotonic()))
    except BaseException as exc:
        raise ConsumedFailure('terminal durability UNKNOWN: '+str(exc))from exc
    finally:
        if mask is not None:signal.pthread_sigmask(signal.SIG_SETMASK,mask)


def verify_terminal_commit(path):
    path=Path(path)
    need(not os.path.lexists(str(path)+'.pending'),'terminal durability UNKNOWN: pending fence')
    marker=read_json(str(path)+'.committed')
    need(marker==dict(schema='z1_recovery_terminal_commit024',terminal=reference(path)),
         'committed terminal payload differs')
    return marker

def write_once(path,value,cap=16*1024**2):
    path=Path(path);body=canonical(value)+b'\n'
    need(len(body)<=cap and path.is_absolute()and not any(q.is_symlink()for q in(path,*path.parents)),'bounded nonsymlink exclusive write required')
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    try:
        with os.fdopen(fd,'wb')as stream:stream.write(body);stream.flush();os.fsync(stream.fileno())
        directory=os.open(path.parent,os.O_RDONLY)
        try:os.fsync(directory)
        finally:os.close(directory)
    except BaseException as exc:exc.claim_consumed=True;raise


def validate_grant(release,grant,*,now):
    validate_release(release)
    fields={'schema','owner','scope','release_sha256','package_manifest_ref','user_approval_ref',
        'qualification_recipe_ref','external_budget_ref','issued_epoch','expires_epoch'}
    need(type(grant)is dict and set(grant)==fields,'separate exact root recovery grant required')
    need(grant['schema']=='z1_training_recovery_grant024'and grant['owner']=='root'
         and grant['scope']=='fresh26_retain4_full500'and grant['release_sha256']==digest(release),'root recovery scope differs')
    issue,end=grant['issued_epoch'],grant['expires_epoch']
    need(all(type(v)in(int,float)and math.isfinite(v)for v in(issue,end,now))
         and 0<=issue<=now<end and 0<end-issue<=72*3600,'expired/future/overlong recovery grant')
    for key in ('package_manifest_ref','user_approval_ref','qualification_recipe_ref','external_budget_ref'):verify_ref(grant[key])
    approval=read_json(grant['user_approval_ref']['path'])
    need(approval.get('schema')=='z1_training_recovery_user_approval024'and approval.get('status')=='EXPLICIT_USER_APPROVAL'
         and approval.get('recovery_release_sha256')==digest(release)
         and approval.get('fresh_indices')==[c['index']for c in fresh_cells(release)]
         and type(approval.get('user_message_ref'))is str and bool(approval['user_message_ref']),
         'actual explicit user approval reference required; preparation is not authority')
    require_replacement_approval(release,approval.get('replacement_indices'))
    need(grant['qualification_recipe_ref']['sha256']==RECIPE_SHA,'exact fresh Q3 route differs')
    need(grant['external_budget_ref']['sha256']==EXTERNAL_BUDGET_SHA,'external declared budget bytes changed')
    from .quota import EXTERNAL_ROOT
    need(grant['external_budget_ref']['path']==ROOT+'/external-budget.json','our immutable external budget copy required')
    external=read_json(grant['external_budget_ref']['path'])
    need(type(external.get('max_new_remote_storage_gib'))in(int,float)
         and external['max_new_remote_storage_gib']==1.5,'external1.5GiB commitment differs')
    return grant


def verify_package(grant):
    manifest=read_json(grant['package_manifest_ref']['path']);root=Path(PACKAGE)
    need(manifest.get('schema')=='z1_training_recovery_package024'and manifest.get('root')==str(root),'package root differs')
    files=manifest.get('files');need(type(files)is dict and files,'package closure required')
    actual=set()
    for p in root.rglob('*'):
        need(not p.is_symlink(),'package symlink forbidden')
        if p.is_dir():continue
        regular(p);actual.add(str(p.relative_to(root)))
    need(actual==set(files),'package closure differs')
    for name,pin in files.items():need(sha_file(root/name)==pin,'package SHA differs: '+name)
    need(Path(__file__)==root/'operations.py','operations import escaped package')


def verify_source(release,*,initialize=False):
    """Only stdlib until complete688/375/32/compiler3/Python inventory is verified."""
    original=release['original_release'];source=Path(release['source_root'])
    actual=set()
    for p in source.rglob('*'):
        need(not p.is_symlink(),'source symlink forbidden')
        if p.is_dir():continue
        regular(p);actual.add(str(p.relative_to(source)))
    need(actual==set(release['source_files']),'source closure differs')
    for kind in ('source_files','runtime_files','asset_files'):
        for name,pin in release[kind].items():
            p=source/name if kind=='source_files'else Path(name)
            need(sha_file(p)==pin,'frozen input changed: '+str(p))
    for name,pin in release['compiler_policy']['runtime_files'].items():need(sha_file(name)==pin,'compiler source changed')
    py=original['python'];need(py['path']==PYTHON and str(Path(PYTHON).resolve())==py['resolved']and sha_file(py['resolved'])==py['sha256'],'qualified Python differs')
    if initialize:
        need(not any(n=='scripts'or n.startswith('scripts.')or n=='src'or n.startswith('src.')for n in sys.modules),'ambient scientific/producer namespace refused')
        sys.path.insert(0,str(source))
    artifacts=importlib.import_module('scripts.z1_timing_noise020.artifacts')
    processes=importlib.import_module('scripts.z1_timing_noise020.processes')
    compiler=importlib.import_module('scripts.z1_timing_noise020.compiler')
    for n,m in list(sys.modules.items()):
        if n.startswith('scripts.')and getattr(m,'__file__',None):
            p=Path(m.__file__);need(p.is_relative_to(source)and sha_file(p)==release['source_files'].get(str(p.relative_to(source))),'frozen module import escaped')
    return artifacts,processes,compiler


def identity(pid):
    row=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
    need(row[19].isdigit(),'startticks required');return dict(pid=pid,startticks=row[19])

def argv(pid):return [x.decode()for x in Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')[:-1]]

def parent_command(slot):
    return [PYTHON,'-B','-I','-S',PACKAGE+'/bootstrap.py',*(['qualify']if slot is None else['slot','--slot',str(slot)])]

def child_command(path,pin):return [PYTHON,'-B','-I','-S',PACKAGE+'/bootstrap.py','child','--intent',str(path),'--intent-sha',pin]


def require_window(grant,*,now,seconds=7200):
    need(grant['expires_epoch']-now>=seconds+60+60,'HOLD_UNCLAIMED: complete case, finalization and cleanup authority window required')


def slot_seconds(count,*,qualify):
    need(type(count)is int and 1<=count<=4,'finite whole-slot case count required')
    return count*((720 if qualify else 7200)+60+(Q_ADMISSION_SECONDS if qualify else ADMISSION_SECONDS))+(0 if qualify else 600)+PUBLICATION_SECONDS+60+180


def finish_admission():
    """Called under the claim signal mask, before any exclusive consumption."""
    signal.setitimer(signal.ITIMER_REAL,0)
    if signal.SIGALRM in signal.sigpending():signal.sigwait({signal.SIGALRM})
    need(not signal.sigpending()&{signal.SIGTERM,signal.SIGINT},'HOLD_UNCLAIMED: pending user cancellation')


def require_slot_window(grant,*,end_epoch,now,count,qualify):
    seconds=slot_seconds(count,qualify=qualify)
    need(grant['expires_epoch']-now>=seconds and end_epoch-now>=seconds,
         'HOLD_UNCLAIMED: entire fixed slot cannot fit authority/Slurm window')


def slurm_remaining(requested,*,environ,now):
    value=environ.get('SLURM_JOB_END_TIME','')
    need(type(value)is str and re.fullmatch('[1-9][0-9]*',value),'strict SLURM_JOB_END_TIME required')
    remaining=int(value)-now
    need(math.isfinite(remaining)and remaining>0,'actual Slurm allocation expired')
    return min(requested,remaining)


def require_allocation_window(deadline,*,now,seconds,seal_seconds):
    need(deadline-now>=seconds+60+seal_seconds+PUBLICATION_SECONDS+60+180,
         'HOLD_UNCLAIMED: full case, finalization, sealing, cleanup and Slurm exit margin required')


def private_environment(private,environ):
    private=Path(private);need(not os.path.lexists(private),'private directory already consumed');private.mkdir(mode=0o700)
    for name in('cache','tmp','mpl','pycache'):(private/name).mkdir(mode=0o700)
    env={k:v for k,v in environ.items()if k not in('PYTHONPATH','PYTHONHOME','LD_PRELOAD','LD_LIBRARY_PATH')}
    for key in CACHE_KEYS:
        category='tmp'if key in('TMPDIR','TMP','TEMP')else'mpl'if key=='MPLCONFIGDIR'else'pycache'if key=='PYTHONPYCACHEPREFIX'else'cache'
        env[key]=str(private/category)
    env.update(OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',GIT_PYTHON_REFRESH='quiet',TZ='UTC')
    return env


def verify_private(private,environ):
    for key in CACHE_KEYS:
        category='tmp'if key in('TMPDIR','TMP','TEMP')else'mpl'if key=='MPLCONFIGDIR'else'pycache'if key=='PYTHONPYCACHEPREFIX'else'cache'
        p=Path(private)/category;need(p.is_dir()and not p.is_symlink()and environ.get(key)==str(p),'private routing differs')


class ConsumedFailure(RuntimeError):
    claim_consumed=True


class SupervisorInterrupted(RuntimeError):
    """Application cancellation must not be swallowed as selector EINTR."""


def require_running(guard):
    if getattr(guard,'interrupted',None)is not None:
        raise SupervisorInterrupted('received allocation signal '+str(guard.interrupted))


class Signals:
    """Interruptible best-effort cleanup; Slurm is the final D-state I/O bound."""
    def __init__(self,seconds,*,slurm_end_epoch=None):
        self.seconds=seconds;self.old={};self.deadline=None;self.expired=False
        self.allocation_deadline=time.monotonic()+seconds;self.slurm_end_epoch=slurm_end_epoch
        self.committed_path=None;self.cancel_requested=False;self.interrupted=None;self.claim_consumed=False
    def __enter__(self):
        need(threading.current_thread()is threading.main_thread()and signal.getitimer(signal.ITIMER_REAL)==(0.,0.),'main thread/no existing timer required')
        self.old={s:signal.getsignal(s)for s in(signal.SIGTERM,signal.SIGINT,signal.SIGALRM)}
        try:
            for s in self.old:signal.signal(s,self.stop)
            signal.setitimer(signal.ITIMER_REAL,max(.001,self.seconds-180));return self
        except BaseException:
            signal.setitimer(signal.ITIMER_REAL,0)
            for s,h in self.old.items():signal.signal(s,h)
            raise
    def arm(self,seconds):
        remaining=min(seconds,self.allocation_deadline-time.monotonic()-60-180)
        need(remaining>0,'allocation deadline exceeded');signal.setitimer(signal.ITIMER_REAL,remaining)
    def stop(self,signum,frame):
        self.interrupted=signum
        if signum in(signal.SIGTERM,signal.SIGINT):self.cancel_requested=True
        self.cleanup();raise SupervisorInterrupted('allocation signal '+str(signum))
    def alarm(self,signum,frame):self.expired=True;raise TimeoutError('cleanup deadline expired; consumed outcome UNKNOWN')
    def cleanup(self):
        if self.deadline is None:
            self.deadline=time.monotonic()+60
            for s in(signal.SIGTERM,signal.SIGINT):signal.signal(s,signal.SIG_IGN)
            signal.signal(signal.SIGALRM,self.alarm);signal.setitimer(signal.ITIMER_REAL,60)
    def live(self):
        if self.expired or self.deadline is not None and time.monotonic()>=self.deadline:
            self.expired=True;raise ConsumedFailure('cleanup expired; no new persistence permitted')
    def __exit__(self,*exc):
        if self.claim_consumed and exc[1]is not None:exc[1].claim_consumed=True
        try:
            signal.setitimer(signal.ITIMER_REAL,0)
            for s,h in self.old.items():signal.signal(s,h)
        except BaseException as error:
            if self.claim_consumed:error.claim_consumed=True
            raise
        return False


def verify_output_ref(ref):
    need(type(ref)is dict and set(ref)=={'path','sha256','size'}and type(ref['size'])is int and 0<=ref['size']<=128*1024**2,'bounded output reference required')
    p=regular(ref['path']);need(p.stat().st_size==ref['size']and sha_file(p)==ref['sha256'],'output reference changed')
    return p
