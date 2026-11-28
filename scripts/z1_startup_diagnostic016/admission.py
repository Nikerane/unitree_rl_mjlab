"""Closed failed-pair64 proposal/admission, file inventory, and one-shot claims.

No physics, ML, scheduler or checkpoint deserialization is imported here.
Supplied approval is a binding artifact, never authority created by this module.
"""
from dataclasses import dataclass
from types import MappingProxyType
import hashlib
import json
import math
import os
from pathlib import Path
import stat

ROOT='/cephhome/eunikhilr/campaigns/z1-startup-observer-20261030-v2'
PRIOR_ROOT='/cephhome/eunikhilr/campaigns/z1-startup-observer-20261030-v1'
PACKAGE_ROOT='/cephhome/eunikhilr/campaigns/z1-startup-observer-20261030-preparation016/package016'
BATCH_LOG_ROOT='/cephhome/eunikhilr/campaigns/z1-startup-observer-20261030-preparation016/batchlogs'
TRAIN_ROOT='/cephhome/eunikhilr/campaigns/z1-credit-critic-screen-20261029-v3/source'
PYTHON='/cephhome/eunikhilr/repos/unitree_rl_mjlab/.venv/bin/python'
RESOLVED_PYTHON='/cephhome/eunikhilr/.local/share/uv/python/cpython-3.12.13-linux-x86_64-gnu/bin/python3.12'
PYTHON_SHA='d778d0b551287fb5f06c4464f78b616c086f8d42e94d8cfc209b12324cf937a1'
METADATA_SHA='e83f2670291a3b4710d7f5346989d047693679676678232c97ea1d25b9484643'
BANK_SHA='b0baebc9dee774c89091a16ed7ba6ce5bfb3df4e4a639b6faabf56ec9da43f22'
PACKAGE_ROLES=('__init__','trace_contract','observer','admission','worker','runtime','sealer','bootstrap','batch')
BANK_ROLES=('bank','adapter','contracts')
CASE_IDS=('failed-off','failed-on')
TOTAL_CAP=2147483648
QUOTA_FLOOR=1073741824
LIMITS=MappingProxyType(dict(case_seconds=300,allocation_seconds=900,cleanup_seconds=30,
    output_bytes=268435456,private_bytes=67108864,total_bytes=TOTAL_CAP,
    control_package_bytes=134217728,reserve_bytes=134217728,quota_floor=QUOTA_FLOOR))
COUNTS=MappingProxyType(dict(cases=2,worlds_per_case=32,science_starts=64,policy_calls=20,
    vector_integrations=1600,world_integrations=51200,pd_updates=200,
    initial_reset_contexts=128,discarded_wrapper_contexts=64,
    explicit_reset_contexts=64,max_native_autoreset_contexts=64,
    extra_forward_calls=0,extra_qualification_contexts=0))


def need(condition,message):
    if not condition: raise ValueError(message)


def canonical(value): return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')
def digest(value): return hashlib.sha256(canonical(value)).hexdigest()
def sha_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def check_ref(ref, *, sized=True):
    keys={'path','sha256','size'} if sized else {'path','sha256'}
    need(type(ref) is dict and set(ref)==keys,'reference fields differ')
    need(type(ref['path']) is str and Path(ref['path']).is_absolute() and str(Path(ref['path']))==ref['path'] and '..' not in Path(ref['path']).parts,'absolute normalized reference required')
    sha=ref['sha256'];need(type(sha) is str and len(sha)==64 and all(c in '0123456789abcdef' for c in sha),'invalid SHA256')
    if sized: need(type(ref['size']) is int and 0<ref['size']<=TOTAL_CAP,'invalid reference size')


def build_proposal(metadata,policies,package_refs,bank_refs,prior_good_pair):
    need(digest(metadata)==METADATA_SHA,'frozen metadata changed')
    need(canonical(policies)==canonical(metadata['checkpoints']),'selected checkpoint pins changed')
    for p in policies: check_ref(p)
    need(type(package_refs) is dict and set(package_refs)==set(PACKAGE_ROLES),'package roles differ')
    need(type(bank_refs) is dict and set(bank_refs)==set(BANK_ROLES),'bank roles differ')
    for ref in (*package_refs.values(),*bank_refs.values()): check_ref(ref)
    check_ref(prior_good_pair)
    need(Path(prior_good_pair['path']).is_relative_to(PRIOR_ROOT) and prior_good_pair['path']!=PRIOR_ROOT,'prior good pair must reside under consumed root')
    need(prior_good_pair['size']<=1024**2,'prior good pair document exceeds cap')
    worker_path=Path(package_refs['worker']['path'])
    need(worker_path.parts[-3:]==('scripts','z1_startup_diagnostic016','worker.py'),'worker must use reviewed namespace layout')
    package_dir=worker_path.parent
    need(package_dir==Path(PACKAGE_ROOT)/'scripts'/'z1_startup_diagnostic016','fresh package016 root required')
    for role,ref in package_refs.items():
        filename='__main__.py' if role=='bootstrap' else 'startup.sbatch' if role=='batch' else role+'.py'
        need(Path(ref['path'])==package_dir/filename,'package role path differs')
    need(bank_refs['bank']['sha256']==BANK_SHA,'bank identity changed')
    need(sum(r['size'] for r in package_refs.values())<=LIMITS['control_package_bytes'],'package inventory cap')
    need(2*(LIMITS['output_bytes']+LIMITS['private_bytes'])+LIMITS['control_package_bytes']+LIMITS['reserve_bytes']<=TOTAL_CAP,'declared budget does not fit')
    cases=[]
    for i,cid in enumerate(CASE_IDS):
        cases.append(dict(case_id=cid,policy_index=1,dense=bool(i%2),seed=2026103001,
            output=f'{ROOT}/outputs/{cid}',private=f'{ROOT}/private/{cid}',claim=f'{ROOT}/claims/{cid}.json'))
    value=dict(schema='z1_startup_release016',status='PROPOSAL_NOT_AUTHORIZED',root=ROOT,
        owner='root',frozen_source_root=TRAIN_ROOT,package_root=str(Path(package_refs['worker']['path']).parents[2]),metadata=metadata,policies=policies,package_refs=package_refs,bank_refs=bank_refs,prior_good_pair=prior_good_pair,
        cases=cases,counts=dict(COUNTS),limits=dict(LIMITS),batch_log_root=BATCH_LOG_ROOT,retry=False,requeue=False,resume=False,
        python=dict(path=PYTHON,resolved=RESOLVED_PYTHON,sha256=PYTHON_SHA),
        allocation=dict(node='cn0724',cpus=2,memory_mib=8192,gpus=0,threads=2))
    return json.loads(canonical(value))

@dataclass(frozen=True)
class ValidatedRelease:
    canonical_json: bytes
    authorized: bool
    def data(self): return json.loads(self.canonical_json)


def validate_release(manifest,now,approval=None):
    need(type(now) in (int,float) and math.isfinite(now) and now>=0,'invalid admission clock')
    need(type(manifest) is dict,'manifest mapping required')
    try: expected=build_proposal(manifest['metadata'],manifest['policies'],manifest['package_refs'],manifest['bank_refs'],manifest['prior_good_pair'])
    except (KeyError,TypeError) as exc: raise ValueError('malformed manifest') from exc
    need(canonical(manifest)==canonical(expected),'closed manifest facts differ')
    authorized=False
    if approval is not None:
        need(type(approval) is dict and set(approval)=={'schema','owner','scope','manifest_sha256','issued_epoch','expires_epoch'},'approval fields differ')
        need(approval['schema']=='z1_startup_approval016' and approval['owner']=='root' and approval['scope']=='startup_failed_pair64','root startup authority missing')
        need(approval['manifest_sha256']==digest(manifest),'approval is not bound to manifest')
        issued,expiry=approval['issued_epoch'],approval['expires_epoch']
        need(type(issued) in (int,float) and type(expiry) in (int,float) and math.isfinite(issued) and math.isfinite(expiry),'invalid authority clock')
        need(0<=issued<=now<expiry and 0<expiry-issued<=86400,'stale/future/overlong authority')
        authorized=True
    return ValidatedRelease(canonical(manifest),authorized)


def inventory_for(manifest):
    refs={f'package:{k}':v for k,v in manifest['package_refs'].items()}
    refs.update({f'bank:{k}':v for k,v in manifest['bank_refs'].items()})
    refs.update({f'checkpoint:{i}':v for i,v in enumerate(manifest['policies'])})
    refs['prior_good_pair']=manifest['prior_good_pair']
    refs['manifest']=manifest['metadata']['manifest']
    content=manifest['metadata']['manifest_content']
    for kind in ('source','runtime','asset'):
        for path,sha in content[kind+'_files'].items():
            absolute=str(Path(TRAIN_ROOT)/path) if kind=='source' else path
            refs[kind+':'+path]=dict(path=absolute,sha256=sha)
    refs['python']=dict(path=PYTHON,resolved=RESOLVED_PYTHON,sha256=PYTHON_SHA)
    return refs


def regular_path(path):
    p=Path(path);need(p.is_absolute(),'absolute file required')
    for component in (p,*p.parents):
        need(not component.is_symlink(),'symlink file/path component forbidden')
    need(stat.S_ISREG(p.stat().st_mode),'regular file required')
    return p


def verify_inventory(refs):
    need(type(refs) is dict and bool(refs),'inventory missing')
    for role,ref in refs.items():
        if role=='prior_good_pair':
            verify_prior_good_pair(ref)
            continue
        if set(ref)=={'path','resolved','sha256'}:
            need(ref==dict(path=PYTHON,resolved=RESOLVED_PYTHON,sha256=PYTHON_SHA),'only literal pinned python alias allowed')
            need(str(Path(PYTHON).resolve(strict=True))==RESOLVED_PYTHON,'python alias target drift')
            p=regular_path(RESOLVED_PYTHON)
        else:
            check_ref(ref,sized='size' in ref);p=regular_path(ref['path'])
        if 'size' in ref: need(p.stat().st_size==ref['size'],'inventory size differs')
        need(sha_file(p)==ref['sha256'],'inventory SHA differs: '+str(p))
    return True


def verify_prior_good_pair(ref):
    """Bounded file-only check of consumed evidence, never a grant of authority."""
    check_ref(ref)
    p=regular_path(ref['path'])
    need(p.is_relative_to(PRIOR_ROOT) and str(p)!=PRIOR_ROOT,'prior good pair outside consumed root')
    need(ref['size']<=1024**2,'prior good pair document exceeds cap')
    fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,'rb') as stream:
        before=os.fstat(stream.fileno())
        need(stat.S_ISREG(before.st_mode) and before.st_size==ref['size'],'prior good pair size/type differs')
        body=stream.read(1024**2+1)
        after=os.fstat(stream.fileno())
    need(len(body)==ref['size'] and hashlib.sha256(body).hexdigest()==ref['sha256']
         and (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),'prior good pair SHA/size/stability differs')
    record=json.loads(body)
    need(body==canonical(record)+b'\n','prior good pair canonical framing differs')
    need(type(record) is dict and set(record)=={'schema','cases','semantics','result'}
         and record['schema']=='z1_startup_pair_audit013'
         and record['cases']==['good-off','good-on']
         and record['semantics']=='SOFTWARE_ONLY_NOT_PHYSICAL_QUALIFICATION','prior good pair wrapper differs')
    result=record['result']
    need(type(result) is dict and result.get('schema')=='z1_startup_pair_audit013'
         and result.get('status')=='PARITY_PASS' and result.get('cases')==['good-off','good-on']
         and type(result.get('observed_physics_samples')) is int and result['observed_physics_samples']==800
         and result.get('physical_scientific_qualification')=='NOT_ESTABLISHED_BY_FILE_AUDIT','prior good pair result differs')
    return True


def validate_allocation(environ,hostname,affinity,executable,resolved_executable,hash_fn):
    need(hostname=='cn0724','unqualified node')
    required={'SLURM_JOB_NODELIST':'cn0724','SLURMD_NODENAME':'cn0724','SLURM_CPUS_PER_TASK':'2','SLURM_MEM_PER_NODE':'8192','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2'}
    need(all(environ.get(k)==v for k,v in required.items()),'allocation/thread facts differ')
    job=environ.get('SLURM_JOB_ID');need(type(job) is str and job.isdigit() and int(job)>0,'Slurm allocation required')
    need(environ.get('CUDA_VISIBLE_DEVICES') in ('','-1') and environ.get('SLURM_GPUS') in (None,'0') and environ.get('SLURM_GPUS_ON_NODE') in (None,'0') and environ.get('SLURM_JOB_GPUS') in (None,'') and environ.get('SLURM_STEP_GPUS') in (None,''),'no-GPU allocation required')
    need(type(affinity) in (set,frozenset) and len(affinity)==2 and all(type(x) is int and x>=0 for x in affinity),'exact two-core affinity required')
    need(executable==PYTHON and resolved_executable==RESOLVED_PYTHON and hash_fn(resolved_executable)==PYTHON_SHA,'qualified interpreter differs')
    return True


def assert_fresh_paths(paths):
    need(len(set(map(str,paths)))==len(paths),'duplicate fresh paths')
    for path in paths:
        need(not os.path.lexists(path),'existing/stale path: '+str(path))
        parent=Path(path).parent
        for p in (parent,*parent.parents): need(not p.is_symlink(),'symlink parent forbidden')


def claim_once(path,record):
    body=canonical(record)+b'\n'
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'wb') as stream: stream.write(body);stream.flush();os.fsync(stream.fileno())
    directory=os.open(Path(path).parent,os.O_RDONLY|os.O_DIRECTORY)
    try: os.fsync(directory)
    finally: os.close(directory)
