"""Finite Slurm entrypoint. Requires separately issued, exact startup authority."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import socket
import sys
import time

# Under -I -S the script directory is absent; only this reviewed pure package
# is made importable before validation. Scientific paths are configured later.
PACKAGE_ROOT=Path(__file__).resolve().parents[2]
if __package__ in (None,''):
    sys.path.insert(0,str(PACKAGE_ROOT))
from scripts.z1_startup_diagnostic016 import admission,worker


def read_document(path,pin,*,intent=False):
    path=admission.regular_path(path)
    admission.need(path.stat().st_size<=2*1024**2,'bounded document required')
    body=path.read_bytes()
    value=json.loads(body)
    expected=admission.canonical(value)+(b'\n' if intent else b'')
    admission.need(body==expected,'document must use exact canonical byte representation')
    # Claims bind canonical intent contents. The only allowed file framing is
    # one newline; manifest/approval files have no additional framing.
    actual=admission.digest(value) if intent else hashlib.sha256(body).hexdigest()
    admission.need(actual==pin,'document SHA differs')
    return value


def allocation_facts():
    return dict(environ=os.environ,hostname=socket.gethostname().split('.')[0],
                affinity=os.sched_getaffinity(0),executable=sys.executable,
                resolved_executable=str(Path(sys.executable).resolve(strict=True)),
                hash_fn=admission.sha_file)


def quota_free():
    root='/cephhome/eunikhilr'
    maximum=int(os.getxattr(root,'ceph.quota.max_bytes'))
    used=int(os.getxattr(root,'ceph.dir.rbytes'))
    admission.need(maximum==107374182400 and 0<=used<=maximum,'unexpected quota accounting')
    return maximum-used


def unblock_child_signals():
    """The parent masks signals during Popen until it owns the child handle."""
    signal.pthread_sigmask(signal.SIG_UNBLOCK,{signal.SIGTERM,signal.SIGINT,signal.SIGALRM})


def main(argv=None):
    unblock_child_signals()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest')
    parser.add_argument('--manifest-sha')
    parser.add_argument('--approval')
    parser.add_argument('--approval-sha')
    parser.add_argument('--intent')
    parser.add_argument('--intent-sha')
    args=parser.parse_args(argv)
    admission.need(sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode,
                   'exact isolated no-site/no-bytecode interpreter flags required')
    admission.need(sys.executable==admission.PYTHON,'qualified venv invocation required')
    allocation=allocation_facts()
    admission.validate_allocation(**allocation)
    # Bound a single process's file growth even while the supervisor is waiting.
    resource.setrlimit(resource.RLIMIT_FSIZE,((128 if args.intent is not None else 16)*1024**2,128*1024**2))
    if args.intent is not None:
        admission.need(args.intent_sha and not any((args.manifest,args.manifest_sha,args.approval,args.approval_sha)),
                       'mixed parent/child arguments forbidden')
        intent=read_document(args.intent,args.intent_sha,intent=True)
        expected=Path(intent['release']['root'])/'intents'/(intent['case']['case_id']+'.json')
        admission.need(Path(args.intent)==expected,'child intent path differs')
        # -I ignores PYTHONPYCACHEPREFIX; set an explicit fresh private prefix.
        admission.validate_release(intent['release'],time.time(),intent['approval'])
        sys.pycache_prefix=str(Path(intent['case']['private'])/'pycache')
        result=worker.child_main(intent,allocation=allocation)
        print(json.dumps({'status':result['status'],'case_id':result['case_id']}),flush=True)
        return 0
    admission.need(all((args.manifest,args.manifest_sha,args.approval,args.approval_sha))
                   and args.intent_sha is None,'all bound parent document arguments required')
    start=time.monotonic()
    def preflight_timeout(signum,frame):
        raise TimeoutError('bounded startup preflight expired')
    old=signal.signal(signal.SIGALRM,preflight_timeout)
    signal.setitimer(signal.ITIMER_REAL,300)
    try:
        manifest=read_document(args.manifest,args.manifest_sha)
        approval=read_document(args.approval,args.approval_sha)
        admission.validate_release(manifest,time.time(),approval)
        admission.need(Path(manifest['package_root'])==PACKAGE_ROOT,'entrypoint package root differs')
        admission.verify_inventory(admission.inventory_for(manifest))
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        signal.signal(signal.SIGALRM,old)
    # supervise accounts all elapsed allocation time from this preflight start.
    result=worker.supervise(manifest,approval,now=time.time(),quota_free=quota_free,
                            allocation=allocation,started_at=start)
    print(json.dumps(result,sort_keys=True),flush=True)
    return 0 if result['status']=='RAW_REVIEW_REQUIRED' else 1


if __name__=='__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(json.dumps({'status':'FAILED_NO_RETRY','stage':'bootstrap_or_preflight',
                          'error':type(exc).__name__+': '+str(exc)}),file=sys.stderr,flush=True)
        raise SystemExit(1)
