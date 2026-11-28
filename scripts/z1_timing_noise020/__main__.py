"""Explicit finite Slurm training or qualification entrypoint."""
import argparse
import hashlib
import os
from pathlib import Path
import resource
import signal
import socket
import sys
import time

SOURCE=Path(__file__).resolve().parents[2]
if __package__ in (None,''):sys.path.insert(0,str(SOURCE))
from scripts.z1_timing_noise020 import admission as a,worker

def read_document(path,pin):
    value=a.read_json(path)
    a.need(Path(path).read_bytes() in (a.canonical(value),a.canonical(value)+b'\n'),'canonical document bytes required')
    a.need(a.digest(value)==pin,'document SHA differs')
    return value

def allocation_facts():
    return dict(environ=os.environ,hostname=socket.gethostname().split('.')[0],affinity=os.sched_getaffinity(0),
                executable=sys.executable,resolved_executable=str(Path(sys.executable).resolve(strict=True)),hash_fn=a.sha_file)

def quota_free():
    root='/cephhome/eunikhilr'
    maximum=int(os.getxattr(root,'ceph.quota.max_bytes'));used=int(os.getxattr(root,'ceph.dir.rbytes'))
    a.need(maximum==107374182400 and 0<=used<=maximum,'unexpected quota accounting')
    return maximum-used

def main(argv=None):
    start=time.monotonic()
    signal.pthread_sigmask(signal.SIG_UNBLOCK,{signal.SIGTERM,signal.SIGINT,signal.SIGALRM})
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--slot',type=int);mode.add_argument('--qualify',action='store_true');mode.add_argument('--intent')
    for name in ('manifest','manifest-sha','approval','approval-sha','intent-sha'):parser.add_argument('--'+name)
    args=parser.parse_args(argv)
    a.need(sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode,'-B -I -S flags required')
    a.need(sys.executable==a.PYTHON,'qualified Python required')
    resource.setrlimit(resource.RLIMIT_FSIZE,((128*a.MIB if args.intent else 512*1024),128*a.MIB))
    def timeout(signum,frame):raise TimeoutError('preflight deadline')
    previous=signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,300)
    try:
        if args.intent:
            a.need(args.intent_sha and not any((args.manifest,args.manifest_sha,args.approval,args.approval_sha)),'mixed child arguments')
            intent=read_document(args.intent,args.intent_sha);release=intent['release'];approval=intent['approval']
            cid=intent['case']['name'] if intent['slot'] is None else f"cell-{intent['case']['index']:02d}"
            a.need(Path(args.intent)==Path(release['root'])/'intents'/(cid+'.json'),'intent path differs')
        else:
            a.need(all((args.manifest,args.manifest_sha,args.approval,args.approval_sha)) and args.intent_sha is None,'bound parent documents required')
            release=read_document(args.manifest,args.manifest_sha);approval=read_document(args.approval,args.approval_sha)
        a.need(a.validate_release(release,time.time(),approval).authorized,'root approval required')
        a.need(str(SOURCE)==release['source_root'],'entrypoint outside frozen source')
        a.verify_inventory(a.inventory_for(release));a.verify_source_closure(release)
        facts=allocation_facts();a.validate_allocation(**facts)
        from scripts.z1_credit_critic_campaign import allocation_identity
        allocation=dict(facts=facts,identity=allocation_identity())
    finally:signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,previous)
    if args.intent:
        result=worker.child_main(intent,allocation=allocation)
    else:
        kwargs=dict(now=time.time(),quota_free=quota_free,allocation=allocation,started_at=start)
        result=worker.qualify(release,approval,**kwargs) if args.qualify else worker.supervise(release,approval,slot=args.slot,**kwargs)
    print(a.canonical(result).decode(),flush=True)
    return 0 if result['status'] in ('PASS','COMPLETE','GATE_EXIT_ZERO') else 1

if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as exc:
        print(a.canonical(dict(status='FAILED_NO_RETRY',stage='bootstrap_or_preflight',error=repr(exc))).decode(),file=sys.stderr,flush=True)
        raise SystemExit(1)
