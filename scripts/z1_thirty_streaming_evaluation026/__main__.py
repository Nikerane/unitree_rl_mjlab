"""Finite entrypoints only. Scheduling belongs solely to the root issuer."""
import argparse
import os
from pathlib import Path
import resource
import signal
import socket
import sys
import time
from . import operations as op, release as a
from .files import canonical, need, read_json, write_once


def main(argv=None, *, release=None, grant=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command',required=True)
    binder=commands.add_parser('binder');binder.add_argument('--phase',choices=('early','late'),required=True)
    parent = commands.add_parser('case'); parent.add_argument('--index',type=int,required=True)
    child = commands.add_parser('child'); child.add_argument('--intent',required=True);child.add_argument('--intent-sha',required=True)
    closure=commands.add_parser('closure');closure.add_argument('--phase',choices=('early','final'),required=True)
    args = parser.parse_args(argv)
    need(release is not None and grant is not None,'verified bootstrap required')
    need(sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode and sys.executable == op.PYTHON,
         'qualified isolated interpreter required')
    signal.pthread_sigmask(signal.SIG_UNBLOCK,{signal.SIGTERM,signal.SIGINT,signal.SIGALRM})
    resource.setrlimit(resource.RLIMIT_FSIZE,(a.LIMITS['raw_bytes'],a.LIMITS['raw_bytes']))
    if args.command == 'case':
        result = op.supervise_case(release,grant,args.index,quota_free=op.actual_quota_free)
    elif args.command == 'child':
        result = op.execute_child(args.intent,args.intent_sha)
    else:
        # Binder and closure cannot run science, and have bounded preflight time.
        a.validate_cpu_allocation(os.environ,socket.gethostname().split('.')[0],os.sched_getaffinity(0))
        expected = [op.PYTHON,'-B','-I','-S',release['package_root']+'/bootstrap.py',args.command,'--phase',args.phase]
        need(op.process_argv(os.getpid()) == expected,'file-only entrypoint exact argv differs')
        def timeout(signum,frame):raise TimeoutError('file-only stage deadline')
        old = signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,a.LIMITS['file_only_seconds'])
        try:
            if args.command == 'binder':
                result = op.bind_completed(release,grant,phase=args.phase,now=time.time(),quota_free=op.actual_quota_free)
            else:
                result = op.close_scope(release,grant,phase=args.phase)
                op.write_closure(release,result,quota_free=op.actual_quota_free,phase=args.phase)
        finally:signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,old)
    # Never print raw reports/seals into scheduler logs.
    print(canonical({key:result[key] for key in ('schema','status','index','error') if key in result}).decode(),flush=True)
    return 0 if result.get('status') in ('PASS','RAW_REVIEW_REQUIRED','COMPLETE_FILE_AUDIT_ONLY') or args.command == 'binder' else 1


if __name__ == '__main__':
    raise SystemExit('ADMISSION_REFUSED: invoke the verified frozen bootstrap')
