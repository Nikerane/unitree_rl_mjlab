"""Explicit fresh qualification or one finite recovery slot. Never submits jobs."""
import argparse
import resource
import signal
import sys
from . import operations as o,worker
from .files import canonical,need


def main(argv=None,*,release=None,grant=None):
    need(release is not None and grant is not None,'verified bootstrap required')
    need(sys.executable==o.PYTHON and sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode,'qualified isolated interpreter required')
    for stream in(sys.stdout,sys.stderr):
        if hasattr(stream,'reconfigure'):stream.reconfigure(line_buffering=True,write_through=True)
    signal.pthread_sigmask(signal.SIG_UNBLOCK,{signal.SIGTERM,signal.SIGINT,signal.SIGALRM})
    resource.setrlimit(resource.RLIMIT_FSIZE,(128*1024**2,128*1024**2))
    parser=argparse.ArgumentParser(description=__doc__);commands=parser.add_subparsers(dest='command',required=True)
    commands.add_parser('qualify');slot=commands.add_parser('slot');slot.add_argument('--slot',type=int,required=True)
    child=commands.add_parser('child');child.add_argument('--intent',required=True);child.add_argument('--intent-sha',required=True)
    args=parser.parse_args(argv)
    if args.command=='child':result=worker.execute_child(args.intent,args.intent_sha)
    else:result=worker.supervise(release,grant,slot=None if args.command=='qualify'else args.slot)
    print(canonical({k:result[k]for k in('schema','status','error','slot','index')if k in result}).decode(),flush=True)
    return 0 if result.get('status')in('PASS_FRESH_Q3','COMPLETE_MIXED_PRODUCERS','COMPLETE','GATE_EXIT_ZERO')else 1


if __name__=='__main__':raise SystemExit('ADMISSION_REFUSED: verified frozen bootstrap required')
