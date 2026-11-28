"""Read-only provenance for a completed case inside an unfinished allocation.

A completed-case envelope is deliberately not a slot final or a claim that a
Slurm job succeeded. All authority and scientific receipts remain the R3 ones.
"""
from datetime import datetime, timezone
import math
from pathlib import Path
import re
import subprocess
import time
import uuid
from . import release as a
from .files import canonical, digest, need, read_json, reference, verify_ref

SACCT='/usr/bin/sacct'
SACCT_VERSION='slurm 25.05.8-BullSequana.1.1'
FIELDS = ('JobIDRaw','State','ExitCode','Start','End','TimeLimitRaw','AllocCPUS','AllocTRES','NodeList')


def read_snapshot(job):
    need(type(job)is str and re.fullmatch('[1-9][0-9]*',job),'actual Slurm job required')
    argv=['/usr/bin/env','TZ=UTC',SACCT,'-X','-n','-P','-j',job,'--format='+','.join(FIELDS)]
    version=subprocess.run([SACCT,'--version'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=5,check=False)
    need(version.returncode==0 and len(version.stdout)<=128 and len(version.stderr)<=4096 and version.stdout.decode().strip()==SACCT_VERSION,'qualified sacct version unavailable')
    result=subprocess.run(argv,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=30,check=False)
    need(result.returncode==0 and len(result.stdout)<=16384 and len(result.stderr)<=16384,'bounded sacct snapshot failed')
    return dict(schema='z1_actual_slurm_snapshot026',version=SACCT_VERSION,argv=argv,stdout=result.stdout.decode('utf-8'),
                stderr=result.stderr.decode('utf-8'),observed_epoch=time.time())


def utc_epoch(value):
    need(type(value)is str,'UTC Slurm datetime required')
    return int(datetime.strptime(value,'%Y-%m-%dT%H:%M:%S').replace(tzinfo=timezone.utc).timestamp())


def validate_snapshot(snapshot,job,*,terminal=False):
    need(type(snapshot)is dict and set(snapshot)=={'schema','version','argv','stdout','stderr','observed_epoch'},'closed raw Slurm snapshot required')
    need(snapshot['schema']=='z1_actual_slurm_snapshot026' and snapshot['version']==SACCT_VERSION and snapshot['argv']==['/usr/bin/env','TZ=UTC',SACCT,'-X','-n','-P','-j',job,'--format='+','.join(FIELDS)],'actual UTC sacct command differs')
    need(type(snapshot['observed_epoch'])in(int,float) and math.isfinite(snapshot['observed_epoch']),'snapshot clock differs')
    need(type(snapshot['stdout'])is str and len(snapshot['stdout'])<=16384 and type(snapshot['stderr'])is str and len(snapshot['stderr'])<=16384,'snapshot size differs')
    lines=[x for x in snapshot['stdout'].splitlines() if x.strip()]
    need(len(lines)==1,'one actual allocation row required')
    values=lines[0].split('|');values=values[:-1] if values[-1]=='' else values
    need(len(values)==len(FIELDS),'actual allocation columns differ')
    row=dict(zip(FIELDS,values));need(row['JobIDRaw']==job,'snapshot job differs')
    need(row['State'] in (('COMPLETED',) if terminal else ('RUNNING','COMPLETED')) and row['ExitCode']=='0:0','allocation not running or successfully completed')
    need(row['TimeLimitRaw']=='540' and row['AllocCPUS']=='4' and re.fullmatch('gn[0-9]+',row['NodeList']),'training allocation resources differ')
    tres=dict(v.split('=',1) for v in row['AllocTRES'].split(',') if '=' in v)
    need(tres.get('cpu')=='4' and tres.get('mem') in ('32G','32768M') and tres.get('gres/gpu')=='1','actual training TRES differs')
    start=utc_epoch(row['Start']);scheduled=start+540*60
    need(start<=snapshot['observed_epoch'],'allocation begins after observation')
    if row['State']=='RUNNING':need(row['End']=='Unknown','running accounting end must remain Unknown')
    else:need(start<=utc_epoch(row['End'])<=min(scheduled,snapshot['observed_epoch']),'actual completed finish differs')
    return dict(row=row,start_epoch=start,scheduled_end_epoch=scheduled,observed_epoch=snapshot['observed_epoch'])


def completed_case_context(recovery,grant,index,claim_ref,claim,terminal,snapshot,operations):
    """Validate the real exclusive claim before reusing the R3 receipt verifier."""
    slot=recovery['cells'][index]['slot'];path=a.RECOVERY_ROOT+f'/claims/slot-{slot}.json'
    verify_ref(claim_ref,expected_path=path)
    need(canonical(read_json(path))==canonical(claim),'exclusive slot claim changed')
    need(set(claim)=={'schema','release_sha256','grant_sha256','parent','allocation','issued_epoch','nonce'}
         and claim['schema']=='z1_recovery_slot_claim024' and claim['release_sha256']==digest(recovery)
         and claim['grant_sha256']==digest(grant),'exclusive slot claim identity differs')
    parent=claim['parent'];allocation=claim['allocation']
    need(type(parent)is dict and set(parent)=={'pid','startticks','argv'} and type(parent['pid'])is int and parent['pid']>1
         and type(parent['startticks'])is str and parent['startticks'].isdigit() and parent['argv']==operations.parent_command(slot),'actual slot parent identity differs')
    need(type(allocation)is dict and set(allocation)=={'slurm_job_id','gpu_uuid','cuda_visible_devices','hostname'}
         and re.fullmatch('[1-9][0-9]*',allocation['slurm_job_id'])
         and re.fullmatch('(?:[0-9]+|GPU-[0-9a-fA-F-]+)',allocation['cuda_visible_devices']),'actual allocation identity differs')
    uuid.UUID(allocation['gpu_uuid'].removeprefix('GPU-'))
    need(type(claim['nonce'])is str and uuid.UUID(hex=claim['nonce']).hex==claim['nonce'],'exclusive slot nonce differs')
    clock=validate_snapshot(snapshot,allocation['slurm_job_id'])
    need(clock['row']['NodeList']==allocation['hostname'],'actual Slurm node differs')
    issue=claim['issued_epoch'];finish=terminal['finished_epoch']
    need(all(type(v)in(int,float) and math.isfinite(v) for v in (issue,finish))
         and grant['issued_epoch']<=issue<=finish<grant['expires_epoch']
         and clock['start_epoch']<=issue<=finish<=min(clock['scheduled_end_epoch'],clock['observed_epoch']), 'case original allocation clock differs')
    if clock['row']['State']=='COMPLETED':need(finish<=utc_epoch(clock['row']['End']),'case finishes after actual job')
    return dict(parent=parent,allocation=allocation,started_epoch=issue,finished_epoch=finish,
                claim_ref=claim_ref,slurm_end_epoch=clock['scheduled_end_epoch'])


def fresh_case_proof(recovery,grant,index,worker,compiler,*,snapshot_reader=read_snapshot,snapshot=None):
    c=recovery['cells'][index];slot=c['slot']
    terminal_path=Path(c['output'])/'supervisor-terminal.json'
    terminal_ref=reference(terminal_path)
    terminal=read_json(terminal_ref['path'])
    need(terminal.get('status')=='PASS' and type(terminal.get('index'))is int and terminal['index']==index,'actual durable case PASS/index required')
    verify_ref(terminal_ref)
    ref=reference(a.RECOVERY_ROOT+f'/claims/slot-{slot}.json');claim=read_json(ref['path'])
    if snapshot is None:snapshot=snapshot_reader(claim['allocation']['slurm_job_id'])
    context=completed_case_context(recovery,grant,index,ref,claim,terminal,snapshot,worker.o)
    # Unchanged R3 validation authenticates the durable terminal commit, exact
    # schema/PASS/index/intent digest, case nonce, child records, GPU and compiler.
    # The explicit exclusive slot-claim check above covers its separate gap.
    worker.validate_case_receipts(recovery,grant,index,slot,None,context,compiler)
    verify_ref(terminal_ref)
    return dict(schema='z1_completed_case_proof026',kind='ACTUAL_CLOSED_CASE_NOT_SLOT_FINAL',index=index,
                slot_claim=ref,case_terminal=terminal_ref,completed_case_envelope=context,slurm_snapshot=snapshot)


def verify_original_ownership025(x):
    need(x.get('schema')=='z1_evaluation_ownership_transfer025' and x.get('owner')=='root'
         and x.get('status')=='OLD_UNSTARTED_DAG_CANCELLED_ZERO_CLAIMS'
         and x.get('old_root')==a.PARENT_ROOT and x.get('new_root')==a.PARENT_ROOT+'/stream025'
         and x.get('full_case_count')==60 and x.get('full_nominal_starts')==1920
         and x.get('old_artifacts_retained')is True and x.get('training_unchanged')is True
         and all(type(x.get(k))is int and x[k]==0 for k in ('old_claim_count','old_output_count','old_private_count')),'exclusive ownership transfer differs')
    jobs=x.get('old_job_ids');need(type(jobs)is list and len(jobs)==4 and len(set(jobs))==4,'old four-job scope differs')
    rows=[line.split('|') for line in x.get('sacct','').splitlines() if line]
    need(len(rows)==4 and {r[0]for r in rows}==set(jobs),'actual cancellation rows differ')
    for row in rows:
        need(len(row)==7 and row[1].startswith('CANCELLED') and row[2]=='0:0' and row[3]=='None'
             and row[5]=='0' and row[6]=='None assigned','old allocation was started or remains live')
    captures=x.get('cancellation_snapshots')
    need(type(captures)is list and len(captures)==4 and {c.get('job_id')for c in captures}==set(jobs),'actual cancellation capture scope differs')
    for capture in captures:
        raw=capture.get('scontrol');need(type(raw)is str and len(raw)<=16384,'bounded cancellation capture required')
        fields=dict(item.split('=',1) for item in raw.split() if '=' in item)
        need(fields.get('JobId')==capture['job_id'] and fields.get('JobState')=='CANCELLED'
             and fields.get('AllocTRES')=='(null)' and fields.get('NodeList')in ('','(null)')
             and fields.get('Requeue')=='0' and fields.get('Restarts')=='0'
             and fields.get('RunTime')=='00:00:00','old job allocated, retried or live')
    return x


def verify_ownership(release):
    """Authenticate terminal025 evidence and preserve its nested024 transfer."""
    ref=release['ownership_ref'];verify_ref(ref,expected_path=a.ROOT+'/ownership-transfer.json')
    x=read_json(ref['path']);old=a.PARENT_ROOT+'/stream025'
    need(x.get('schema')=='z1_evaluation_ownership_transfer026' and x.get('owner')=='root'
         and x.get('status')=='FAILED025_TERMINAL_ZERO_SCIENTIFIC_STARTS'
         and x.get('parent_root')==a.PARENT_ROOT and x.get('old_root')==old and x.get('new_root')==a.ROOT
         and x.get('full_case_count')==60 and x.get('full_nominal_starts')==1920
         and x.get('old_artifacts_retained')is True and x.get('training_unchanged')is True
         and x.get('old_binding_count')==10
         and all(type(x.get(k))is int and x[k]==0 for k in ('old_claim_count','old_intent_count','old_output_count','old_private_count','scientific_starts_consumed')),
         'terminal025 zero-start ownership differs')
    jobs=x.get('old_job_ids');need(type(jobs)is list and len(jobs)==7 and len(set(jobs))==7,'actual seven025 jobs required')
    rows=[line.split('|')for line in x.get('sacct','').splitlines()if line]
    need(len(rows)==7 and {r[0]for r in rows}==set(jobs),'terminal025 accounting rows differ')
    by_job={}
    for row in rows:
        need(len(row)==7 and row[1].split()[0]in ('COMPLETED','FAILED','CANCELLED'),'old025 allocation remains nonterminal')
        need(row[2]in ('0:0','1:0'),'old025 actual exit differs')
        if row[3]=='None':need(row[5]=='0' and row[6]=='None assigned','unstarted025 allocation metadata differs')
        else:need(row[5]=='2' and re.fullmatch('cn[0-9]{4}',row[6]),'old025 CPU allocation differs')
        by_job[row[0]]=row
    captures=x.get('old_job_snapshots')
    need(type(captures)is list and len(captures)==7 and {c.get('job_id')for c in captures}==set(jobs),'terminal025 capture scope differs')
    for capture in captures:
        raw=capture.get('scontrol');need(type(raw)is str and len(raw)<=16384,'bounded025 capture required')
        fields=dict(item.split('=',1)for item in raw.split()if '='in item);row=by_job[capture['job_id']]
        need(fields.get('JobId')==capture['job_id'] and fields.get('JobState')==row[1].split()[0]
             and fields.get('Requeue')=='0' and fields.get('Restarts')=='0'
             and fields.get('Command','').startswith(old+'/package/z1_thirty_streaming_evaluation025/'),
             'actual terminal025 job identity differs')
        if row[3]=='None':need(fields.get('AllocTRES')=='(null)' and fields.get('NodeList')in ('','(null)'),'old025 unallocated capture differs')
        else:need(fields.get('NodeList')==row[6],'old025 actual node differs')
    refs=dict(old_release_ref=old+'/release.json',old_grant_ref=old+'/grant.json',
        old_final_closure_ref=old+'/closure.json',old_preliminary_closure_ref=old+'/preliminary-closure.json',
        original_ownership_ref=old+'/ownership-transfer.json')
    values={}
    for key,path in refs.items():
        verify_ref(x.get(key),expected_path=path);values[key]=read_json(path)
    previous=values['old_release_ref'];grant=values['old_grant_ref']
    need(previous.get('schema')=='z1_thirty_streaming_evaluation_release025' and previous.get('root')==old
         and previous.get('scope')=='evaluation60_bank32' and previous.get('case_count')==60
         and canonical(previous.get('ownership_ref'))==canonical(x['original_ownership_ref']), 'retained025 release lineage differs')
    need(grant.get('schema')=='z1_thirty_streaming_evaluation_grant025' and grant.get('owner')=='root'
         and grant.get('scope')=='evaluation60_bank32' and grant.get('release_sha256')==digest(previous),'retained025 grant differs')
    for key,phase in (('old_final_closure_ref','final'),('old_preliminary_closure_ref','early')):
        closure=values[key];outcomes=closure.get('outcomes')
        need(closure.get('schema')=='z1_thirty_evaluation_closure023' and closure.get('status')=='INCOMPLETE_NO_RETRY'
             and closure.get('phase')==phase and closure.get('release_sha256')==digest(previous)
             and closure.get('grant_sha256')==digest(grant) and closure.get('case_count')==60
             and closure.get('nominal_bank_starts')==1920 and closure.get('passed_cases')==0
             and closure.get('passed_nominal_starts')==0 and closure.get('full30_verified')is False
             and type(outcomes)is list and len(outcomes)==60 and {r.get('index')for r in outcomes}==set(range(60))
             and all(r.get('claim_consumed')is False and r.get('file_audit')is None for r in outcomes),
             'retained025 zero-consumption closure differs')
    verify_original_ownership025(values['original_ownership_ref'])
    return x
