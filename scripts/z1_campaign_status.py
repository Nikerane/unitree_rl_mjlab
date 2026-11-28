#!/usr/bin/env python3
"""Read-only status of the twelve original Z1 science banks; never launches work."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys

ARRAY = '48770890'
INDICES = (1, 2, 4, 5, 7, 8, 10, 11, 13, 14, 16, 17)
CASES = ('original-route-1', 'start-minus10mm', 'original-route+0', 'start-plus10mm', 'original-route+1')
POLICIES = ('native50-seed2026102301', 'extended200-seed2026102301', 'extended200-seed2026102302',
            'native50-seed2026102302', 'native50-seed2026102303', 'extended200-seed2026102303')
CAMPAIGN = '/cephhome/eunikhilr/campaigns/z1-horizon-evaluation-20261027-staged-integration002'
PYTHON = '/cephhome/eunikhilr/repos/unitree_rl_mjlab/.venv/bin/python'
MANIFEST_SHA = '251f1f2c4b8465733dcd6e22ac3acf302fd89bb2f1eca963c458a66dd806b5e6'
RELEASE_SHA = 'ab4970f492f43056df91d957541e9d8bb4e4d6edde7b1bb2394cd31e8938165c'
T = Path(__file__).resolve().parents[1] / '.superpowers/sdd/2026-10-23-z1-overnight-execution'
MAX_CAPTURE = 256 * 1024
SCHEMA = 'z1_campaign_readonly_status100_v1'
HISTORICAL_SLOT04_SHA = '871da9c4153502bbdf10c85a2f7c960f4b31811e242e2d8c9f7b4f316d73f42a'
TERMINAL = {'COMPLETED', 'FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL', 'PREEMPTED', 'BOOT_FAIL', 'DEADLINE', 'REVOKED'}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def count(value, maximum=160):
    require(type(value) is int and 0 <= value <= maximum, 'invalid typed count')
    return value


def target(index):
    require(type(index) is int and index in INDICES, 'foreign science index')
    return POLICIES[index // 3], (20261041, 2026101601)[index % 3 - 1]


def loads(body):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, 'duplicate JSON key')
            result[key] = value
        return result
    return json.loads(body, object_pairs_hook=unique)


def aliases(value):
    prefix = ARRAY + '_'
    require(value.startswith(prefix), 'foreign array identity')
    expression = value[len(prefix):]
    if expression.startswith('[') and expression.endswith(']'):
        expression = expression[1:-1].split('%', 1)[0]
    else:
        require(expression.isdigit(), 'invalid array task identity')
    result = []
    for part in expression.split(','):
        require(re.fullmatch(r'\d+(?:-\d+)?', part) is not None, 'invalid task range')
        bounds = [int(x) for x in part.split('-')]
        first, last = bounds[0], bounds[-1]
        require(0 <= first <= last < 18, 'foreign task range')
        result.extend(range(first, last + 1))
    require(len(result) == len(set(result)) and all(i in INDICES for i in result), 'duplicate/foreign science task')
    return result


def parse_scheduler(text, accounting=False):
    require(type(text) is str and len(text) <= 65536, 'bounded scheduler text required')
    rows = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        columns = line.strip().split('|')
        require(len(columns) == (9 if accounting else 5), 'scheduler column count differs')
        ids = aliases(columns[0])
        if accounting:
            raw_id, state, exit_code, start, end, elapsed, node, cpus = columns[1:]
            require(re.fullmatch(r'[1-9]\d*', raw_id) is not None, 'invalid concrete job ID')
            require(re.fullmatch(r'\d+:\d+', exit_code) is not None, 'invalid exit code')
            require(cpus.isdigit() and int(cpus) in (0, 2), 'foreign CPU allocation')
            state = state.split()[0].rstrip('+')
            row = dict(job_id=raw_id, state=state, exit_code=exit_code, start=start, end=end,
                       elapsed=elapsed, node=node, cpus=int(cpus))
            require(len(ids) == 1 or (state == 'PENDING' and raw_id == ARRAY), 'ambiguous grouped allocation')
        else:
            state, elapsed, node, reason = columns[1:]
            row = dict(state=state, elapsed=elapsed, node=node, reason=reason)
        require(re.fullmatch(r'[A-Z_]+', row['state']) is not None, 'invalid scheduler state')
        for index in ids:
            require(index not in rows, 'duplicate scheduler task')
            rows[index] = dict(row)
    return rows


def denominators(value):
    require(type(value) is dict and set(value) == {'all_first_episodes', 'contact_801', 'genuine_no_contact'}, 'missing exact denominators')
    total, contact, miss = (count(value[k]) for k in ('all_first_episodes', 'contact_801', 'genuine_no_contact'))
    require(total == 160 and contact + miss == total, 'incomplete bank denominator')
    return contact


def audit_contacts(record, index, job_id):
    require(record['slot'] == index and type(record['slot']) is int and record['array_alias'] == f'{ARRAY}_{index}', 'audit slot/alias differs')
    require(type(record['job_id']) is str and (job_id is None or record['job_id'] == job_id), 'audit concrete job differs')
    require(record['status'] == 'PASS_EXISTING_SCIENCE_DATA_AUDIT_NOT_A_SEAL', 'audit has no PASS record')
    contact = denominators(record['denominators'])
    cases = record['cases']
    require(type(cases) is list and len(cases) == 5 and [r['case_id'] for r in cases] == list(CASES), 'audit case coverage differs')
    values = []
    for row in cases:
        d = row['denominators']
        require(type(d) is dict and set(d) == {'all_first_episodes', 'contact_801', 'genuine_no_contact'}, 'audit case denominators missing')
        n, c, m = (count(d[k], 32) for k in ('all_first_episodes', 'contact_801', 'genuine_no_contact'))
        require(n == 32 and c + m == n, 'audit case population differs')
        values.append(c)
    require(sum(values) == contact, 'audit total differs from cases')
    return contact


def aggregate_contacts(record, index):
    policy, bank = target(index)
    require(record.get('schema') == 'z1_science_per_joint_metrics015_v1' and type(record.get('slot_index')) is int and record['slot_index'] == index, '015 schema/slot differs')
    require(record['policy_id'] == policy and type(record['bank']) is int and record['bank'] == bank, '015 policy/bank differs')
    require(type(record['bulk_worlds']) is int and record['bulk_worlds'] == 160, '015 bulk population incomplete')
    return denominators(record['denominators'])


def scheduler_state(index, live, accounting):
    q, a = live.get(index), accounting.get(index)
    if q and a and a['state'] in TERMINAL:
        return 'CONFLICT', a['job_id'], ['live/accounting disagree']
    if q:
        return q['state'], a.get('job_id') if a else None, [] if a else ['concrete ID not yet in accounting']
    if a:
        if a['state'] == 'COMPLETED' and (a['exit_code'] != '0:0' or a['end'] in ('Unknown', 'None', '')):
            return 'COMPLETED_UNCONFIRMED', a['job_id'], ['terminal exit/end not confirmed']
        state = a['state']
        if state == 'COMPLETED' or state in TERMINAL:
            return state, a['job_id'], []
        return state + '?', a['job_id'], ['accounting only; absent from live queue']
    return 'UNKNOWN', None, ['missing scheduler identity']


def bank_row(raw, live, accounting, scheduler_errors):
    index = raw['index']
    policy, bank = target(index)
    require(raw['policy_id'] == policy and type(raw['bank']) is int and raw['bank'] == bank, 'producer policy/bank differs')
    state, job_id, issues = scheduler_state(index, live, accounting)
    if scheduler_errors:
        state = 'SCHEDULER_UNKNOWN'
        issues.extend(scheduler_errors)
    cases = raw['cases']
    require(type(cases) is list and len(cases) == 5 and [c['case_id'] for c in cases] == list(CASES), 'producer case coverage differs')
    recorded, unknown = 0, 0
    for case in cases:
        if case.get('error'):
            unknown += 1
        elif case['episodes_count'] is not None:
            recorded += count(case['episodes_count'], 32)
            if case['report_count'] is not None:
                require(count(case['report_count'], 32) == case['episodes_count'], 'report/episode counts disagree')
    contact = None
    contact_source = None
    audit_state, metrics_state = 'missing', 'missing'
    for name, parse in [('audit', lambda v: audit_contacts(v, index, job_id)),
                        ('aggregate', lambda v: aggregate_contacts(v, index))]:
        value = raw.get(name)
        if not value:
            continue
        if value.get('error'):
            issues.append(name + ': ' + value['error'])
            if name == 'audit': audit_state = 'unavailable'
            else: metrics_state = 'unavailable'
            continue
        try:
            observed = parse(value['summary'])
            if contact is not None:
                require(contact == observed, 'audit/015 contact conflict')
            contact, contact_source = observed, name if contact_source is None else 'audit+015'
            if name == 'audit': audit_state = 'recorded PASS (not adopted)'
            else: metrics_state = 'recorded'
        except (ValueError, KeyError, TypeError) as error:
            issues.append(name + ': ' + str(error))
            contact, contact_source = None, None
            if name == 'audit': audit_state = 'invalid'
            else: metrics_state = 'invalid'
    return dict(index=index, policy_id=policy, bank=bank, state=state, job_id=job_id,
                records_observed=recorded, unknown_case_counts=unknown, expected_records=160,
                contacts_observed=contact, contact_denominator=160 if contact is not None else None,
                contact_source=contact_source, audit=audit_state, metrics015=metrics_state,
                root_evidence='unconfirmed', verified_backed_records=0, adopted_records=0,
                references=raw.get('references', {}), issues=issues)


def summarize(capture, now=None):
    require(type(capture) is dict and capture.get('schema') == SCHEMA and capture.get('array_id') == ARRAY,
            'foreign snapshot schema/array')
    require(capture.get('manifest_sha256') == MANIFEST_SHA and capture.get('release_sha256') == RELEASE_SHA,
            'unbound original release/manifest')
    query_errors = []
    parsed = []
    for name, accounting in [('squeue', False), ('sacct', True)]:
        q = capture['scheduler'][name]
        try:
            require(type(q['returncode']) is int and q['returncode'] == 0, name + ' failed')
            parsed.append(parse_scheduler(q['stdout'], accounting))
        except (ValueError, KeyError, TypeError) as error:
            query_errors.append(name + ': ' + str(error))
            parsed.append({})
    require(type(capture['slots']) is list and [r['index'] for r in capture['slots']] == list(INDICES),
            'missing/duplicate/foreign slot coverage')
    rows = []
    for raw in capture['slots']:
        try:
            rows.append(bank_row(raw, *parsed, query_errors))
        except (ValueError, KeyError, TypeError) as error:
            index = raw['index']; policy, bank = target(index)
            rows.append(dict(index=index, policy_id=policy, bank=bank, state='METADATA_INVALID', job_id=None,
                             records_observed=None, unknown_case_counts=5, expected_records=160,
                             contacts_observed=None, contact_denominator=None, root_evidence='unconfirmed',
                             verified_backed_records=0, adopted_records=0, audit='unknown', metrics015='unknown',
                             references={}, issues=[str(error)]))
    observed = dt.datetime.fromisoformat(capture['observed_utc'].replace('Z', '+00:00'))
    require(observed.tzinfo is not None, 'timezone missing')
    age = ((now or dt.datetime.now(dt.timezone.utc)) - observed).total_seconds()
    require(age >= -120, 'snapshot timestamp is in the future')
    return dict(schema=SCHEMA, array_id=ARRAY, observed_utc=capture['observed_utc'], age_seconds=max(0, round(age)),
                stale=age > 1800, mode=capture.get('mode', 'offline'), expected_science_records=1920,
                records_observed=sum(r['records_observed'] or 0 for r in rows),
                unknown_record_banks=sum(r['records_observed'] is None or r['unknown_case_counts'] > 0 for r in rows),
                verified_backed_records=0, adopted_records=0, scientific_safety_claim=False,
                scheduler_errors=query_errors, slots=rows)


# This executes only stdlib metadata reads and scheduler observations. No remote writes.
REMOTE = r'''
import datetime,hashlib,json,os,signal,stat,subprocess,sys
from pathlib import Path
class ObservationDeadline(BaseException):pass
signal.signal(signal.SIGALRM,lambda *_: (_ for _ in ()).throw(ObservationDeadline('metadata observation deadline')))
signal.alarm(95)
C=Path('/cephhome/eunikhilr/campaigns/z1-horizon-evaluation-20261027-staged-integration002')
P=C/'admission-staged-integration002/runtime-budget007/science'
SELECTED=[1,2,4,5,7,8,10,11,13,14,16,17]
def require(ok,message):
 if not ok:raise ValueError(message)
def unique(pairs):
 d={}
 for k,v in pairs:require(k not in d,'duplicate metadata key');d[k]=v
 return d
def read(path,cap):
 try:fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
 except FileNotFoundError:return None,None
 with os.fdopen(fd,'rb')as f:
  a=os.fstat(f.fileno());require(stat.S_ISREG(a.st_mode)and a.st_size<=cap,'metadata cap/type');b=f.read(cap+1);z=os.fstat(f.fileno())
 require(len(b)==a.st_size and(a.st_ino,a.st_size,a.st_mtime_ns)==(z.st_ino,z.st_size,z.st_mtime_ns),'metadata changed')
 return json.loads(b,object_pairs_hook=unique),dict(path=str(path),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
manifest,mref=read(P/'manifest.json',8*1024**2);release,rref=read(P/'release.json',65536)
require(mref['sha256']=='251f1f2c4b8465733dcd6e22ac3acf302fd89bb2f1eca963c458a66dd806b5e6','original manifest changed')
require(rref['sha256']=='ab4970f492f43056df91d957541e9d8bb4e4d6edde7b1bb2394cd31e8938165c'and release['manifest']==dict(path=str(P/'manifest.json'),sha256=mref['sha256']),'original release changed')
out=dict(schema='z1_campaign_readonly_status100_v1',array_id='48770890',manifest_sha256=mref['sha256'],release_sha256=rref['sha256'],observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),mode='live',scheduler={},slots=[])
for name,argv in [('squeue',['squeue','--array','--user=eunikhilr','-h','-o','%i|%T|%M|%N|%R']),('sacct',['sacct','--allocations','--parsable2','--noheader','--jobs','48770890','--format=JobID,JobIDRaw,State,ExitCode,Start,End,Elapsed,NodeList,AllocCPUS'])]:
 try:
  r=subprocess.run(argv,capture_output=True,text=True,timeout=30,env=dict(os.environ,TZ='UTC'));require(len(r.stdout)+len(r.stderr)<=65536,'scheduler output cap');out['scheduler'][name]=dict(returncode=r.returncode,stdout=r.stdout,stderr=r.stderr[:1000])
  if name=='squeue' and r.returncode==0:
   out['scheduler'][name]['unfiltered_stdout_sha256']=hashlib.sha256(r.stdout.encode()).hexdigest()
   out['scheduler'][name]['stdout']=''.join(line+'\n' for line in r.stdout.splitlines() if line.split('|',1)[0].strip()=='48770890' or line.split('|',1)[0].strip().startswith('48770890_'))
 except Exception as e:out['scheduler'][name]=dict(returncode=None,stdout='',stderr=type(e).__name__+': '+str(e)[:500])
for i in SELECTED:
 slot=manifest['slots'][i];intent=slot['intent'];raw=Path(intent['output_root']);row=dict(index=i,policy_id=intent['policy']['policy_id'],bank=intent['evaluation_seed'],cases=[],references={})
 for case in intent['cases']:
  result=dict(case_id=case,episodes_count=None,report_count=None,error=None)
  try:
   e,er=read(raw/case/'episodes.json',4*1024**2);r,rr=read(raw/case/'report.json',1024**2)
   if e is not None:require(type(e)is list and all(type(x)is dict for x in e),'episode metadata list');result['episodes_count']=len(e)
   if r is not None:result['report_count']=r.get('selection_count')
  except Exception as e:result['error']=type(e).__name__+': '+str(e)[:200]
  row['cases'].append(result)
 for kind,path,cap in [('audit',C/f'science-audits{14 if i in(1,2)else 19:03d}'/f'slot-{i}'/'audit001/root-audit-result.json',65536),('aggregate',C/'science-metrics015'/f'slot-{i}'/'derived001/aggregate.json',1024**2)]:
  try:
   v,ref=read(path,cap)
   if v is None:row[kind]=None;continue
   row['references'][kind]=ref
   if kind=='audit':summary={k:v.get(k)for k in ['slot','array_alias','job_id','status','denominators']};summary['cases']=[dict(case_id=x['case_id'],denominators=x['denominators'])for x in v.get('cases',[])]
   else:summary=dict(schema=v.get('schema'),slot_index=v.get('slot_index'),policy_id=v.get('policy',{}).get('policy_id'),bank=v.get('bank'),denominators=v.get('denominators'),bulk_worlds=v.get('bulk',{}).get('worlds'))
   row[kind]=dict(summary=summary)
  except Exception as e:row[kind]=dict(error=type(e).__name__+': '+str(e)[:200])
 out['slots'].append(row)
body=json.dumps(out,sort_keys=True,separators=(',',':'),allow_nan=False)
require(len(body.encode())<=262144,'compact snapshot cap exceeded');print(body)
'''


def root_evidence(result, root=T):
    """Read existing root confirmations; never turn a raw/audit PASS into adoption."""
    def read(path):
        require(not path.is_symlink() and path.stat().st_size <= 2 * 1024**2, 'bounded root record required')
        body = path.read_bytes()
        return loads(body), dict(path=str(path), sha256=hashlib.sha256(body).hexdigest())
    try:
        state, reference = read(root / 'operational-state.json')
        first = state.get('evaluation_first_policy_scientific_results014', {})
        require(first.get('status') == 'INDEPENDENTLY_VERIFIED_AND_BACKED_320_OF_1920'
                and type(first.get('verified_records')) is int and first['verified_records'] == 320
                and type(first.get('total_required_records')) is int and first['total_required_records'] == 1920,
                'first-policy root confirmation unavailable')
        for row in result['slots']:
            if row['index'] in (1, 2):
                row.update(root_evidence='VERIFIED/BACKED', verified_backed_records=160)
                row['references']['root_confirmation'] = reference
    except (OSError, ValueError, KeyError, TypeError) as error:
        result.setdefault('root_record_notes', []).append(str(error))
    for row in result['slots']:
        index = row['index']
        if index in (1, 2):
            continue
        path = root / f'evaluation-science-slot{index:02d}-result-preservation019/ROOT-SLOT{index:02d}-ADOPTION019.json'
        if index in (8, 10, 11, 13, 14, 16, 17) and not os.path.lexists(path):
            path = root / f'evaluation-terminal-control-root-recipe128/ROOT-SLOT{index:02d}-ADOPTION019.json'
        if not path.exists():
            continue
        try:
            value, reference = read(path)
            historical = (index == 4 and 'schema' not in value and reference['sha256'] == HISTORICAL_SLOT04_SHA)
            if historical:
                require(type(value.get('generated_metrics_worlds')) is int and value['generated_metrics_worlds'] == 160,
                        'historical slot4 derived population differs')
                for role in ('independent_backup', 'independent_review', 'complete_result_metadata_preservation'):
                    proof = value.get(role)
                    require(type(proof) is dict and type(proof.get('path')) is str
                            and re.fullmatch('[0-9a-f]{64}', str(proof.get('sha256', ''))) is not None,
                            'historical slot4 backup/review reference differs')
            require((value.get('schema') == 'z1_actual_science_bank_root_adoption019_v1' or historical)
                    and value.get('status') == 'INDEPENDENTLY_VERIFIED_BACKED_AND_ROOT_ADOPTED_160_ORIGINAL_SCIENCE_RECORDS'
                    and type(value.get('slot')) is int and value['slot'] == index
                    and value.get('policy_id') == row['policy_id'] and type(value.get('bank')) is int
                    and value['bank'] == row['bank'] and value.get('array_alias') == f'{ARRAY}_{index}'
                    and (row['job_id'] is None or value.get('job_id') == row['job_id'])
                    and type(value.get('verified_records')) is int and value['verified_records'] == 160,
                    'root adoption identity/count differs')
            denominators(value['denominators'])
            row.update(root_evidence='ADOPTED', verified_backed_records=160, adopted_records=160)
            row['references']['root_confirmation'] = reference
        except (OSError, ValueError, KeyError, TypeError) as error:
            row['issues'].append('root record: ' + str(error))
    result['verified_backed_records'] = sum(r['verified_backed_records'] for r in result['slots'])
    result['adopted_records'] = sum(r['adopted_records'] for r in result['slots'])
    return result


def saved_root_evidence(result, capture):
    """Offline snapshots retain their captured root evidence; never mix in today's."""
    saved = capture.get('local_root_evidence', [])
    require(type(saved) is list and len(saved) <= 12, 'invalid saved root evidence')
    seen = set()
    for evidence in saved:
        index = evidence['index']
        require(type(index) is int and index in INDICES and index not in seen, 'duplicate/foreign saved root evidence')
        seen.add(index)
        verified, adopted = evidence['verified_backed_records'], evidence['adopted_records']
        require(type(verified) is int and verified == 160 and type(adopted) is int and adopted in (0, 160), 'saved confirmation count differs')
        require(evidence['root_evidence'] == ('ADOPTED' if adopted else 'VERIFIED/BACKED'), 'saved confirmation stage differs')
        row = next(r for r in result['slots'] if r['index'] == index)
        row.update(root_evidence=evidence['root_evidence'], verified_backed_records=verified, adopted_records=adopted)
        row['references']['root_confirmation'] = evidence['reference']
    result['verified_backed_records'] = sum(r['verified_backed_records'] for r in result['slots'])
    result['adopted_records'] = sum(r['adopted_records'] for r in result['slots'])
    if not saved:
        result['root_record_notes'] = ['No captured root confirmations in this offline snapshot.']
    return result


def render(result):
    freshness = 'STALE' if result['stale'] else 'captured'
    lines = [f"{result['mode'].upper()} {freshness} {result['observed_utc']}  array {ARRAY}",
             'slot policy          bank       state                    records   contacts  root evidence']
    for row in result['slots']:
        policy = row['policy_id'].split('-seed')[0] + ' s' + row['policy_id'][-2:]
        records = '?' if row['records_observed'] is None else str(row['records_observed']) + ('+?' if row['unknown_case_counts'] else '')
        contacts = '?' if row['contacts_observed'] is None else str(row['contacts_observed']) + '/160'
        lines.append(f"{row['index']:>4} {policy:<15} {row['bank']:<10} {row['state']:<24} {records+'/160':>9} {contacts:>9}  {row['root_evidence']}")
    lines.append(f"Saved records: {result['records_observed']}/1920" + (' (some counts unknown)' if result['unknown_record_banks'] else '')
                 + f"; root verified/backed: {result['verified_backed_records']}/1920; explicit adoption records: {result['adopted_records']}/1920.")
    lines.append('Contacts are observed counts, not safety passes; ? is unknown. Own32 qualifications are excluded.')
    issues = [(r['index'], issue) for r in result['slots'] for issue in r['issues']]
    if issues:
        lines.append('Notes: ' + '; '.join(f'{i}: {s}' for i, s in issues[:8]) + ('; ...' if len(issues) > 8 else ''))
    return '\n'.join(lines)


def collect():
    argv = ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', 'vega', PYTHON, '-B', '-I', '-S', '-']
    process = subprocess.run(argv, input=REMOTE.encode(), capture_output=True, timeout=110)
    require(len(process.stdout) <= MAX_CAPTURE and len(process.stderr) <= 65536, 'SSH capture exceeded compact bounds')
    require(process.returncode == 0, 'SSH/remote unknown: ' + process.stderr.decode('utf-8', 'replace')[:1000])
    value = loads(process.stdout)
    value['mode'] = 'live'
    return value


def read_snapshot(path):
    """Reject special files before any read, including FIFOs without a writer."""
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    try:
        before = os.fstat(fd)
        require(stat.S_ISREG(before.st_mode) and before.st_size <= MAX_CAPTURE,
                'bounded regular snapshot required')
        with os.fdopen(fd, 'rb', closefd=False) as stream:
            body = stream.read(MAX_CAPTURE + 1)
        after = os.fstat(fd)
        fields = ('st_dev', 'st_ino', 'st_mode', 'st_nlink', 'st_uid', 'st_gid',
                  'st_size', 'st_mtime_ns', 'st_ctime_ns')
        require(len(body) == before.st_size and len(body) <= MAX_CAPTURE
                and all(getattr(before, k) == getattr(after, k) for k in fields),
                'snapshot descriptor/content changed while reading')
        return body
    finally:
        os.close(fd)


def save_snapshot(path, body):
    require(type(body) is bytes and len(body) <= MAX_CAPTURE, 'snapshot size exceeded')
    path = Path(path).absolute()
    require(path.parent == path.parent.resolve() and not any(p.is_symlink() for p in path.parents), 'real local snapshot parent required')
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'wb') as stream:
        stream.write(body); stream.flush(); os.fsync(stream.fileno())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', action='store_true', help='compact machine-readable status')
    parser.add_argument('--snapshot', type=Path, help='read an offline captured snapshot; no SSH')
    parser.add_argument('--save', type=Path, help='explicitly save a fresh local snapshot; never overwrite')
    args = parser.parse_args(argv)
    try:
        if args.snapshot:
            capture = loads(read_snapshot(args.snapshot)); capture['mode'] = 'offline'
        else:
            capture = collect()
        result = summarize(capture)
        if args.snapshot:
            result = saved_root_evidence(result, capture)
        else:
            result = root_evidence(result)
            capture['local_root_evidence'] = [dict(index=r['index'], root_evidence=r['root_evidence'],
                verified_backed_records=r['verified_backed_records'], adopted_records=r['adopted_records'],
                reference=r['references']['root_confirmation']) for r in result['slots'] if r['verified_backed_records']]
        if args.save:
            save_snapshot(args.save, (json.dumps(capture, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode())
        print(json.dumps(result, sort_keys=True, separators=(',', ':'), allow_nan=False) if args.json else render(result))
        return 0
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        value = dict(schema=SCHEMA, mode='offline' if args.snapshot else 'live', status='SSH_OR_METADATA_UNKNOWN',
                     error=str(error)[:1500], expected_science_records=1920, scientific_safety_claim=False)
        print(json.dumps(value, sort_keys=True) if args.json else 'UNKNOWN: ' + value['error'])
        return 2


if __name__ == '__main__':
    sys.exit(main())
