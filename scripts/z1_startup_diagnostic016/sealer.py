"""File-only software completeness/parity audit; never a physical safety seal."""
import hashlib
import json
import os
from pathlib import Path
import stat

from .trace_contract import (need, validate_trace, validate_common, validate_common_parity,
                             maximum_serialized_bytes, strict_velocity_summary)
from .runtime import digest


def read_json(path, cap):
    path=Path(path)
    need(not any(p.is_symlink() for p in (path,*path.parents)), 'audit symlink forbidden')
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,'rb') as stream:
        before=os.fstat(stream.fileno())
        need(stat.S_ISREG(before.st_mode) and before.st_size<=cap,'bounded regular JSON required')
        body=stream.read(cap+1)
        after=os.fstat(stream.fileno())
    need(before.st_size==len(body)<=cap and before.st_mtime_ns==after.st_mtime_ns
         and before.st_size==after.st_size, 'audit file changed/oversized')
    def reject_constant(value):
        raise ValueError('nonfinite JSON')
    def unique_pairs(items):
        result={}
        for key,value in items:
            need(key not in result,'duplicate JSON key')
            result[key]=value
        return result
    return json.loads(body,parse_constant=reject_constant,object_pairs_hook=unique_pairs),body


def seal_case(directory):
    directory=Path(directory)
    record,_=read_json(directory/'case-result.json',1024**2)
    fields={'schema','status','case_id','dense','policy','bank','seed','counts',
            'manifest_sha256','reason','censored','artifacts','scientific_qualification'}
    need(type(record) is dict and set(record)==fields and record['schema']=='z1_startup_case013'
         and record['status']=='COMPUTATION_COMPLETE_REVIEW_REQUIRED','case result fields/status differ')
    need(type(record['dense']) is bool and record['seed']==2026103001,'case mode/seed differs')
    expected={'reset','common','trace'} if record['dense'] else {'reset','common'}
    need(set(record['artifacts'])==expected,'case artifact set differs')
    values={}
    for name,ref in record['artifacts'].items():
        need(type(ref) is dict and set(ref)=={'path','sha256','size'},'artifact reference fields differ')
        need(Path(ref['path'])==directory/(name+'.json'),'artifact path escapes own case')
        cap={'reset':2*1024**2,'common':8*1024**2,'trace':128*1024**2}[name]
        value,body=read_json(ref['path'],cap)
        need(type(ref['size']) is int and len(body)==ref['size']
             and hashlib.sha256(body).hexdigest()==ref['sha256'],'artifact SHA/size differs')
        values[name]=value
    common=values['common']
    validate_common(common)
    reset=values['reset']
    need(type(reset) is dict and set(reset)=={'state','bank','rng_start','rng_final','producer'},'reset evidence fields differ')
    need(digest(reset['state'])==common['reset_physical_hash']
         and digest(reset['rng_start'])==common['starting_rng']
         and digest(reset['rng_final'])==common['final_rng'],'reset/RNG provenance join differs')
    need(record['bank']['sha256']==common['bank_hash'],'bank provenance differs')
    n=common['ending_state']['sample'];p=len(common['policy_boundaries']);c=record['counts']
    expected_counts=dict(science_first_starts=32,policy_calls=p,vector_integrations=n,
                         world_integrations=32*n,pd_updates=(n+7)//8,
                         constructor_world_contexts=32,explicit_reset_world_contexts=32,
                         native_autoreset_world_contexts=sum(common['ending_state']['flags']['reset']),
                         extra_forward_calls=0)
    need(c==expected_counts and all(type(x) is int for x in c.values()),'case accounting differs')
    native=any(common['ending_state']['flags']['reset'])
    need(record['reason']==('native' if native else 'horizon')
         and record['censored'] is (n<800),'case termination/censoring differs')
    if not native:
        need(n==800,'non-native short trace')
    if record['dense']:
        validate_trace(values['trace'])
        need(values['trace']['common']==common and values['trace']['reset']['state']==reset['state'],
             'dense/common/reset join differs')
        need(len(json.dumps(values['trace'],sort_keys=True,separators=(',',':')).encode())
             <=maximum_serialized_bytes(),'static trace bound violated')
    return record,values


def seal_pair(off_directory,on_directory):
    off,off_data=seal_case(off_directory)
    on,on_data=seal_case(on_directory)
    need(off['dense'] is False and on['dense'] is True,'pair direction differs')
    need((off['case_id'],on['case_id']) in (('good-off','good-on'),('failed-off','failed-on')),
         'pair case identities differ')
    for key in ('policy','bank','seed','manifest_sha256','counts','reason','censored'):
        need(off[key]==on[key],'paired identity/accounting differs: '+key)
    validate_common_parity(off_data['common'],on_data['common'])
    need(off_data['reset']==on_data['reset'],'exact reset/noise/RNG producer parity failed')
    return dict(schema='z1_startup_pair_audit013',status='PARITY_PASS',
                cases=[off['case_id'],on['case_id']],observed_physics_samples=off_data['common']['ending_state']['sample'],
                startup_velocity_from_reset=strict_velocity_summary(
                    [row['channels'] for row in on_data['trace']['physics']]),
                velocity_contract=dict(limit_rad_s=3.1415,comparison='strict abs(qvel)>limit',
                                       joints=['J1','J2','J3','J4','J5','J6'],clock='from reset, sample1=0.00025s'),
                physical_scientific_qualification='NOT_ESTABLISHED_BY_FILE_AUDIT',
                interpretation='Exact paired common data; dense channels validated only where recorded')
