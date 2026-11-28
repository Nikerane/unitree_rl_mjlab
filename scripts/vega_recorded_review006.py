"""Deterministic recorded-data audits. No policy deserialization or target imports.

The unchanged86 sealer supplies numeric, classification and literal-window
primitives. Science uses those primitives against each ORIGINAL case tree.
No reports, paths or producer data are rewritten to imitate an own32 run.
"""
from __future__ import annotations
import hashlib
import math
import os
from pathlib import Path
import stat
import sys
import time
import types
from journal import decode, encoded, read_file

SEALER_SHA='86c98160bd9bda67ca54d4600a73c1280ee38917304e200ee0b348e6cf1c29e0'
SUPERVISOR_SHA='565bb43027d8c9a98505603985d7a95b8f54c093c51e6cbcb2ba947f1507c4fd'
RAW_JSON_CAP=8388608
MANIFEST_CAP=8388608
CASES=('original-route-1','start-minus10mm','original-route+0','start-plus10mm','original-route+1')
ROUTES=dict(zip(CASES,(-1,0,0,0,1)))
OFFSETS=dict(zip(CASES,(-.02,-.01,0.,.01,.02)))
BANKS=(20261041,2026101601)
DT=.00025
CAPACITY=881
LOAD_CAPS=(.369,.246,.738,.369,.246,.0164)
WINDOWS={'legacy_0_50ms_half_open':(0,200),'inclusive_0_50ms':(0,201),'legacy_0_200ms_half_open':(0,800),'inclusive_50_200ms':(200,801),'authoritative_0_200ms_inclusive':(0,801)}
CHANNELS=('velocity','raw_rolling_impulse','held_impulse','enforced_max_rolling_held')
METRICS=('peak','minimum_margin','exceedance_samples','sample_count_times_dt_s','first_count_including_onset','first_time_from_contact_s','first_absolute_sample_index')
IDENTITIES=('policy','runtime_identity','source_identity','observer_identity')
OBSERVER_SHAS={'continuation_tools.py': '0b6484499258ee0e1b03feae81a533b0bfad35d0d2810dc8e78031a858f7c902', 'cpu_supervisor.py': '565bb43027d8c9a98505603985d7a95b8f54c093c51e6cbcb2ba947f1507c4fd', 'current-evaluator-origin.json': '482b4259654b822db5d3f54863d742494d14f29398c45fa2e6d338d19d2a86d9', 'current_evaluator_candidate.py': '1002720dbf69427b0173acd6b90eb23b58909b19f955aca37d520e201ba9a2e3', 'horizon_eval_preflight.py': '2fdd315f2978e7079d33a40421a89b038918b166720b457a2eef2548fe60bd3d', 'horizon_integration.py': 'a98fdba192dd3e14390999cbceb9436d4c5787d379ce7abfefb0d772c23c28cb', 'horizon_worker.py': '9c44eb941f08084d67695d23f73977b4399e375d50a2271addd6f2873cc3efc0', 'onset_trace.py': '16137ae895ec33f9898b4621b067eb6b10f665d997d14fabf062fc42488b147e', 'reset_pose.py': '1d10a5f7abd1efb63ff736025d8414a240d953be68ede3cbac6651d3b5b25d81', 'safety_observer.py': 'b6c361499315bb5ccbf7780c2a9c52802e35e9fd27853694d8651137340e4f95'}

def require(value,message):
    if not value:raise ValueError(message)

def check_context(context,*,preserving=False):
    require(time.monotonic()<context['deadline'],'operation deadline expired')
    require(preserving or not context['stop'].is_set(),'controller stopped')

def operative_path(value):
    require(isinstance(value,str),'path must be text')
    path=Path(value)
    require(path.is_absolute() and str(path)==value and '..' not in path.parts,'canonical absolute path required')
    require(not value.startswith('/Users/'),'Mac operative reference forbidden')
    for parent in (path,*path.parents):require(not parent.is_symlink(),'reference symlink forbidden')
    return path

def read_json(path,cap=RAW_JSON_CAP):return decode(read_file(Path(path),cap))

def sha(path,cap=201326592):
    path=Path(path)
    for parent in (path,*path.parents):require(not parent.is_symlink(),'hash symlink forbidden')
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
    try:
        before=os.fstat(fd)
        require(stat.S_ISREG(before.st_mode) and before.st_nlink==1 and before.st_size<=cap,'bounded regular hash input required')
        h=hashlib.sha256();count=0
        while True:
            block=os.read(fd,1048576)
            if not block:break
            count+=len(block);require(count<=cap,'hash byte bound');h.update(block)
        after=os.fstat(fd)
        require((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns),'hash source changed')
        return h.hexdigest()
    finally:os.close(fd)

def reference(path):return {'path':str(path),'sha256':sha(path)}

def bound(ref,*,root=None,cap=RAW_JSON_CAP,remote=False):
    require(isinstance(ref,dict) and set(ref)=={'path','sha256'},'exact reference schema')
    path=operative_path(ref['path']) if remote else Path(ref['path'])
    require(path.is_absolute(),'absolute reference required')
    if root is not None:require(Path(root) in path.parents,'reference escaped original raw root')
    require(sha(path,cap)==ref['sha256'],'reference SHA differs: '+str(path))
    return path

def json_ref(ref,**kwargs):return read_json(bound(ref,**kwargs),kwargs.get('cap',RAW_JSON_CAP))

def producer_trace(w,ref,root,*,decoded=None):
    """Bind the full native producer reference and verify its recorded metadata."""
    require(isinstance(ref,dict) and set(ref)=={'path','sha256','arrays','capacity_per_world','semantics','valid_counts'},'exact producer trace reference schema')
    path=operative_path(ref['path'])
    require(Path(root) in path.parents,'producer trace escaped original raw root')
    require(sha(path,RAW_JSON_CAP)==ref['sha256'],'producer trace SHA differs')
    trace=w.read_trace(path) if decoded is None else decoded
    require(type(ref['capacity_per_world'])is int and ref['capacity_per_world']==CAPACITY,'producer trace capacity differs')
    require(ref['semantics']=='onset sample included; literal200ms at slot800; native boundary marked; no precontact dense trace; padding invalid beyond valid_counts','producer trace semantics differs')
    counts=ref['valid_counts']
    require(isinstance(counts,list) and len(counts)==32 and all(type(n)is int for n in counts) and counts==list(trace['valid_counts']['values']),'producer trace valid counts differ')
    arrays=ref['arrays'];dtypes={'<f4':'float32','<f8':'float64','<i8':'int64','|b1':'bool'}
    require(isinstance(arrays,dict) and set(arrays)==set(trace),'producer trace array set differs')
    for name,row in trace.items():
        value=arrays[name]
        require(isinstance(value,dict) and set(value)=={'shape','dtype'} and isinstance(value['shape'],list) and all(type(n)is int for n in value['shape']) and value['shape']==list(row['shape']) and value['dtype']==dtypes[row['dtype']],'producer trace array descriptor differs: '+name)
    return path,trace

def load_pinned(path,expected,name):
    require(sha(path,1048576)==expected,'pinned source changed: '+name)
    raw=read_file(path)
    require(hashlib.sha256(raw).hexdigest()==expected,'pinned source read drift')
    module=types.ModuleType(name);module.__file__=str(path)
    exec(compile(raw,str(path),'exec'),module.__dict__)
    return module

def validate_scope(intent):
    if intent.get('scope')=='own_cpu32':
        require(intent.get('attempts')==32 and intent.get('cases')==['original-route+1'] and intent.get('evaluation_seed')==2026101602,'exact own32 scope')
    else:
        require(intent.get('scope')=='science160' and intent.get('attempts')==160 and intent.get('cases')==list(CASES) and intent.get('evaluation_seed') in BANKS,'exact five-case science160 scope')
    return intent['cases']

def metrics(trace,world,start,stop,channel,joint):
    name={'velocity':'qvel','raw_rolling_impulse':'rolling','held_impulse':'pulse','enforced_max_rolling_held':'enforced'}[channel]
    def values(producer):return trace[producer]['values'][(world*CAPACITY+start)*6+joint:(world*CAPACITY+stop)*6+joint:6]
    vals=[max(a,b) for a,b in zip(values('rolling'),values('pulse'))] if name=='enforced' else values(name)
    if name=='qvel':vals=[abs(v) for v in vals]
    require(len(vals)==stop-start and all(math.isfinite(v) for v in vals),'complete finite metric interval required')
    limit=3.1415 if name=='qvel' else LOAD_CAPS[joint]
    exceeded=[k+start for k,v in enumerate(vals) if v>limit];first=exceeded[0] if exceeded else None
    return dict(peak=max(vals),minimum_margin=min(limit-v for v in vals),exceedance_samples=len(exceeded),sample_count_times_dt_s=len(exceeded)*DT,first_count_including_onset=None if first is None else first+1,first_time_from_contact_s=None if first is None else first*DT,first_absolute_sample_index=None if first is None else trace['sample_index']['values'][world*CAPACITY+first])

def inventory(root):
    root=Path(root);require(root.is_dir() and not root.is_symlink(),'original raw directory required')
    members={};metadata={}
    for path in [root,*sorted(root.rglob('*'))]:
        info=path.lstat();require(stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode),'raw special node')
        require(len(metadata)<8192,'raw node bound')
        key=str(path.relative_to(root))
        metadata[key]={name:getattr(info,name) for name in ('st_mode','st_uid','st_gid','st_size','st_mtime_ns','st_ctime_ns','st_atime_ns','st_ino','st_dev','st_nlink')}
        if stat.S_ISREG(info.st_mode):members[key]=sha(path)
    require(members,'empty raw tree')
    return members,metadata

def unchanged(root,before):
    after=inventory(root);require(before[0]==after[0],'raw file hash drift')
    require(before[1].keys()==after[1].keys(),'raw node drift')
    require(all({k:v for k,v in row.items() if k!='st_atime_ns'}=={k:v for k,v in after[1][name].items() if k!='st_atime_ns'} for name,row in before[1].items()),'raw non-atime metadata drift')
    return {name:{'before':row['st_atime_ns'],'after':after[1][name]['st_atime_ns']} for name,row in before[1].items() if row['st_atime_ns']!=after[1][name]['st_atime_ns']}

def _compare(w,actual,expected,message):
    require(isinstance(actual,list) and len(actual)==len(expected) and all(w.near(a,b) for a,b in zip(actual,expected)),message)

def _parity(w,trace,world,obs,native,endpoint):
    """First audit recipe generalized to native200/800 and any termination."""
    snapshot=native['snapshot'];common=snapshot['common_window'];load=snapshot['loads']['common_window']
    # Common collector is pinned200 samples in both native termination arms.
    require(common['window_complete'] is True and common['window_samples']==200 and type(common.get('required_samples'))is int and common['required_samples']==200 and load['observed_samples']==200,'native common collector must be200')
    for key in ('peak','exceedance_samples'):
        reported=load['peak_nms' if key=='peak' else key]
        expected=[metrics(trace,world,0,200,'enforced_max_rolling_held',j)[key] for j in range(6)]
        _compare(w,reported,expected,'native common-window producer parity')
    measurement=native['boundary_measurement']
    require(measurement['samples']==native['observed_samples']==snapshot['observed_samples'],'native snapshot timestamp parity')
    for key,actual in [('peak_nms',measurement['joint_load_peak_nms']),('exceedance_samples',measurement['joint_load_exceedance_samples'])]:
        _compare(w,actual,snapshot['loads']['episode'][key],'native boundary load parity')
    for name,start,stop in [('contact_0_50ms',0,200),('contact_0_200ms',0,800),('contact_50_200ms',200,800)]:
        reported=obs[name];require(reported['complete'] is True and reported['samples']==stop-start,'legacy interval incomplete')
        for channel,prefix in [('velocity','joint_velocity'),('enforced_max_rolling_held','joint_load')]:
            for key,suffix in [('peak','peak_rad_s' if channel=='velocity' else 'peak_nms'),('exceedance_samples','exceedance_samples')]:
                _compare(w,reported[prefix+'_'+suffix],[metrics(trace,world,start,stop,channel,j)[key] for j in range(6)],'legacy dense producer parity')
    require(obs['authoritative_contact_0_200ms_inclusive']==endpoint['windows']['authoritative_0_200ms_inclusive'],'inclusive observer equality')
    for label,n in [('50ms',201),('200ms',801)]:
        literal=obs['literal_depth'][label];sample=obs['accepted_contact_sample']+n-1
        require(literal['sample']==literal['lower_sample']==literal['upper_sample']==sample and literal['depth_m']==literal['lower_depth_m']==literal['upper_depth_m'] and math.isfinite(literal['depth_m']) and math.isclose(literal['target_time_s'],sample*DT,rel_tol=0,abs_tol=1e-12),'literal depth exact finite timestamp')

def audit_case(w,intent,raw_root,case_id,report_binding,*,parity=True):
    """Audit one original32-world case, using unchanged sealer primitives."""
    root=Path(raw_root);case=root/case_id
    require(case_id in CASES and report_binding.get('case_id')==case_id and report_binding.get('report_sha256')==sha(case/'report.json'),'case report binding')
    episodes=w.keyed(read_json(case/'episodes.json'),'world');observers=w.keyed(read_json(case/'observer-records.json'),'world_id');boundaries=w.keyed(read_json(case/'native-boundary-records.json'),'world_id')
    reset=read_json(case/'reset-observed.json');first=read_json(case/'first-step-observed.json')
    if case_id.startswith('start-') and parity:
        pose=intent['pose_catalog'][case_id];require(pose['offset_m']==OFFSETS[case_id],'pose offset')
        audit_geometry(pose,reset['geometry'])
    require(reset.get('worlds')==first.get('worlds')==list(range(32)),'all32 reset and first-step required')
    starts={i:0 for i in range(32)}
    for path in sorted(case.glob('physical-start-step-*.json')):
        event=read_json(path)
        for world in event['worlds']:
            require(type(world)is int and world in starts,'physical world identifier');starts[world]+=1
        require(all(type(v)is int and v==1 for v in event.get('counts',{}).values()),'extra physical start')
    require(all(v==1 for v in starts.values()),'one physical first start per world')
    report=read_json(case/'report.json');trace_ref=report['native_onset_trace'];trace_path,trace=producer_trace(w,trace_ref,root)
    endpoint_ref=report['safety_endpoint_summary'];endpoints=json_ref(endpoint_ref,root=root)
    require(endpoints.get('velocity_limit_rad_s')==3.1415 and endpoints.get('load_caps_nms')==list(LOAD_CAPS),'safety thresholds')
    endpoint_rows=w.keyed(endpoints['worlds'],'world_id');counts=trace['valid_counts']['values'];classifications=[];starts_rows=[]
    for world in range(32):
        episode=episodes[world];obs=observers[world];native=boundaries[world]['native'];endpoint=endpoint_rows[world];count=counts[world]
        require(episode.get('episode')==0,'extra episode forbidden')
        require(episode.get('route_sign')==ROUTES[case_id],'case route differs')
        for row in (episode,obs,boundaries[world]):
            require(producer_trace(w,row['native_onset_trace'],root,decoded=trace)[0]==trace_path and row['native_onset_trace']==trace_ref,'trace producer linkage')
            require(bound(row['safety_endpoint_summary'],root=root)==bound(endpoint_ref,root=root),'endpoint producer linkage')
            require(json_ref(row['observer_mapping'],root=root),'mapping provenance absent')
        require(obs.get('observed_samples')==episode.get('steps',0)*80 and obs.get('whole_attempt',{}).get('samples')==obs.get('observed_samples'),'full first episode substeps')
        classification=w.classify_world(episode,obs,boundaries[world],count)
        require(endpoint.get('valid_count')==count,'endpoint valid count')
        native_slots=[k for k in range(CAPACITY) if trace['native_boundary']['values'][world*CAPACITY+k]]
        require(endpoint.get('native_boundary_slots_zero_based')==native_slots,'boundary slot parity')
        contact=classification=='CONTACT_COMPLETE'
        if contact:
            onset=obs['accepted_contact_sample'];samples=trace['sample_index']['values'][world*CAPACITY:world*CAPACITY+count]
            require(type(onset)is int and onset>0 and samples[0]==onset and samples[-1]==obs['observed_samples'] and all(b-a==1 for a,b in zip(samples,samples[1:])),'dense sample continuity')
            ticks=round(intent['policy']['native_window_s']/DT);nc=native.get('contact_samples')
            require(ticks in (200,800) and type(nc)is int and ticks+1<=nc<=ticks+80 and nc<=count and native_slots==[nc-1],'native200/800 boundary coverage')
            require(native['observed_samples']==samples[nc-1],'native absolute sample parity')
            for label,n in [('50ms',201),('200ms',801)]:
                literal=obs.get('literal_depth',{}).get(label,{})
                require(literal.get('complete')is True and literal.get('count_including_onset')==n and literal.get('sample')==samples[n-1],'literal801/201 endpoint missing')
            for name,(start,stop) in WINDOWS.items():w.audit_window(trace,world,start,stop,endpoint['windows'][name])
            if parity:_parity(w,trace,world,obs,native,endpoint)
        else:
            require(not native_slots and native.get('contact_samples')==0,'fabricated no-contact native boundary')
            require(all(endpoint['windows'][name].get('status')=='UNKNOWN_MISSING_ENDPOINT' and endpoint['windows'][name].get('channels')is None for name in WINDOWS),'no-contact endpoints zero-filled')
        classifications.append(dict(world_id=world,classification=classification,contact_endpoint='COMPLETE_801' if contact else 'NOT_APPLICABLE_NO_CONTACT',timeout=episode['timeout'],utility_incomplete=episode.get('incomplete'),termination_reasons=obs.get('end_reason')))
        starts_rows.append(dict(case_id=case_id,world_id=world,episode=0,classification=classification,coverage='COMPLETE_801' if contact else 'NOT_APPLICABLE_NO_CONTACT',missing_reason=None if contact else classification,onset=obs['accepted_contact_sample'],raw_onset=obs['first_raw_contact_sample'],native_count=native['contact_samples'],native_absolute_sample=native['observed_samples'],literal201_sample=obs['literal_depth']['50ms'].get('sample') if contact else None,literal801_sample=obs['literal_depth']['200ms'].get('sample') if contact else None,valid_count=count,termination=native['termination_terms'],depth50_m=obs['literal_depth']['50ms'].get('depth_m') if contact else None,depth200_m=obs['literal_depth']['200ms'].get('depth_m') if contact else None,native_depth_m=native.get('boundary_measurement',{}).get('current_depth_m'),positive_axial_impulse50_ns=obs.get('contact_0_50ms',{}).get('positive_axial_impulse_ns') if contact else None,positive_axial_impulse200_ns=obs.get('contact_0_200ms',{}).get('positive_axial_impulse_ns') if contact else None,measured_mps=episode.get('measured_mps'),productive=episode.get('productive'),goal_mps=episode.get('goal_mps'),attainment=None if episode.get('measured_mps')is None or not episode.get('goal_mps') else episode['measured_mps']/episode['goal_mps'],attainment_missing_reason='measured speed or positive commanded goal absent' if episode.get('measured_mps')is None or not episode.get('goal_mps') else None))
    return {'classifications':classifications,'starts':starts_rows,'trace':trace,'report':report}

def verify_computation(review,computation):
    require(computation.get('schema')=='z1_deterministic_computation005_v1' and computation.get('status')=='PASS' and computation.get('checks') and all(v is True for v in computation['checks'].values()),'actual deterministic computation required')
    require(review.get('computation_sha256')==hashlib.sha256(encoded(computation)).hexdigest(),'review computation binding')
    for key in ('raw_tree_sha256','intent_sha256',*IDENTITIES):require(review.get(key)==computation.get(key),'computed review identity differs')
    require(review.get('status')=='PASS' and review.get('review_kind') in ('raw','runtime','parity'),'review kind/status')

def audit_runtime(w,c,intent,root,slot,identity):
    """Recorded first-computation provenance recipe; no checkpoint import."""
    checks={}
    def ck(name,value):
        checks[name]=bool(value);require(value,'runtime audit: '+name)
    ck('selected_identity',all(intent.get(key)==slot['intent'].get(key) for key in IDENTITIES) and intent['output_root']==slot['intent']['output_root'])
    ck('supervisor_pin',sha(intent['supervisor_context']['supervisor_path'])==SUPERVISOR_SHA)
    c.verify_intent_inventory(intent);checks['intent_inventory']=True
    hardware=c.validate_hardware_prolog(root/'hardware-prolog.json',intent=intent)
    ck('actual_runtime',read_json(root/'actual-runtime.json')==intent['runtime_identity'])
    ck('actual_scheduler',hardware['allocation']['SLURM_JOB_ID']==identity['job_id'] and hardware['allocation']['hostname']=='cn0290')
    ck('intent_scope',intent['status']=='ADMITTED_ONCE' and not intent['retry_allowed'] and not intent['resume_allowed'])
    validate_scope(intent)
    ck('release_bytes',sha(intent['supervisor_context']['release_path'])==intent['supervisor_context']['release_sha256'])
    bindings=slot['training_bindings'];controls={k:json_ref(bindings[k]) for k in ('manifest','terminal','completion','config','live499','backup')}
    tm=controls['manifest'];tl=controls['live499'];td=controls['completion'];tc=controls['config'];tt=controls['terminal'];tb=controls['backup']
    policy=intent['policy'];cell=dict(arm=policy['arm'],seed=policy['training_seed'],name=policy['policy_id'])
    checkpoint_hash=sha(policy['checkpoint_path'])
    ck('training_recipe',tm['schema']=='z1_horizon_campaign_v1' and cell in tm['cells'] and tm['updates']==500 and tm['worlds']==1024 and tm['rollout_steps']==24 and tm['gamma']==.99 and tm['velocity_pmax']==.5 and tm['impulse_pmax']==.2)
    ck('training_terminal_config',tt['status']=='COMPLETE' and tt['returncode']==0 and td['status']=='COMPLETE' and td['completed_updates']==500 and td['cell']==tc['cell']==cell and tc['task']==policy['task'] and tc['resume'] is False and tc['source_manifest']==bindings['manifest']['sha256'] and tc['velocity_pmax']==.5 and tc['impulse_pmax']==.2 and tc['horizon_s']==policy['native_window_s'])
    ck('training_clock',tl['iteration']==499 and tl['common_step_counter']==12000 and tl['last_transition_index']==11999 and tl['velocity_pmax']==.5 and tl['impulse_pmax']==.2 and tl['scheduler'] is False)
    ck('checkpoint_links',checkpoint_hash==policy['checkpoint_sha256']==bindings['checkpoint']['sha256']==tl['checkpoint_sha256']==td['checkpoint_sha256']['model_499.pt'])
    source_map={str(Path(row['path']).relative_to(intent['source_root'])):row['sha256'] for row in intent['source_files']}
    ck('source_runtime_assets',source_map==tm['source_files'] and all({row['path']:row['sha256'] for row in intent[group]}==tm[group] for group in ('runtime_files','asset_files')))
    ck('source_identity',intent['source_identity']==dict(training_manifest_sha256=bindings['manifest']['sha256'],source_tree_sha256=w.tree_digest(source_map)))
    packages={Path(row['path']).name:row for row in intent['package_files']}
    ck('observer_fixed_source',intent['observer_identity']==OBSERVER_SHAS)
    ck('observer_identity',len(packages)==10 and intent['observer_identity']=={name:row['sha256'] for name,row in packages.items()})
    ck('hook_worker',intent['reviewed_hook_path']==packages['horizon_integration.py']['path'] and intent['reviewed_hook_sha256']==packages['horizon_integration.py']['sha256'] and intent['supervisor_context']['worker_sha256']==packages['horizon_worker.py']['sha256'])
    training=read_json(root/'training-audit.json');metadata=read_json(root/'training-metadata-preflight.json')
    ck('supervised_finite_tensor_audit',training['status']=='PASS' and training['finite_checkpoint'] is True and training['policy']==policy and training['checkpoint_sha256']==checkpoint_hash and training['iteration']==499 and training['common_step_counter']==12000 and training['last_transition_index']==11999)
    ck('training_backup_links',tb['status']=='PASS' and tb['independent_readback']=='PASS' and tb['policy']==policy and tb['tree_sha256']==training['tree_sha256']==metadata['tree_sha256'] and tb['training_manifest_sha256']==bindings['manifest']['sha256']==training['training_manifest_sha256'])
    terminal=read_json(root/'supervisor-terminal.json');worker=read_json(root/'worker-result.json')
    ck('terminal',terminal['status']=='RAW_REVIEW_REQUIRED' and terminal['returncode']==0 and terminal['allocation']==hardware['allocation'] and terminal['cleanup_error']is None and terminal['measurement_errors']=={} and terminal['reason']is None and terminal['retry_allowed']is False)
    ck('worker',worker['attempts']==intent['attempts'] and worker['checkpoint_contract_validated_before_overlay']is True and worker['final_contract_restored']is True and worker['reset_frames_sampled']==0 and worker['hardware_prolog_sha256']==sha(root/'hardware-prolog.json'))
    ownership=read_json(root/'process-group-ownership.json')
    ck('process_parent',ownership['intent_sha256']==sha(root/'intent.json') and ownership['parent']==intent['supervisor_context']['parent'])
    return checks,source_map

def audit_mapping(intent,case,source_map):
    mapping=read_json(case/'observer-mapping.json')
    require(mapping['joint_names']==['joint'+str(j) for j in range(1,7)] and all(mapping[k]==list(range(6)) for k in ('entity_ids','native_joint_ids','qpos_ids','dof_ids')) and mapping['actuator_ids']==[0,5,1,2,3,4],'six-joint actuator mapping')
    imp=mapping['impulse_provenance']
    require(imp['window_substeps']==200 and imp['baseline_subtracted']is True and imp['thresholds_nms']==list(LOAD_CAPS) and imp['enforced_relation']=='maximum(raw_load,held_load)' and imp['source_sha256'] in source_map.values(),'impulse source provenance')
    require(read_json(case/'first-step-observed.json')['observed_substeps']==[80]*32,'all80 first substeps')
    reset_files=list(case.glob('reset-event-*.json'))
    require(len(reset_files)==1 and read_json(reset_files[0])['worlds']==list(range(32)),'single actual reset')
    for row in read_json(case/'episodes.json'):
        require(row['episode_id']==str(row['world'])+':0' and row['complete']is True and row['finalized']is True,'complete finalized first episode')

def review_recorded(w,c,intent,raw_root,slot,identity,emit_case,context):
    """Return measured common evidence; emit each bounded case immediately."""
    root=Path(raw_root);before=inventory(root);check_context(context,preserving=True)
    cases=validate_scope(intent);checks,source_map=audit_runtime(w,c,intent,root,slot,identity)
    worker=read_json(root/'worker-result.json');reports=worker['reports']
    require([r.get('case_id') for r in reports]==cases,'exact ordered case report set')
    classifications={};case_refs={}
    for case_id,report in zip(cases,reports):
        check_context(context,preserving=True);audit_mapping(intent,root/case_id,source_map)
        result=audit_case(w,intent,root,case_id,report)
        classifications[case_id]=result['classifications'];case_refs[case_id]=emit_case(case_id,result)
    if intent['scope']=='own_cpu32':
        require(w.audit_raw(intent,root)==classifications['original-route+1'],'unchanged own32 sealer classification parity')
        checks['unchanged_own32_audit']=True
    checks['case_producer_parity']=True
    changes=unchanged(root,before);checks['immutable_raw']=True
    require(not any(n.split('.')[0] in ('torch','mujoco','mujoco_warp') for n in sys.modules),'target module import forbidden')
    checks['no_target_imports']=True
    return dict(schema='z1_deterministic_computation005_v1',status='PASS',checks=checks,raw_tree_sha256=w.tree_digest(before[0]),intent_sha256=sha(root/'intent.json'),hardware_prolog_sha256=sha(root/'hardware-prolog.json'),**{k:intent[k] for k in IDENTITIES},classifications=classifications,case_evidence=case_refs,atime_changes=changes,review_recipe='actual-first source-computation002 generalized per-case; no checkpoint deserialization',supervisor_sha256=SUPERVISOR_SHA,sealer_sha256=SEALER_SHA)

def promoted_reviews(computation):
    result={}
    for kind in ('raw','runtime','parity'):
        value={k:computation[k] for k in ('raw_tree_sha256','intent_sha256',*IDENTITIES)}
        value.update(status='PASS',review_kind=kind,reviewer='source-pinned deterministic005 computation',computation_sha256=hashlib.sha256(encoded(computation)).hexdigest())
        if kind=='raw':value['world_classifications']=computation['classifications'].get('original-route+1')
        if kind=='runtime':value['hardware_prolog_sha256']=computation['hardware_prolog_sha256']
        if kind=='parity':value.update(native_endpoint_parity='PASS',fixed_endpoint_parity='PASS')
        verify_computation(value,computation);result[kind]=value
    return result

def audit_geometry(pose,rows):
    """Recompute recorded geometric residuals without constructing a model."""
    require(isinstance(rows,list) and len(rows)==32 and [r.get('world') for r in rows]==list(range(32)),'all32 recorded reset geometries')
    def vector(value,n):
        require(isinstance(value,list) and len(value)==n and all(type(x) in (int,float) and math.isfinite(x) for x in value),'finite geometric vector');return value
    def distance(a,b):return math.sqrt(sum((x-y)**2 for x,y in zip(vector(a,3),vector(b,3))))
    wanted=pose['requested_orientation_matrix'];require(len(wanted)==3,'orientation rows')
    for row in wanted:vector(row,3)
    for row in rows:
        require(row['coordinate_frame']=='fixed_scene_native_world' and row['scene_grid_origin_applied']is False and row['reset_contact']is False,'fixed native frame and no reset contact')
        q=vector(row['joint_positions_rad'],6);v=vector(row['joint_velocities_rad_s'],6)
        require(q==pose['executed_joint_positions_rad'] and v==[0.]*6,'exact reset q and zero velocity')
        residual=distance(row['head_world_m'],pose['requested_head_m'])
        require(residual<=1e-6 and row['head_local_m']==row['head_world_m'] and distance(row['nail_world_m'],pose['nail_m'])<=1e-6 and distance(row['reference_head0_w'],row['head_world_m'])<=1e-6,'recorded position/nail/anchor residual')
        target=list(row['nail_world_m']);target[2]-=.02
        require(distance(row['reference_target_w'],target)<=1e-6,'recorded target residual')
        w,x,y,z=vector(row['site_quaternion_wxyz'],4);norm=w*w+x*x+y*y+z*z
        require(abs(norm-1.)<=1e-5,'unit site quaternion')
        # mjlab matrix_from_quat uses two_s=2/sum(q*q).
        s=2./norm;rotation=[[1-s*(y*y+z*z),s*(x*y-z*w),s*(x*z+y*w)],[s*(x*y+z*w),1-s*(x*x+z*z),s*(y*z-x*w)],[s*(x*z-y*w),s*(y*z+x*w),1-s*(x*x+y*y)]]
        relative=[[sum(rotation[i][k]*wanted[j][k] for k in range(3)) for j in range(3)] for i in range(3)]
        skew=[(relative[2][1]-relative[1][2])/2,(relative[0][2]-relative[2][0])/2,(relative[1][0]-relative[0][1])/2]
        angle=abs(math.atan2(math.sqrt(sum(v*v for v in skew)),max(-1.,min(1.,(sum(relative[k][k] for k in range(3))-1)/2))))
        require(angle<=1e-5 and math.isclose(row['orientation_residual_rad'],angle,abs_tol=1e-12) and math.isclose(row['position_residual_m'],residual,abs_tol=1e-12),'recomputed recorded orientation/position residual')
