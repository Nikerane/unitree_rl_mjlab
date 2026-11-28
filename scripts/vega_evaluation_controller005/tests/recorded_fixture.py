"""Disposable recorded numeric packets. No model or policy execution."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import types
ROOT=Path(__file__).resolve().parents[1];REPO=ROOT.parents[1]
FROZEN=REPO/'.superpowers/sdd/2026-10-23-z1-overnight-execution/evaluation-staged-integration-repair-proposal002'
def load(path,name,location=None):
    m=types.ModuleType(name);m.__file__=str(location or path);exec(compile(path.read_bytes(),str(path),'exec'),m.__dict__);return m
def put(path,value):
    path.write_text(json.dumps(value,sort_keys=True,allow_nan=False));return ref(path)
def ref(path):return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
factory=load(FROZEN/'historical-fixtures/evaluation-preparation/scanner-repair-v001/seal-tools/test_seal_pure.py','numeric_factory005',FROZEN/'seal-tools/test_seal_pure.py')

def fixture(base,science=False,miss=False,arm='native50'):
    req=factory.fixture(base,miss=miss,arm=arm);root=Path(req['raw_root']);original=root/'original-route+1'
    intent=json.loads((root/'intent.json').read_text());intent['evaluation_seed']=20261041 if science else 2026101602
    cases=['original-route-1','start-minus10mm','original-route+0','start-plus10mm','original-route+1'] if science else ['original-route+1']
    intent['pose_catalog']={}
    intent.update(scope='science160' if science else 'own_cpu32',attempts=160 if science else 32,cases=cases)
    # A fixture creates each original case packet at its own final path. Production
    # audit never does this translation or mutates any supplied packet.
    reports=[]
    for case_id in cases:
        case=root/case_id
        if case!=original:
            case.mkdir()
            for p in original.iterdir():
                if p.suffix!='.json':(case/p.name).write_bytes(p.read_bytes())
        links=dict(native_onset_trace=ref(case/'onset-native-producers.npz'))
        for name in ('inclusive-safety-endpoints.json','observer-mapping.json'):
            if case!=original:(case/name).write_bytes((original/name).read_bytes())
        links.update(safety_endpoint_summary=ref(case/'inclusive-safety-endpoints.json'),observer_mapping=ref(case/'observer-mapping.json'))
        for name in ('episodes.json','observer-records.json','native-boundary-records.json'):
            rows=json.loads((original/name).read_text())
            for i,row in enumerate(rows):
                row.update(links)
                if name=='episodes.json':row.update(route_sign={'original-route-1':-1,'original-route+1':1}.get(case_id,0),episode_id=str(i)+':0',finalized=True,measured_mps=None if miss and i==31 else 1.2,productive=not(miss and i==31))
                if name=='observer-records.json' and not(miss and i==31):
                    for label,n in [('50ms',201),('200ms',801)]:
                        sample=40+n-1;row['literal_depth'][label].update(lower_sample=sample,upper_sample=sample,depth_m=.01,lower_depth_m=.01,upper_depth_m=.01,target_time_s=sample*.00025)
                    for key,a,b in [('contact_0_50ms',0,200),('contact_0_200ms',0,800),('contact_50_200ms',200,800)]:
                        bad=i==0 and a==0
                        row[key]=dict(complete=True,samples=b-a,joint_velocity_peak_rad_s=[4. if bad else 0.]+[0.]*5,joint_velocity_exceedance_samples=[int(bad)]+[0]*5,joint_load_peak_nms=[0.]*6,joint_load_exceedance_samples=[0]*6,positive_axial_impulse_ns=.1)
                    endpoints=json.loads((case/'inclusive-safety-endpoints.json').read_text())
                    row['authoritative_contact_0_200ms_inclusive']=endpoints['worlds'][i]['windows']['authoritative_0_200ms_inclusive']
                if name=='native-boundary-records.json' and not(miss and i==31):
                    native=row['native'];sample=native['observed_samples']
                    native['snapshot']=dict(common_window=dict(window_complete=True,window_samples=200,required_samples=200),loads=dict(common_window=dict(observed_samples=200,peak_nms=[0.]*6,exceedance_samples=[0]*6),episode=dict(peak_nms=[0.]*6,exceedance_samples=[0]*6)),observed_samples=sample)
                    native['boundary_measurement']=dict(samples=sample,joint_load_peak_nms=[0.]*6,joint_load_exceedance_samples=[0]*6,current_depth_m=.01)
            put(case/name,rows)
        for name in ('reset-observed.json','first-step-observed.json','physical-start-step-00000.json'):
            if case!=original:(case/name).write_bytes((original/name).read_bytes())
        if case_id.startswith('start-'):
            pose=dict(offset_m=-.01 if case_id=='start-minus10mm' else .01,requested_head_m=[0.,0.,0.],nail_m=[0.,0.,.1],requested_orientation_matrix=[[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]],executed_joint_positions_rad=[0.]*6)
            intent['pose_catalog'][case_id]=pose
            geometry=[dict(world=i,coordinate_frame='fixed_scene_native_world',scene_grid_origin_applied=False,head_world_m=[0.,0.,0.],head_local_m=[0.,0.,0.],site_quaternion_wxyz=[1.,0.,0.,0.],joint_positions_rad=[0.]*6,joint_velocities_rad_s=[0.]*6,nail_world_m=[0.,0.,.1],reference_head0_w=[0.,0.,0.],reference_target_w=[0.,0.,.08],position_residual_m=0.,orientation_residual_rad=0.,reset_contact=False) for i in range(32)]
            put(case/'reset-observed.json',dict(worlds=list(range(32)),geometry=geometry))
        report=put(case/'report.json',links);reports.append(dict(case_id=case_id,report_sha256=report['sha256']))
    worker=json.loads((root/'worker-result.json').read_text());worker.update(attempts=intent['attempts'],reports=reports);put(root/'worker-result.json',worker);put(root/'intent.json',intent)
    return req,intent,reports

def runtime_fixture(base,science=False,miss=False,arm='native50'):
    req,intent,reports=fixture(base,science=science,miss=miss,arm=arm);root=Path(req['raw_root']);w=factory.w;c=w.load_consumer()
    source=base/'source';source.mkdir();names=['scripts/evaluate_impact_speed.py','src/tasks/hammer/config/z1/spline_horizon_cfg.py','src/tasks/hammer/mdp/spline_horizon.py','src/tasks/hammer/cat/hook.py','src/tasks/hammer/rl/runner.py']
    source_files=[]
    for name in names:
        p=source/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('# synthetic source data; never imported\n');source_files.append(ref(p))
    runtime_files=[];roles={}
    for role,suffix in c.RUNTIME_SUFFIXES.items():
        p=base/'runtime'/suffix;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('# synthetic runtime origin; never imported\n');runtime_files.append(ref(p));roles[role]=str(p)
    assets=[];asset_roles={}
    for role in ('scene_xml','robot_xml'):
        p=base/(role+'.xml');p.write_text('<synthetic/>');assets.append(ref(p));asset_roles[role]=str(p)
    import reviews
    package_files=[ref(FROZEN/'package'/('supervisor/'+name if name=='cpu_supervisor.py' else name)) for name in reviews.OBSERVER_SHAS]
    policy=intent['policy'];cell=dict(arm=policy['arm'],seed=policy['training_seed'],name=policy['policy_id']);source_map={str(Path(row['path']).relative_to(source)):row['sha256'] for row in source_files}
    tm=put(base/'train-manifest.json',dict(schema='z1_horizon_campaign_v1',cells=[cell],updates=500,worlds=1024,rollout_steps=24,gamma=.99,velocity_pmax=.5,impulse_pmax=.2,source_files=source_map,runtime_files={r['path']:r['sha256'] for r in runtime_files},asset_files={r['path']:r['sha256'] for r in assets}))
    bindings=dict(policy=policy,run_root=str(base/'training'),manifest=tm,checkpoint=dict(path=policy['checkpoint_path'],sha256=policy['checkpoint_sha256']))
    bindings['terminal']=put(base/'train-terminal.json',dict(status='COMPLETE',returncode=0))
    bindings['completion']=put(base/'train-completion.json',dict(status='COMPLETE',completed_updates=500,cell=cell,checkpoint_sha256={'model_499.pt':policy['checkpoint_sha256']}))
    bindings['config']=put(base/'train-config.json',dict(cell=cell,task=policy['task'],resume=False,source_manifest=tm['sha256'],velocity_pmax=.5,impulse_pmax=.2,horizon_s=policy['native_window_s']))
    bindings['live499']=put(base/'train-live499.json',dict(iteration=499,common_step_counter=12000,last_transition_index=11999,velocity_pmax=.5,impulse_pmax=.2,scheduler=False,checkpoint_sha256=policy['checkpoint_sha256']))
    bindings['backup']=put(base/'train-backup.json',dict(status='PASS',independent_readback='PASS',policy=policy,tree_sha256='a'*64,training_manifest_sha256=tm['sha256']))
    release=put(base/'release.json',dict(synthetic=True))
    intent.update(source_root=str(source),source_files=source_files,asset_files=assets,asset_roles=asset_roles,package_files=package_files,runtime_files=runtime_files,runtime_roles=roles,training_evidence=[tm],python=ref(Path(sys.executable).resolve()),retry_allowed=False,resume_allowed=False,output_root=str(root),reviewed_hook_path=str(FROZEN/'package/horizon_integration.py'),reviewed_hook_sha256=ref(FROZEN/'package/horizon_integration.py')['sha256'],supervisor_context=dict(supervisor_path=c.__file__,release_path=release['path'],release_sha256=release['sha256'],worker_sha256=ref(FROZEN/'package/horizon_worker.py')['sha256'],parent={'synthetic_parent':True}),source_identity=dict(training_manifest_sha256=tm['sha256'],source_tree_sha256=w.tree_digest(source_map)),observer_identity={Path(r['path']).name:r['sha256'] for r in package_files})
    put(root/'intent.json',intent)
    hardware=json.loads((root/'hardware-prolog.json').read_text());hardware['allocation']['SLURM_JOB_ID']='123';hardware['runtime_origins']={role:ref(Path(path)) for role,path in roles.items()};put(root/'hardware-prolog.json',hardware)
    worker=json.loads((root/'worker-result.json').read_text());worker['hardware_prolog_sha256']=ref(root/'hardware-prolog.json')['sha256'];put(root/'worker-result.json',worker)
    put(root/'supervisor-terminal.json',dict(status='RAW_REVIEW_REQUIRED',returncode=0,allocation=hardware['allocation'],cleanup_error=None,measurement_errors={},reason=None,retry_allowed=False))
    training=json.loads((root/'training-audit.json').read_text());training.update(tree_sha256='a'*64,training_manifest_sha256=tm['sha256']);put(root/'training-audit.json',training);put(root/'training-metadata-preflight.json',dict(tree_sha256='a'*64))
    put(root/'process-group-ownership.json',dict(intent_sha256=ref(root/'intent.json')['sha256'],parent=intent['supervisor_context']['parent']))
    for case_id in intent['cases']:
        case=root/case_id
        mapping=put(case/'observer-mapping.json',dict(joint_names=['joint'+str(j) for j in range(1,7)],entity_ids=list(range(6)),native_joint_ids=list(range(6)),qpos_ids=list(range(6)),dof_ids=list(range(6)),actuator_ids=[0,5,1,2,3,4],impulse_provenance=dict(window_substeps=200,baseline_subtracted=True,thresholds_nms=list(w.LOAD_CAPS),enforced_relation='maximum(raw_load,held_load)',source_sha256=source_files[0]['sha256'])))
        for name in ('episodes.json','observer-records.json','native-boundary-records.json'):
            rows=json.loads((case/name).read_text())
            for row in rows:row['observer_mapping']=mapping
            put(case/name,rows)
        report=json.loads((case/'report.json').read_text());report['observer_mapping']=mapping;report_ref=put(case/'report.json',report)
        next(r for r in worker['reports'] if r['case_id']==case_id)['report_sha256']=report_ref['sha256']
        put(case/'first-step-observed.json',dict(worlds=list(range(32)),observed_substeps=[80]*32));put(case/'reset-event-00000.json',dict(worlds=list(range(32))))
    put(root/'worker-result.json',worker)
    return req,intent,dict(training_bindings=bindings,intent=intent),c
