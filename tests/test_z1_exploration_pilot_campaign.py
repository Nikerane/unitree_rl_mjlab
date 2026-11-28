"""Pure seed-block admission and artifact guards; no jobs or physical steps."""
from copy import deepcopy
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from tests.test_z1_credit_critic_campaign import trace_row

WORKER='scripts/z1_exploration_pilot_campaign.py'


def module():
    name='scripts.z1_exploration_pilot_campaign'
    assert importlib.util.find_spec(name), 'finite pilot campaign missing'
    return importlib.import_module(name)


def encoded(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def put_json(path,value):path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(encoded(value))


@pytest.fixture
def admitted(tmp_path,monkeypatch):
    m=module();quota=tmp_path/'home';root=quota/'campaigns/z1-exploration-pilot-fixture';source=root/'source';source.mkdir(parents=True)
    for name in ('runs','private','logs'):(root/name).mkdir()
    worker=Path(m.__file__).read_bytes()
    for name in m.CRITICAL_SOURCE:
        p=source/name;p.parent.mkdir(parents=True,exist_ok=True)
        p.write_bytes(worker if name==WORKER else Path(m.__file__).with_name('z1_credit_critic_campaign.py').read_bytes() if name==m.OLD_GUARD else ('source '+name).encode())
    python=quota/'runtime/python';python.parent.mkdir(parents=True);python.write_bytes(b'fake python');python.chmod(0o700)
    runtime={};roles={}
    for role,suffix in m.RUNTIME_SUFFIXES.items():
        p=quota/'runtime'/suffix;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(role)
        runtime[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest();roles[role]=str(p)
    assets={};asset_roles={}
    for role in ('scene_xml','robot_xml'):
        p=quota/'assets'/(role+'.xml');p.parent.mkdir(parents=True,exist_ok=True);p.write_text('<mujoco/>')
        assets[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest();asset_roles[role]=str(p)
    manifest=dict(schema='z1_exploration_pilot_campaign_v1',campaign_root=str(root),seed_slot=1,study_anchor={'credit_deadline_ms':200,'critic_mode':'current'},cells=m.expected_cells(1),
        source_files={str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*') if p.is_file()},
        runtime_files=runtime,runtime_roles=roles,asset_files=assets,asset_roles=asset_roles,
        python_executable=str(python),python_sha256=hashlib.sha256(python.read_bytes()).hexdigest(),worker_sha256=hashlib.sha256(worker).hexdigest(),limits=dict(m.LIMITS))
    for key in ('root_approval','admission'):
        p=root/'admission'/(key+'.json');put_json(p,dict(status='PASS',binding=m.admission_binding(manifest)))
        manifest[key]=dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    put_json(root/'manifest.json',manifest)
    monkeypatch.setattr(m,'__file__',str(source/WORKER));monkeypatch.setattr(m,'QUOTA_ROOT',str(quota));monkeypatch.setattr(m.sys,'executable',str(python))
    return m,root,manifest,hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest()


def test_exact_three_disjoint_blocks_one_independent_seed_each():
    m=module();allcells=[]
    for slot in range(3):
        cells=m.expected_cells(slot);assert [x['index'] for x in cells]==list(range(4*slot,4*slot+4))
        assert [x['setting'] for x in cells]==['vic_baseline','vic_position_low','vic_gain_mean','fixed_nominal']
        assert all(x['seed']==(2026102902,2026102903,2026102904)[slot] and x['credit_deadline_ms']==200 and x['critic_mode']=='current' and x['updates']==100 and x['worlds']==1024 and x['rollout_steps']==24 for x in cells)
        allcells+=cells
    assert len(allcells)==12 and m.BLOCK_RESERVE_BYTES==5234491392 and m.LIMITS['total_wall_seconds']==7200


@pytest.mark.parametrize('slot',[True,-1,3,0.,None])
def test_invalid_seed_slots_refused(slot):
    with pytest.raises(ValueError):module().expected_cells(slot)


def test_complete_manifest_and_limits_seed_binding(admitted):
    m,root,v,pin=admitted;assert m.verify_manifest(root,pin)==v
    b=m.admission_binding(v);assert b['seed_slot']==1 and b['limits']==m.LIMITS
    assert 'scripts/z1_credit_critic_campaign.py' in m.CRITICAL_SOURCE


@pytest.mark.parametrize('fault',['seed_slot','bool_slot','cross_slot_cell','anchor','limit','missing_approval','same_approval','approval_binding','worker','runtime','asset','extra','symlink','fifo','emptydir','source_escape','python'])
def test_manifest_refuses_identity_allocation_and_unsafe_members(admitted,fault):
    m,root,v,pin=admitted
    if fault=='seed_slot':v['seed_slot']=2
    elif fault=='bool_slot':v['seed_slot']=True
    elif fault=='cross_slot_cell':v['cells'][0]['index']=0
    elif fault=='anchor':v['cells'][0]['credit_deadline_ms']=50
    elif fault=='limit':v['limits']['total_wall_seconds']=14400
    elif fault=='missing_approval':v.pop('root_approval')
    elif fault=='same_approval':v['admission']=v['root_approval']
    elif fault=='approval_binding':
        p=Path(v['admission']['path']);data=json.loads(p.read_text());data['binding']['seed_slot']=2;put_json(p,data);v['admission']['sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
    elif fault=='worker':(root/'source'/WORKER).write_text('drift')
    elif fault=='runtime':Path(next(iter(v['runtime_files']))).write_text('drift')
    elif fault=='asset':Path(next(iter(v['asset_files']))).write_text('drift')
    elif fault=='extra':(root/'source/extra.py').write_text('extra')
    elif fault=='symlink':(root/'source/link').symlink_to(root/'source'/WORKER)
    elif fault=='fifo':m.os.mkfifo(root/'source/fifo')
    elif fault=='emptydir':(root/'source/empty').mkdir()
    elif fault=='source_escape':v['source_files']['../escape.py']='1'*64
    elif fault=='python':Path(v['python_executable']).write_text('drift')
    put_json(root/'manifest.json',v);pin=hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest()
    with pytest.raises((ValueError,KeyError)):m.verify_manifest(root,pin)


def test_exact_child_argv_global_indices_and_exclusive_claim(admitted):
    m,root,_,pin=admitted
    assert m.child_argv(root,pin,4)==[m.sys.executable,'-B','-I',str(root/'source'/WORKER),'--campaign',str(root),'--manifest-sha',pin,'--cell','4']
    with pytest.raises(ValueError):m.child_argv(root,pin,True)
    (root/'claims').mkdir();claim=root/'claims/supervisor.json';m.write_once(claim,{'once':True})
    with pytest.raises(FileExistsError):m.write_once(claim,{'twice':True})


@pytest.mark.parametrize('free',[0,5234491391])
def test_full_block_reservation_before_claim(admitted,monkeypatch,free):
    m,root,_,pin=admitted;monkeypatch.setattr(m,'allocation_identity',lambda:{})
    monkeypatch.setattr(m,'quota_free',lambda:free)
    with pytest.raises(ValueError,match='quota'):m.supervise(root,pin)
    assert not(root/'claims/supervisor.json').exists()


def test_failed_child_stops_only_own_block_without_retry(admitted,monkeypatch):
    m,root,_,pin=admitted;calls=[]
    monkeypatch.setattr(m,'allocation_identity',lambda:{'job':'fake'});monkeypatch.setattr(m,'quota_free',lambda:10**12)
    class Child:
        pid=123;returncode=9
        def poll(self):return 9
    def spawn(argv,**kwargs):calls.append(argv);return Child()
    monkeypatch.setattr(m.subprocess,'Popen',spawn)
    result=m.supervise(root,pin)
    assert result['failed_cell']==4 and result['remaining_cells_not_attempted']==[5,6,7]
    assert result['status']=='FAILED_NO_RETRY' and calls==[m.child_argv(root,pin,4)]
    with pytest.raises((ValueError,FileExistsError)):m.supervise(root,pin)
    assert len(calls)==1


@pytest.mark.parametrize('reason',['TOTAL_WALL_LIMIT','CELL_WALL_LIMIT','CACHE_LIMIT','OUTPUT_LIMIT','QUOTA_FLOOR'])
def test_finite_caps_keep_failed_data(admitted,monkeypatch,reason):
    m,root,_,_=admitted;out,private=m._cell(root,4);out.mkdir();private.mkdir()
    monkeypatch.setattr(m,'quota_free',lambda:0 if reason=='QUOTA_FLOOR' else 10**12)
    if reason in ('CACHE_LIMIT','OUTPUT_LIMIT'):
        p=(private if reason=='CACHE_LIMIT' else out)/'kept'
        with p.open('wb') as f:f.truncate(m.LIMITS['cache_bytes' if reason=='CACHE_LIMIT' else 'output_bytes']+1)
    assert m.limit_reason(root,4,0,99 if reason=='TOTAL_WALL_LIMIT' else 7200,now=3601 if reason=='CELL_WALL_LIMIT' else 100)==reason


@pytest.fixture(scope='module')
def population_rows(tmp_path_factory):
    # Positive fixture comes from actual observer over pure tensor fakes, not physics.
    from tests.test_velocity_population_trace import fixture,rollout
    from src.tasks.hammer.rl.velocity_population_trace import attach_velocity_population_trace
    r,h,_=fixture(1024);h._cat.raw_constraints['joint_velocity_excess'].fill_(-1.)
    p=tmp_path_factory.mktemp('population-producer')/'actual.jsonl'
    with attach_velocity_population_trace(r,p,max_updates=1):rollout(r)
    first,final=[json.loads(x) for x in p.read_text().splitlines()]
    rows=[]
    for i in range(100):
        row=deepcopy(first);row['update']=i;row['common_step_counter']=(i+1)*24;rows.append(row)
    final['updates']=100;rows.append(final)
    return rows


def test_actual_population_schema_and_unknown_safety_accepted(population_rows):
    m=module();m.validate_population(population_rows,threshold=3.1415)


@pytest.mark.parametrize('fault',['empty','contentfree','scope','unknown','joint','threshold','fraction','probability','ema','mean','count','boolean','counter','winner','nonfinite','final','conservation'])
def test_population_rejects_incomplete_or_misleading_evidence(population_rows,fault):
    m=module();rows=deepcopy(population_rows);u=rows[0];v=u['velocity']
    if fault=='empty':rows=[]
    elif fault=='contentfree':rows=[{}]*101
    elif fault=='scope':u['scope']='TWO_WORLDS'
    elif fault=='unknown':u['exact_200ms_contact_window_safety']=True
    elif fault=='joint':v['joint_names'][0]='wrong'
    elif fault=='threshold':v['threshold_rad_s']=3.
    elif fault=='fraction':v['exceedance_policy_step_fraction_per_joint'][0]=.1
    elif fault=='probability':v['probability_max_per_joint'][0]=2.
    elif fault=='ema':v['ema_min_per_joint'][0]=2.
    elif fault=='mean':v['peak_rad_s_mean_per_joint'][0]=100.
    elif fault=='count':u['episodes_cumulative']['all_episode_starts']=-1
    elif fault=='boolean':u['worlds']=True
    elif fault=='counter':u['common_step_counter']=48
    elif fault=='winner':u['pressure_winner_policy_steps']['none']+=1
    elif fault=='nonfinite':v['raw_margin_max_per_joint'][0]=float('nan')
    elif fault=='final':rows[-1]['status']='FAILED_PARTIAL_EVIDENCE'
    else:rows[-1]['all_episode_starts']+=1
    with pytest.raises(ValueError):m.validate_population(rows,threshold=3.1415)


def artifacts(m,root,population_rows,index=4):
    out=root/'runs'/f'cell-{index:02d}';(out/'train').mkdir(parents=True);sha='1'*64
    marker=m.expected_pilot_identity(m.expected_cells(1)[index-4]['setting'])
    put_json(out/'initial-state.json',dict(cell=m.expected_cells(1)[index-4],phase='BEFORE_UPDATE_0_AND_FIRST_ROLLOUT',actual_counter=0,
        hashes={k:sha for k in m.COMMON_INITIAL_HASHES+('actor','critic')},initial_std=[float(x) for x in marker['initial_exploration_std']],
        contract={'spline_exploration_pilot':marker,'safety':{'cat_soft':{'limit':3.1415}}},
        initial_observations=dict(actor_sha256=sha,critic_shared43_sha256=sha,actor_shape=[1024,43],critic_shape=[1024,43])))
    for label in (0,24,49,99):
        p=out/'train'/f'model_{label}.pt';p.write_bytes(b'checkpoint'+str(label).encode())
        put_json(out/f'checkpoint-{label}-live.json',dict(iteration=label,common_step_counter=(label+1)*24,checkpoint_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),hashes={'actor':sha,'critic':sha}))
    (out/'training-trace.jsonl').write_bytes(b'\n'.join(encoded(trace_row(i)) for i in range(100))+b'\n')
    (out/'velocity-population.jsonl').write_bytes(b'\n'.join(encoded(x) for x in population_rows)+b'\n')
    return out


def test_final_artifacts_join_full_initial_marker_both_traces_and_checkpoints(admitted,population_rows):
    m,root,manifest,_=admitted;out=artifacts(m,root,population_rows)
    result=m.final_artifacts(root,4,manifest)
    assert result['updates']==100 and result['common_step_counter']==2400
    assert result['population_sha256']==hashlib.sha256((out/'velocity-population.jsonl').read_bytes()).hexdigest()


@pytest.mark.parametrize('fault',['empty_credit','empty_population','initial_marker','initial_shape','std','cuda_rng','checkpoint_counter','population_fifo','extra_checkpoint'])
def test_final_artifacts_fail_closed(admitted,population_rows,fault):
    m,root,manifest,_=admitted;out=artifacts(m,root,population_rows)
    if fault=='empty_credit':(out/'training-trace.jsonl').write_bytes(b'{}\n'*100)
    elif fault=='empty_population':(out/'velocity-population.jsonl').write_bytes(b'{}\n'*101)
    elif fault=='population_fifo':p=out/'velocity-population.jsonl';p.unlink();m.os.mkfifo(p)
    elif fault=='extra_checkpoint':(out/'train/model_1.pt').write_bytes(b'extra')
    elif fault=='checkpoint_counter':
        p=out/'checkpoint-99-live.json';v=json.loads(p.read_text());v['common_step_counter']=2399;put_json(p,v)
    else:
        p=out/'initial-state.json';v=json.loads(p.read_text())
        if fault=='initial_marker':v['contract']['spline_exploration_pilot']['setting']='fixed_nominal'
        elif fault=='initial_shape':v['initial_observations']['actor_shape']=[2,43]
        elif fault=='std':v['initial_std'][0]=.1
        else:v['hashes']['collection_cuda_rng']=None
        put_json(p,v)
    with pytest.raises(ValueError):m.final_artifacts(root,4,manifest)


def test_import_is_stdlib_only_and_does_not_run_or_submit():
    path=Path(__file__).resolve().parents[1]/WORKER
    code="import runpy,sys;runpy.run_path(sys.argv[1],run_name='pilot_import_probe');assert not any(x in sys.modules for x in ('torch','numpy','mjlab','rsl_rl'))"
    result=subprocess.run([sys.executable,'-B','-I','-c',code,str(path)],capture_output=True,text=True)
    assert result.returncode==0,result.stderr


def test_guard_identity_matches_actual_live_contract_all_four():
    from tests.test_spline_exploration_pilot_contract import pilot_env
    from src.tasks.hammer.rl.spline_exploration_pilot_contract import pilot_metadata
    m=module()
    for setting in m.PILOT_SETTINGS:assert encoded(m.expected_pilot_identity(setting))==encoded(pilot_metadata(pilot_env(setting)))


def test_success_runs_only_own_four_global_indices_with_reference_join(admitted,monkeypatch):
    m,root,manifest,pin=admitted;calls=[];identity={'job':'123'}
    monkeypatch.setattr(m,'allocation_identity',lambda:identity);monkeypatch.setattr(m,'quota_free',lambda:10**12)
    common={k:'1'*64 for k in m.COMMON_INITIAL_HASHES}
    artifact=dict(initial_hashes=common,initial_observations={'actor_sha256':'2'*64,'critic_shared43_sha256':'3'*64})
    monkeypatch.setattr(m,'final_artifacts',lambda *a:deepcopy(artifact))
    class Child:
        pid=123;returncode=0
        def poll(self):return 0
    def spawn(argv,**kwargs):
        index=int(argv[-1]);calls.append(index);out=root/'runs'/f'cell-{index:02d}';out.mkdir()
        put_json(out/'train-complete.json',dict(status='COMPLETE',manifest_sha256=pin,allocation=identity,artifacts=artifact))
        return Child()
    monkeypatch.setattr(m.subprocess,'Popen',spawn)
    result=m.supervise(root,pin)
    assert result['status']=='COMPLETE' and result['completed_cells']==[4,5,6,7] and calls==[4,5,6,7]
    assert result['remaining_cells_not_attempted']==[] and result['automatic_retry'] is False
    claim=json.loads((root/'claims/supervisor.json').read_text());assert claim['seed_slot']==1


@pytest.mark.parametrize('fault',['wrong_slot','parent_claim','allocation','parent_argv'])
def test_child_refuses_foreign_or_unowned_execution_before_claim_or_ml(admitted,monkeypatch,fault):
    m,root,manifest,pin=admitted;identity={'job':'123'}
    monkeypatch.setattr(m,'allocation_identity',lambda:identity)
    (root/'claims').mkdir()
    context=dict(schema='z1_exploration_pilot_supervisor_v1',supervisor_pid=m.os.getppid(),seed_slot=1,manifest_sha256=pin,allocation=identity)
    if fault=='parent_claim':context['supervisor_pid']+=1
    elif fault=='allocation':context['allocation']={'job':'other'}
    put_json(root/'claims/supervisor.json',context)
    # On macOS the proc identity check safely refuses; no real /proc/prctl needed.
    with pytest.raises((ValueError,FileNotFoundError)):
        m.run_cell(root,pin,0 if fault=='wrong_slot' else 4)
    assert not(root/'claims/cell-04.json').exists() and not(root/'runs/cell-04').exists()


@pytest.mark.parametrize('bad',['multi','missing','invalid_uuid'])
def test_one_allocated_gpu_identity_required(monkeypatch,bad):
    m=module();monkeypatch.setenv('SLURM_JOB_ID','123');monkeypatch.setenv('CUDA_VISIBLE_DEVICES','0')
    if bad=='multi':monkeypatch.setenv('CUDA_VISIBLE_DEVICES','0,1')
    if bad=='missing':monkeypatch.delenv('SLURM_JOB_ID')
    monkeypatch.setattr(m.subprocess,'run',lambda *a,**k:SimpleNamespace(returncode=0,stdout='GPU-invalid\n',stderr=''))
    with pytest.raises(ValueError):m.allocation_identity()


@pytest.mark.parametrize('kind',['symlink','fifo'])
def test_output_cache_special_paths_fail_closed(tmp_path,kind):
    m=module();p=tmp_path/'special'
    if kind=='symlink':p.symlink_to(tmp_path/'missing')
    else:m.os.mkfifo(p)
    with pytest.raises(ValueError):m.directory_bytes(tmp_path)


def test_helper_pin_is_checked_before_execution(tmp_path):
    m=module();worker=tmp_path/'z1_exploration_pilot_campaign.py';worker.write_bytes(Path(m.__file__).read_bytes())
    (tmp_path/'z1_credit_critic_campaign.py').write_text("raise AssertionError('tampered helper executed')")
    result=subprocess.run([sys.executable,'-B','-I',str(worker),'--help'],capture_output=True,text=True)
    assert result.returncode!=0 and 'stdlib guard helper source pin changed' in result.stderr
    assert 'AssertionError' not in result.stderr


def rebind(m,root,manifest):
    for key in ('root_approval','admission'):
        p=Path(manifest[key]['path']);put_json(p,dict(status='PASS',binding=m.admission_binding(manifest)))
        manifest[key]['sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
    put_json(root/'manifest.json',manifest)
    return hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest()


@pytest.mark.parametrize('deadline',[50,100,150,200])
@pytest.mark.parametrize('critic',['current','event'])
def test_all_eight_anchors_keep_exact_four_cell_seed_block(deadline,critic):
    m=module();cells=m.expected_cells(2,credit_deadline_ms=deadline,critic_mode=critic)
    assert len(cells)==4 and [c['index'] for c in cells]==[8,9,10,11]
    assert all(c['credit_deadline_ms']==deadline and c['critic_mode']==critic and c['seed']==2026102904 for c in cells)
    from src.tasks.hammer.rl.spline_exploration_pilot_contract import _identity
    from src.tasks.hammer.rl.spline_credit_critic_contract import experiment_identity
    for c in cells:
        actual=m.expected_pilot_identity(c['setting'],credit_deadline_ms=deadline,critic_mode=critic)
        assert actual==_identity(c['setting'],experiment_identity(deadline,critic))
        assert actual['critic_width']==(47 if critic=='event' else 43)


@pytest.mark.parametrize('fault',['missing','unknown_deadline','bool_deadline','unknown_critic','extra','mixed','binding'])
def test_anchor_refused_before_claims_unless_exact_bound_single_recipe(admitted,monkeypatch,fault):
    m,root,manifest,pin=admitted;monkeypatch.setattr(m,'allocation_identity',lambda:{})
    monkeypatch.setattr(m,'quota_free',lambda:10**12)
    if fault=='missing':manifest.pop('study_anchor')
    elif fault=='unknown_deadline':manifest['study_anchor']['credit_deadline_ms']=75
    elif fault=='bool_deadline':manifest['study_anchor']['credit_deadline_ms']=True
    elif fault=='unknown_critic':manifest['study_anchor']['critic_mode']='other'
    elif fault=='extra':manifest['study_anchor']['automatic_selection']=True
    elif fault=='mixed':manifest['cells'][1]['critic_mode']='event'
    else:manifest['study_anchor']={'credit_deadline_ms':100,'critic_mode':'event'};manifest['cells']=m.expected_cells(1,credit_deadline_ms=100,critic_mode='event')
    put_json(root/'manifest.json',manifest);pin=hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest()
    with pytest.raises((ValueError,KeyError)):m.supervise(root,pin)
    assert not(root/'claims/supervisor.json').exists()


def test_two_anchors_same_global_index_have_different_bound_approval_manifests(admitted):
    m,root,manifest,pin=admitted;old_binding=m.admission_binding(manifest)
    assert m.verify_manifest(root,pin)==manifest
    manifest['study_anchor']={'credit_deadline_ms':100,'critic_mode':'event'}
    manifest['cells']=m.expected_cells(1,**manifest['study_anchor'])
    new_pin=rebind(m,root,manifest)
    assert m.verify_manifest(root,new_pin)==manifest
    assert old_binding!=m.admission_binding(manifest)
    assert m.admission_binding(manifest)['study_anchor']==manifest['study_anchor']
    assert new_pin!=pin and manifest['cells'][0]['index']==4


def test_event_anchor_completion_requires_47_critic_and_declared_marker(admitted,population_rows):
    m,root,manifest,_=admitted;manifest['study_anchor']={'credit_deadline_ms':150,'critic_mode':'event'}
    manifest['cells']=m.expected_cells(1,**manifest['study_anchor']);rebind(m,root,manifest)
    out=artifacts(m,root,population_rows);p=out/'initial-state.json';initial=json.loads(p.read_text())
    initial['cell']=manifest['cells'][0]
    initial['contract']['spline_exploration_pilot']=m.expected_pilot_identity('vic_baseline',**manifest['study_anchor'])
    initial['initial_observations']['critic_shape']=[1024,47];put_json(p,initial)
    assert m.final_artifacts(root,4,manifest)['updates']==100
    initial['initial_observations']['critic_shape']=[1024,43];put_json(p,initial)
    with pytest.raises(ValueError,match='shape'):m.final_artifacts(root,4,manifest)
