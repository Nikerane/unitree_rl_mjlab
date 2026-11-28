"""Pure admission/supervision regressions; no jobs, GPU, ML or physical steps."""
import hashlib
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


WORKER = 'scripts/z1_credit_critic_campaign.py'


def module():
    name = 'scripts.z1_credit_critic_campaign'
    assert importlib.util.find_spec(name) is not None, 'finite campaign launch guard is missing'
    return importlib.import_module(name)


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def put_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded(value))


@pytest.fixture
def admitted(tmp_path, monkeypatch):
    m = module()
    quota = tmp_path / 'home'; root = quota / 'campaigns/z1-credit-critic-screen-fixture'
    source = root / 'source'; source.mkdir(parents=True)
    for name in ('runs','private','logs'): (root/name).mkdir()
    worker_body = Path(m.__file__).read_bytes()
    for name in m.CRITICAL_SOURCE:
        p = source / name; p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(worker_body if name == WORKER else ('source '+name).encode())
    python = quota / 'runtime/python'; python.parent.mkdir(parents=True)
    python.write_bytes(b'bounded fake executable'); python.chmod(0o700)
    runtime = {}; runtime_roles = {}
    for role, suffix in m.RUNTIME_SUFFIXES.items():
        p = quota / 'runtime' / suffix; p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(role); runtime[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
        runtime_roles[role] = str(p)
    assets = {}; asset_roles = {}
    for role in ('scene_xml', 'robot_xml'):
        p = quota / 'assets' / (role+'.xml'); p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('<mujoco/>'); assets[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest(); asset_roles[role] = str(p)
    manifest = dict(schema='z1_credit_critic_screen_v1', campaign_root=str(root), cells=m.expected_cells(),
                    source_files={str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*') if p.is_file()},
                    runtime_files=runtime, runtime_roles=runtime_roles, asset_files=assets, asset_roles=asset_roles,
                    python_executable=str(python), python_sha256=hashlib.sha256(python.read_bytes()).hexdigest(),
                    worker_sha256=hashlib.sha256(worker_body).hexdigest(), limits=dict(m.LIMITS))
    for key in ('root_approval', 'admission'):
        p = root / 'admission' / (key+'.json')
        put_json(p, dict(status='PASS', binding=m.admission_binding(manifest)))
        manifest[key] = dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    put_json(root/'manifest.json', manifest)
    monkeypatch.setattr(m, '__file__', str(source/WORKER))
    monkeypatch.setattr(m, 'QUOTA_ROOT', str(quota))
    monkeypatch.setattr(m.sys, 'executable', str(python))
    return m, root, manifest, hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest()


def test_exact_eight_cells_and_canonical_mapping_digest():
    m = module(); cells = m.expected_cells()
    assert len(cells)==8
    assert [(c['credit_deadline_ms'],c['critic_mode']) for c in cells] == [(d,k)for d in (50,100,150,200)for k in ('current','event')]
    assert all(c['index']==i and c['seed']==2026102901 and c['updates']==100 and c['worlds']==1024 and c['rollout_steps']==24 for i,c in enumerate(cells))
    assert m.mapping_digest({'b':2,'a':1}) == hashlib.sha256(b'{"a":1,"b":2}').hexdigest()


def test_manifest_guard_accepts_complete_bound_source_runtime_and_admission(admitted):
    m,root,manifest,pin=admitted
    assert m.verify_manifest(root,pin)==manifest


@pytest.mark.parametrize('bad',['pin','cell','cell_bool','deadline','limit','missing_approval','bad_status','binding'])
def test_manifest_refuses_changed_allocation_and_missing_or_unbound_admission(admitted,bad):
    m,root,value,pin=admitted
    if bad=='pin': pin='0'*64
    elif bad=='cell':value['cells'][0]['updates']=101
    elif bad=='cell_bool':value['cells'][1]['index']=True
    elif bad=='deadline':value['cells'][2]['credit_deadline_ms']=125
    elif bad=='limit':value['limits']['cell_wall_seconds']=3601
    elif bad=='missing_approval':value.pop('root_approval')
    else:
        key='admission';p=Path(value[key]['path']);data=json.loads(p.read_text())
        if bad=='bad_status':data['status']='PENDING'
        else:data['binding']['worker_sha256']='0'*64
        put_json(p,data);value[key]['sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
    if bad!='pin':put_json(root/'manifest.json',value);pin=hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest()
    with pytest.raises((ValueError,KeyError)):m.verify_manifest(root,pin)


@pytest.mark.parametrize('bad',['changed','extra','symlink','bytecode','fifo','empty_dir','runtime','role','asset','python','worker'])
def test_complete_source_and_external_identity_guard_fails_closed(admitted,bad):
    m,root,value,pin=admitted
    if bad=='changed':(root/'source/scripts/train.py').write_text('changed')
    elif bad=='extra':(root/'source/unhashed.py').write_text('unmapped')
    elif bad=='symlink':(root/'source/link.py').symlink_to(root/'source/scripts/train.py')
    elif bad=='bytecode':(root/'source/bad.pyc').write_bytes(b'cache')
    elif bad=='fifo':m.os.mkfifo(root/'source/pipe')
    elif bad=='empty_dir':(root/'source/unmapped-directory').mkdir()
    elif bad=='runtime':Path(next(iter(value['runtime_files']))).write_text('drift')
    elif bad=='asset':Path(next(iter(value['asset_files']))).write_text('drift')
    elif bad=='python':Path(value['python_executable']).write_text('drift')
    elif bad=='worker':(root/'source'/WORKER).write_text('drift')
    elif bad=='role':
        value['runtime_roles'].pop('torch');put_json(root/'manifest.json',value);pin=hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest()
    with pytest.raises(ValueError):m.verify_manifest(root,pin)


def test_claim_is_exclusive_and_parent_symlinks_are_refused(tmp_path):
    m=module();directory=tmp_path/'claims';directory.mkdir()
    claim=directory/'one.json';m.write_once(claim,{'status':'CLAIMED'})
    with pytest.raises(FileExistsError):m.write_once(claim,{'status':'REUSED'})
    link=tmp_path/'alias';link.symlink_to(directory,target_is_directory=True)
    with pytest.raises(ValueError):m.write_once(link/'other.json',{})
    assert json.loads(claim.read_text())=={'status':'CLAIMED'}


def test_child_command_admits_exact_python_B_I_invocation(admitted):
    m,root,_,pin=admitted
    assert m.child_argv(root,pin,3)==[m.sys.executable,'-B','-I',str(root/'source'/WORKER),'--campaign',str(root),'--manifest-sha',pin,'--cell','3']
    with pytest.raises(ValueError):m.child_argv(root,pin,True)


@pytest.mark.parametrize('missing',['job','visible','multi','uuid'])
def test_gpu_identity_refuses_missing_or_multiple_allocation(monkeypatch,missing):
    m=module();monkeypatch.setenv('SLURM_JOB_ID','123');monkeypatch.setenv('CUDA_VISIBLE_DEVICES','0')
    if missing=='job':monkeypatch.delenv('SLURM_JOB_ID')
    elif missing=='visible':monkeypatch.delenv('CUDA_VISIBLE_DEVICES')
    elif missing=='multi':monkeypatch.setenv('CUDA_VISIBLE_DEVICES','0,1')
    monkeypatch.setattr(m.subprocess,'run',lambda *a,**k:SimpleNamespace(returncode=0,stdout='GPU-not-an-uuid\n',stderr=''))
    with pytest.raises(ValueError):m.allocation_identity()


def trace_row(update):
    zero=[0.,0.]; action=[[0.]*13 for _ in range(2)]; joints=[[0.]*6 for _ in range(2)]
    constraints=dict(delta_velocity_per_joint=joints,delta_impulse_per_joint=joints,
        delta_velocity=zero,delta_impulse=zero,delta=zero,winner_constraint=[0,0],winner_joint=[-1,-1],
        lambda_per_joint=joints,active_limit_per_joint=[.2]*6,cap_utilization_per_joint=joints,
        raw_margin_per_joint=[[-.2]*6 for _ in range(2)],positive_margin_per_joint=joints)
    pre=dict(raw_reward=zero,reward_components={'accepted_spline_strike':zero,'cost':zero},
        accepted_credit_paid=zero,r_neg_raw_minus_positive=zero,
        r_neg_semantics='RAW_MINUS_POSITIVE_NOT_UNROUNDED_PRODUCER_LEDGER',r_pos=zero,delta=zero,
        native_reset=[False,False],timeout=[False,False],started=[False,False],contact_age_s=zero,
        unpaid_credit=zero,value_at_action=zero,latent_actions=action,executed_actions=action,
        distribution_mean=action,distribution_std=[[1.]*13 for _ in range(2)],constraints=constraints,
        constraint_status='OBSERVED_LIVE_PRE_RESET')
    stored=dict(values=zero,rewards_after_cat_and_bootstrap=zero,soft_dones=zero,hard_dones=[0,0],
        returns=zero,next_values=zero,raw_advantage=zero,td_residual=zero)
    return dict(schema='z1_credit_training_trace_v1',update=update,world_ids=[0,1],
        scope='FIXED_TWO_WORLDS_NOT_POPULATION_STATISTICS',gamma=.99,lam=.95,
        steps=[dict(step=i,pre_reset=pre,stored=stored) for i in range(24)],final_values=zero,
        executed_action_semantics='ACTION_MANAGER_INPUT_AFTER_WRAPPER_CLIP_NOT_MOTOR_TORQUE',
        storage_reward_semantics='ACTUAL_ALREADY_CAT_SCALED_AND_TIMEOUT_BOOTSTRAPPED',
        raw_advantage_semantics='RETURNS_MINUS_VALUES_BEFORE_ADVANTAGE_NORMALIZATION')


def artifacts(m,root,index=0):
    output=root/'runs'/f'cell-{index:02d}';train=output/'train';train.mkdir(parents=True)
    sha='1'*64
    put_json(output/'initial-state.json',dict(cell=m.expected_cells()[index],phase='BEFORE_UPDATE_0_AND_FIRST_ROLLOUT',actual_counter=0,hashes={k:sha for k in m.COMMON_INITIAL_HASHES+('critic',)},initial_observations=dict(actor_sha256=sha,critic_shared43_sha256=sha,actor_shape=[1024,43],critic_shape=[1024,43 if index%2==0 else 47])))
    for label in (0,24,49,99):
        p=train/f'model_{label}.pt';p.write_text('fake-checkpoint'+str(label))
        put_json(output/f'checkpoint-{label}-live.json',dict(iteration=label,common_step_counter=(label+1)*24,checkpoint_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),hashes={'actor':sha,'critic':sha}))
    with (output/'training-trace.jsonl').open('w')as f:
        for update in range(100):f.write(encoded(trace_row(update)).decode()+'\n')
    return output


def test_completion_requires_counter_digest_initial_state_and_full_trace(admitted):
    m,root,_,_=admitted;output=artifacts(m,root)
    result=m.final_artifacts(root,0)
    assert result['updates']==100 and result['common_step_counter']==2400
    assert result['checkpoint_sha256']['model_99.pt']==hashlib.sha256((output/'train/model_99.pt').read_bytes()).hexdigest()


@pytest.mark.parametrize('bad',['counter','digest','initial','trace','missing_model'])
def test_completion_cannot_be_forged_by_final_checkpoint_filename(admitted,bad):
    m,root,_,_=admitted;output=artifacts(m,root)
    if bad in ('counter','digest'):
        p=output/'checkpoint-99-live.json';v=json.loads(p.read_text());v['common_step_counter'if bad=='counter'else'checkpoint_sha256']=2399 if bad=='counter'else'0'*64;put_json(p,v)
    elif bad=='initial':(output/'initial-state.json').unlink()
    elif bad=='trace':(output/'training-trace.jsonl').write_text('{}\n')
    else:(output/'train/model_99.pt').unlink()
    with pytest.raises((ValueError,FileNotFoundError)):m.final_artifacts(root,0)


@pytest.mark.parametrize('reason',['OUTPUT_LIMIT','CACHE_LIMIT','QUOTA_FLOOR','CELL_WALL_LIMIT','TOTAL_WALL_LIMIT'])
def test_finite_monitor_caps(admitted,monkeypatch,reason):
    m,root,_,_=admitted
    monkeypatch.setattr(m,'quota_free',lambda:10**12)
    if reason=='QUOTA_FLOOR':monkeypatch.setattr(m,'quota_free',lambda:m.LIMITS['quota_floor_bytes']-1)
    elif reason in ('OUTPUT_LIMIT','CACHE_LIMIT'):
        p=root/('runs/cell-00/big'if reason=='OUTPUT_LIMIT'else'private/cell-00/big');p.parent.mkdir(parents=True)
        with p.open('wb')as f:f.truncate(m.LIMITS['output_bytes'if reason=='OUTPUT_LIMIT'else'cache_bytes']+1)
    now=3601 if reason=='CELL_WALL_LIMIT' else 100
    deadline=99 if reason=='TOTAL_WALL_LIMIT' else 10800
    assert m.limit_reason(root,0,0,deadline,now=now)==reason


def test_supervisor_stops_after_one_failed_child_without_retry(admitted,monkeypatch):
    m,root,_,pin=admitted;calls=[]
    identity=dict(slurm_job_id='123',gpu_uuid='GPU-11111111-2222-3333-4444-555555555555',cuda_visible_devices='0',hostname='testhost')
    monkeypatch.setattr(m,'allocation_identity',lambda:identity)
    monkeypatch.setattr(m,'quota_free',lambda:10**12)
    class FailedChild:
        pid=98765;returncode=7
        def poll(self):return self.returncode
        def wait(self,timeout=None):return self.returncode
    def spawn(argv,**kwargs):calls.append(argv);return FailedChild()
    monkeypatch.setattr(m.subprocess,'Popen',spawn)
    result=m.supervise(root,pin)
    assert result['status']=='FAILED_NO_RETRY' and result['completed_cells']==[]
    assert result['failed_cell']==0 and result['remaining_cells_not_attempted']==list(range(1,8))
    assert calls==[m.child_argv(root,pin,0)]
    assert (root/'claims/supervisor.json').is_file()
    with pytest.raises((ValueError,FileExistsError)):m.supervise(root,pin)
    assert len(calls)==1


def test_fast_successful_exit_still_checks_caps_before_completion(admitted,monkeypatch):
    m,root,_,pin=admitted
    identity=dict(slurm_job_id='123',gpu_uuid='GPU-11111111-2222-3333-4444-555555555555',cuda_visible_devices='0',hostname='testhost')
    monkeypatch.setattr(m,'allocation_identity',lambda:identity)
    monkeypatch.setattr(m,'quota_free',lambda:10**12)
    class FastExit:
        pid=98765;returncode=0
        def poll(self):return 0
    def spawn(argv,**kwargs):
        p=root/'runs/cell-00/overflow';p.parent.mkdir()
        with p.open('wb')as f:f.truncate(m.LIMITS['output_bytes']+1)
        return FastExit()
    monkeypatch.setattr(m.subprocess,'Popen',spawn)
    result=m.supervise(root,pin)
    terminal=json.loads((root/'logs/cell-00-terminal.json').read_text())
    assert result['status']=='FAILED_NO_RETRY' and terminal['reason']=='OUTPUT_LIMIT'


def test_trace_special_file_is_refused_before_blocking(admitted,monkeypatch):
    m,root,_,_=admitted;out=artifacts(m,root)
    path=out/'training-trace.jsonl';path.unlink();m.os.mkfifo(path)
    original=Path.open
    def safe_spy(self,*args,**kwargs):
        if self==path:raise AssertionError('unsafe blocking trace open reached')
        return original(self,*args,**kwargs)
    monkeypatch.setattr(Path,'open',safe_spy)
    # An O_NONBLOCK regular-file guard must refuse before file iteration begins.
    with pytest.raises(ValueError,match='regular'):m.final_artifacts(root,0)


@pytest.mark.parametrize('bad',['cuda_rng','actor_observation','critic_observation','shape'])
def test_completion_requires_cuda_and_initial_observation_fingerprints(admitted,bad):
    m,root,_,_=admitted;out=artifacts(m,root)
    p=out/'initial-state.json';v=json.loads(p.read_text())
    if bad=='cuda_rng':v['hashes']['collection_cuda_rng']=None
    elif bad=='actor_observation':v['initial_observations'].pop('actor_sha256')
    elif bad=='critic_observation':v['initial_observations'].pop('critic_shared43_sha256')
    else:v['initial_observations']['actor_shape']=[1,43]
    put_json(p,v)
    with pytest.raises(ValueError):m.final_artifacts(root,0)


def test_loaded_runtime_and_source_origins_are_bound(admitted):
    m,root,value,_=admitted
    loaded={m.RUNTIME_MODULES[role]:SimpleNamespace(__file__=path) for role,path in value['runtime_roles'].items()}
    loaded['src.tasks.hammer.rl.runner']=SimpleNamespace(__file__=str(root/'source/src/tasks/hammer/rl/runner.py'))
    m.verify_import_origins(value,root/'source',modules=loaded)
    loaded['torch']=SimpleNamespace(__file__=str(root/'wrong/torch/__init__.py'))
    with pytest.raises(ValueError,match='runtime'):m.verify_import_origins(value,root/'source',modules=loaded)
    loaded['torch']=SimpleNamespace(__file__=value['runtime_roles']['torch'])
    loaded['src.tasks.hammer.rl.runner']=SimpleNamespace(__file__=value['runtime_roles']['torch'])
    with pytest.raises(ValueError,match='source'):m.verify_import_origins(value,root/'source',modules=loaded)


def test_cache_monitor_survives_entry_removed_after_listing(tmp_path, monkeypatch):
    m=module(); stable=tmp_path/'stable'; stable.write_bytes(b'12345'); gone=tmp_path/'gone'
    original=Path.rglob
    monkeypatch.setattr(Path,'rglob',lambda p,pattern:iter([stable,gone]) if p==tmp_path else original(p,pattern))
    monkeypatch.setattr(m.os,'walk',lambda *a,**k:iter([(str(tmp_path),[],['stable','gone'])]))
    assert m.directory_bytes(tmp_path)==5


@pytest.mark.parametrize('kind',['symlink','fifo'])
def test_cache_monitor_still_refuses_special_entries(tmp_path,kind):
    m=module(); p=tmp_path/'bad'
    if kind=='symlink':p.symlink_to(tmp_path/'missing')
    else:m.os.mkfifo(p)
    with pytest.raises(ValueError):m.directory_bytes(tmp_path)


def test_empty_trace_steps_cannot_complete(admitted):
    m,root,_,_=admitted; output=artifacts(m,root); path=output/'training-trace.jsonl'
    rows=[json.loads(x) for x in path.read_text().splitlines()]
    rows[0]['steps']=[{}]*24
    path.write_bytes(b'\n'.join(encoded(r) for r in rows)+b'\n')
    with pytest.raises(ValueError):m.final_artifacts(root,0)


@pytest.mark.parametrize('bad',['order','bool_step','pre','stored','actions','std','limits','constraints','ledger','join','nonfinite','worlds'])
def test_trace_requires_real_collection_and_storage_schema(bad):
    m=module(); row=json.loads(encoded(trace_row(0))); step=row['steps'][0]; pre=step['pre_reset']
    if bad=='order':step['step']=1
    elif bad=='bool_step':step['step']=False
    elif bad=='pre':del step['pre_reset']
    elif bad=='stored':del step['stored']['td_residual']
    elif bad=='actions':pre['executed_actions']=[[0.]*12]*2
    elif bad=='std':pre['distribution_std'][0][0]=0.
    elif bad=='limits':pre['constraints']['active_limit_per_joint']=[[.2]*6]*2
    elif bad=='constraints':pre['constraint_status']='UNKNOWN_NO_CAT_HOOK'
    elif bad=='ledger':del pre['reward_components']['accepted_spline_strike']
    elif bad=='join':step['stored']['values']=[1.,0.]
    elif bad=='nonfinite':pre['raw_reward'][0]=float('inf')
    else:row['world_ids']=[False,True]
    with pytest.raises(ValueError):m.validate_trace(row,0)


@pytest.mark.parametrize('value',['GPU-12345678-1234-1234-1234-123456789abc','12345678-1234-1234-1234-123456789abc',bytes.fromhex('12345678123412341234123456789abc')])
def test_actual_torch_device_is_bound_to_allocated_uuid(value):
    m=module();cuda=SimpleNamespace(is_available=lambda:True,device_count=lambda:1,current_device=lambda:0,get_device_properties=lambda i:SimpleNamespace(uuid=value))
    assert m.verify_cuda_device(SimpleNamespace(cuda=cuda),{'gpu_uuid':'GPU-12345678-1234-1234-1234-123456789abc'})['logical_device']==0


@pytest.mark.parametrize('bad',['uuid','missing','count','index','unavailable'])
def test_actual_torch_device_refuses_unbound_device(bad):
    m=module();cuda=SimpleNamespace(is_available=lambda:bad!='unavailable',device_count=lambda:2 if bad=='count' else 1,current_device=lambda:1 if bad=='index' else 0,get_device_properties=lambda i:SimpleNamespace(uuid=None if bad=='missing' else 'GPU-00000000-1234-1234-1234-123456789abc'))
    with pytest.raises(ValueError):m.verify_cuda_device(SimpleNamespace(cuda=cuda),{'gpu_uuid':'GPU-12345678-1234-1234-1234-123456789abc'})


def test_cache_monitor_uses_single_observed_stat_when_file_disappears(tmp_path,monkeypatch):
    m=module(); p=tmp_path/'cache';p.write_bytes(b'12345');original=Path.lstat
    def vanish(path,*a,**k):
        info=original(path,*a,**k)
        if path==p:p.unlink()
        return info
    monkeypatch.setattr(Path,'lstat',vanish)
    assert m.directory_bytes(tmp_path)==5


def test_cache_monitor_does_not_hide_permission_errors(tmp_path,monkeypatch):
    m=module();p=tmp_path/'cache';p.write_bytes(b'1');original=Path.lstat
    def refused(path,*a,**k):
        if path==p:raise PermissionError('test permission refusal')
        return original(path,*a,**k)
    monkeypatch.setattr(Path,'lstat',refused)
    with pytest.raises(PermissionError):m.directory_bytes(tmp_path)


def test_child_enters_private_working_directory_before_ml_import(admitted,monkeypatch):
    m,root,_,pin=admitted;parent=123;identity={'gpu_uuid':'GPU-12345678-1234-1234-1234-123456789abc'}
    private=root/'private/cell-00';private.mkdir()
    for key in m.CACHE_KEYS:
        p=private/key.lower();p.mkdir();monkeypatch.setenv(key,str(p))
    put_json(root/'claims/supervisor.json',dict(supervisor_pid=parent,manifest_sha256=pin,allocation=identity))
    monkeypatch.setattr(m,'allocation_identity',lambda:identity);monkeypatch.setattr(m,'quota_free',lambda:10**12)
    monkeypatch.setattr(m.os,'getppid',lambda:parent);monkeypatch.setattr(m.sys,'platform','linux')
    monkeypatch.setattr(m.ctypes,'CDLL',lambda _:SimpleNamespace(prctl=lambda *a:0))
    original=Path.read_bytes
    def proc(path):
        if path==Path('/proc/123/cmdline'):
            return b'\0'.join(x.encode() for x in m.child_argv(root,pin,0)[:-2]+['--supervise'])+b'\0'
        return original(path)
    monkeypatch.setattr(Path,'read_bytes',proc);seen=[]
    def stop(path):seen.append(path);raise RuntimeError('STOP_BEFORE_ML')
    monkeypatch.setattr(m.os,'chdir',stop)
    with pytest.raises(RuntimeError,match='STOP_BEFORE_ML'):m.run_cell(root,pin,0)
    assert seen==[private]
    assert (root/'runs/cell-00/failure.json').is_file()


class TorchCudaUUID:
    """Actual _CUuuid surface: 16-byte property plus canonical string conversion."""
    def __init__(self,value):self.bytes=value
    def __str__(self):return '12345678-1234-1234-1234-123456789abc'


def test_actual_torch_uuid_object_is_bound_without_requiring_string_type():
    m=module();value=TorchCudaUUID(bytes.fromhex('12345678123412341234123456789abc'))
    cuda=SimpleNamespace(is_available=lambda:True,device_count=lambda:1,current_device=lambda:0,get_device_properties=lambda i:SimpleNamespace(uuid=value))
    assert m.verify_cuda_device(SimpleNamespace(cuda=cuda),{'gpu_uuid':'GPU-12345678-1234-1234-1234-123456789abc'})['gpu_uuid']=='GPU-12345678-1234-1234-1234-123456789abc'


@pytest.mark.parametrize('value',[TorchCudaUUID(b'short'),TorchCudaUUID(None),object(),None,TorchCudaUUID(bytes(16))])
def test_torch_uuid_object_missing_invalid_or_mismatched_refused(value):
    m=module();cuda=SimpleNamespace(is_available=lambda:True,device_count=lambda:1,current_device=lambda:0,get_device_properties=lambda i:SimpleNamespace(uuid=value))
    with pytest.raises(ValueError):m.verify_cuda_device(SimpleNamespace(cuda=cuda),{'gpu_uuid':'GPU-12345678-1234-1234-1234-123456789abc'})


@pytest.mark.parametrize('first,second',[(0,1),(1,2)])
def test_actual_hook_violation_telemetry_matches_strict_trace_schema(first,second):
    """Real pure hook calls cover velocity winner, impulse winner and a tie."""
    import torch
    from tests.test_cat_soft_hook import _env, _ihook, ACTIVE
    qv=torch.zeros(3,6);qv[:,0]=torch.tensor([1.,.25,.5])
    impulse=torch.zeros(3,6);impulse[:,0]=torch.tensor([1.25,2.,1.5])
    env=_env(qv,torch.zeros(3,len(ACTIVE)),impulse=impulse)
    hook=_ihook(imp_max_p=.5,imp_seed=.1,imp_limit=torch.ones(6),use_vel=True,tau=0.)
    hook._limit=0.;hook(env);actual=hook.constraint_telemetry()
    assert actual['winner_constraint'].tolist()==[1,2,3]
    assert actual['winner_joint'].tolist()==[0,0,-1]
    assert actual['delta_velocity'].tolist()==[.5,.125,.25]
    assert actual['delta_impulse'].tolist()==[.125,.5,.25]
    row=trace_row(0)
    for step in row['steps']:
        telemetry={k:(v if k=='active_limit_per_joint' else v[[first,second]]).tolist() for k,v in actual.items()}
        step['pre_reset']['constraints']=telemetry
        step['pre_reset']['delta']=telemetry['delta'];step['stored']['soft_dones']=telemetry['delta']
    module().validate_trace(row,0)


@pytest.mark.parametrize('container',[list,tuple])
def test_actual_torch_uuid_vector_of_uint8_representation(container):
    m=module();value=TorchCudaUUID(container(bytes.fromhex('12345678123412341234123456789abc')))
    cuda=SimpleNamespace(is_available=lambda:True,device_count=lambda:1,current_device=lambda:0,get_device_properties=lambda i:SimpleNamespace(uuid=value))
    assert m.verify_cuda_device(SimpleNamespace(cuda=cuda),{'gpu_uuid':'GPU-12345678-1234-1234-1234-123456789abc'})['gpu_uuid']=='GPU-12345678-1234-1234-1234-123456789abc'


@pytest.mark.parametrize('raw',[[0]*15,[0]*17,[True]+[0]*15,[-1]+[0]*15,[256]+[0]*15,[0.]+[0]*15,['0']+[0]*15])
def test_torch_uuid_vector_refuses_invalid_length_or_non_uint8(raw):
    m=module();value=TorchCudaUUID(raw)
    cuda=SimpleNamespace(is_available=lambda:True,device_count=lambda:1,current_device=lambda:0,get_device_properties=lambda i:SimpleNamespace(uuid=value))
    with pytest.raises(ValueError):m.verify_cuda_device(SimpleNamespace(cuda=cuda),{'gpu_uuid':'GPU-12345678-1234-1234-1234-123456789abc'})


def test_repaired_cache_budget_covers_observed_failed_cache_and_remains_bounded(admitted,monkeypatch):
    m,root,_,_=admitted;monkeypatch.setattr(m,'quota_free',lambda:10**12)
    p=root/'private/cell-00/cache';p.parent.mkdir(parents=True)
    with p.open('wb') as f:f.truncate(339074102)
    assert m.limit_reason(root,0,0,20000,now=100) is None
    with p.open('wb') as f:f.truncate(1024**3+1)
    assert m.limit_reason(root,0,0,20000,now=100)=='CACHE_LIMIT'
    assert m.LIMITS==dict(output_bytes=96*1024**2,cache_bytes=1024**3,
        quota_floor_bytes=512*1024**2,cell_wall_seconds=3600,total_wall_seconds=14400)


@pytest.mark.parametrize('free',[9932111871,-1])
def test_full_eight_cell_reservation_is_required_before_supervisor_claim(admitted,monkeypatch,free):
    m,root,_,pin=admitted
    monkeypatch.setattr(m,'allocation_identity',lambda:{'gpu_uuid':'GPU-test'})
    monkeypatch.setattr(m,'quota_free',lambda:free)
    with pytest.raises(ValueError,match='quota cannot reserve full eight-cell allowance'):m.supervise(root,pin)
    assert not (root/'claims/supervisor.json').exists()
    assert not (root/'supervisor-result.json').exists()
    assert m.LIMITS['quota_floor_bytes']+8*(m.LIMITS['output_bytes']+m.LIMITS['cache_bytes'])==9932111872


def test_exact_full_eight_cell_reservation_reaches_fresh_supervisor_claim(admitted,monkeypatch):
    m,root,_,pin=admitted;seen=[]
    monkeypatch.setattr(m,'allocation_identity',lambda:{'gpu_uuid':'GPU-test'})
    monkeypatch.setattr(m,'quota_free',lambda:9932111872)
    def before_claim(path,record):
        seen.append(path)
        raise RuntimeError('STOP_BEFORE_EXCLUSIVE_CLAIM_WRITE')
    monkeypatch.setattr(m,'write_once',before_claim)
    with pytest.raises(RuntimeError,match='STOP_BEFORE_EXCLUSIVE_CLAIM_WRITE'):m.supervise(root,pin)
    assert seen==[root/'claims/supervisor.json']
    assert not (root/'claims/supervisor.json').exists()
