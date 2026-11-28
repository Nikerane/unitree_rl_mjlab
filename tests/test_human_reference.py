"""CPU integration for explicit human-reference tasks; no simulation or learning."""
from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.tasks.hammer.mdp import human_reference as human
from src.tasks.hammer.config.z1.human_reference_cfg import human_env_cfg
from src.tasks.hammer.config.z1.spline_exploration038_cfg import exploration_env_cfg
from tests.test_spline_speed_variants import config_value


@pytest.mark.parametrize('reference_id', human.REFERENCE_IDS)
def test_human_config_changes_only_reference_and_declared_start(reference_id):
    actual = human_env_cfg(play=False, reference_id=reference_id)
    baseline = exploration_env_cfg(play=False, setting='independent')
    assert actual.events['sample_strike_route_signs'].func is human.reset_human_reference
    assert actual.events['reset_strike_route_joints'].func is human.reset_human_joints
    for group in ('actor', 'critic'):
        terms = actual.observations[group].terms
        assert terms['strike_phase'].func is human.human_phase
        assert terms['strike_ref_error'].func is human.human_error
        for name in ('strike_phase', 'strike_ref_error'):
            assert terms[name].params['reference_id'] == reference_id
            terms[name] = deepcopy(baseline.observations[group].terms[name])
    for name in ('sample_strike_route_signs', 'reset_strike_route_joints'):
        actual.events[name] = deepcopy(baseline.events[name])
    # Includes reward implementations/weights, constraints, action mapping,
    # clocks, event critic fields, horizon, sensors, controller configuration.
    assert config_value(asdict(actual)) == config_value(asdict(baseline))


@pytest.mark.parametrize('demo,start,apex,end', [(22,110,124,151),(20,153,174,191)])
def test_packaged_windows_have_exact_shared_downward_tail_and_independent_copies(demo,start,apex,end):
    full, down = human.reference_spec(f'U{demo}'), human.reference_spec(f'D{demo}')
    assert full['source_frames'] == list(range(start,end+1))
    assert down['source_frames'] == list(range(apex,end+1))
    assert down['points_m'] == full['points_m'][apex-start:]
    np.testing.assert_array_equal(full['points_m'][-1], [.5,0.,.102])
    assert full['start_q_rad'] != down['start_q_rad']
    assert full['scale'] == down['scale'] == 1.
    assert len(full['data_sha256']) == 64
    assert full['source_sha256'] == down['source_sha256']
    assert human.reference_identity(f'D{demo}') != human.reference_identity(f'U{demo}')
    full['points_m'][0][0] = -999.
    full['start_q_rad'][0] = -999.
    assert human.reference_spec(f'U{demo}')['points_m'][0][0] != -999.
    assert human.reference_spec(f'U{demo}')['start_q_rad'][0] != -999.


def observation_env(reference_id, batch=3):
    cfg = human_env_cfg(play=False, reference_id=reference_id)
    spec = human.reference_spec(reference_id)
    head = torch.tensor(spec['points_m'][0],dtype=torch.float32).repeat(batch,1)
    nail = torch.tensor(spec['points_m'][-1],dtype=torch.float32).repeat(batch,1)
    writes = []
    def write(q,velocity,*,joint_ids,env_ids):
        writes.append((q.clone(),velocity.clone(),deepcopy(joint_ids),env_ids.clone()))
    robot = SimpleNamespace(data=SimpleNamespace(site_pos_w=head[:,None]),write_joint_state_to_sim=write)
    env = SimpleNamespace(cfg=cfg,device='cpu',num_envs=batch,
        episode_length_buf=torch.zeros(batch,dtype=torch.long),
        scene={'robot':robot,'nail_block':SimpleNamespace(data=SimpleNamespace(site_pos_w=nail[:,None]))})
    for group in ('actor','critic'):
        for name in ('strike_phase','strike_ref_error'):
            params=cfg.observations[group].terms[name].params
            params['robot_cfg'].site_ids=[0];params['nail_cfg'].site_ids=[0]
    cfg.events['reset_strike_route_joints'].params['asset_cfg'].joint_ids=list(range(6))
    return env,head,writes


@pytest.mark.parametrize('reference_id', human.REFERENCE_IDS)
def test_reset_and_observation_callbacks_use_selected_pose_zero_velocity_and_subset(reference_id):
    env,head,writes=observation_env(reference_id)
    ids=torch.tensor([0,2]);event=env.cfg.events['reset_strike_route_joints']
    human.reset_human_reference(env,ids,reference_id=reference_id)
    human.reset_human_joints(env,ids,**event.params)
    q,vel,joints,selected=writes[-1]
    torch.testing.assert_close(q,torch.tensor(human.reference_spec(reference_id)['start_q_rad']).expand(2,-1))
    assert torch.equal(vel,torch.zeros(2,6)) and joints==list(range(6))
    assert torch.equal(selected,ids)
    params=env.cfg.observations['actor'].terms['strike_phase'].params
    phase=human.human_phase(env,**params);error=human.human_error(env,**params)
    assert phase.shape==(3,1) and error.shape==(3,3)
    assert phase.eq(0).all() and torch.isfinite(error).all()
    assert human.get_human_reference(env,reference_id) is env._strike_reference
    other='U22' if reference_id!='U22' else 'D22'
    with pytest.raises(ValueError):human.get_human_reference(env,other)
    env.episode_length_buf[:]=1
    ref=env._strike_reference
    before=ref._anchored.clone()
    human.reset_human_reference(env,ids,reference_id=reference_id)
    assert not ref._anchored[ids].any() and ref._anchored[1]==before[1]


def metadata_env(reference_id='U22'):
    from tests.test_exploration038_contract import live_env
    env=live_env('independent')
    del env._strike_reference
    env.cfg=human_env_cfg(play=False,reference_id=reference_id)
    from src.tasks.hammer.rl.impact_speed_wrapper import configure_impact_speed_controller
    configure_impact_speed_controller(env.cfg,sampled_pd500=True,gain_mode='variable')
    env.observation_manager.get_term_cfg=lambda group,name:env.cfg.observations[group].terms[name]
    env.event_manager=SimpleNamespace(cfg=deepcopy(env.cfg.events),get_term_cfg=lambda name:env.cfg.events[name])
    human.get_human_reference(env,reference_id)
    return env


@pytest.mark.parametrize('reference_id',human.REFERENCE_IDS)
def test_human_live_identity_reuses_exact_038_event_models_and_observation_widths(reference_id):
    from src.tasks.hammer.rl.exploration038_contract import metadata038,observation_metadata038
    env=metadata_env(reference_id)
    assert human.human_metadata(env)==human.reference_identity(reference_id)
    base=metadata038(env)
    observations=observation_metadata038(env,base)
    assert observations['observation_widths']=={'actor':43,'critic':47}
    assert base['setting']=='independent'


@pytest.mark.parametrize('fault',['id','points','overshoot','width','lookahead','segments',
    'obs_reference','obs_function','obs_extra','reset_reference','reset_function'])
def test_human_metadata_rejects_changed_geometry_or_task_binding(fault):
    env=metadata_env()
    ref=env._strike_reference
    obs=env.cfg.observations['actor'].terms['strike_phase']
    joint=env.cfg.events['reset_strike_route_joints']
    if fault=='id':ref.reference_id='D22'
    elif fault=='points':ref.original_points[0,0]+=.01
    elif fault=='overshoot':ref.overshoot=.03
    elif fault=='width':ref.axis_tol=.02
    elif fault=='lookahead':ref.lookahead_m=.02
    elif fault=='segments':ref.motion_budget_multiplier=2.
    elif fault=='obs_reference':obs.params['reference_id']='D22'
    elif fault=='obs_function':obs.func=lambda *args:None
    elif fault=='obs_extra':obs.params['extra']=1
    elif fault=='reset_reference':joint.params['reference_id']='D22'
    else:joint.func=lambda *args:None
    with pytest.raises(ValueError):human.human_metadata(env)


def test_checkpoint_rejects_old_quintic_wrong_demo_window_and_corrupted_human_identity():
    from src.tasks.hammer.rl.exploration038_contract import MARKER,identity
    from src.tasks.hammer.rl.impact_speed_contract import validate_impact_speed_metadata
    expected={'schema_version':'impact_speed_v1',MARKER:identity('independent'),
        'human_reference':human.reference_identity('U22')}
    validate_impact_speed_metadata(deepcopy(expected),expected)
    old=deepcopy(expected);old.pop('human_reference')
    different=deepcopy(expected);different['human_reference']=human.reference_identity('D22')
    wrong_demo=deepcopy(expected);wrong_demo['human_reference']=human.reference_identity('U20')
    corrupt=deepcopy(expected);corrupt['human_reference']['data_sha256']='0'*64
    for saved in [old,different,wrong_demo,corrupt]:
        with pytest.raises(ValueError):validate_impact_speed_metadata(saved,expected)
    with pytest.raises(ValueError):validate_impact_speed_metadata(expected,old)


def test_all_twelve_training_configs_build_without_calling_trainer(monkeypatch):
    from scripts import train,z1_exploration038 as entry
    def forbidden(*args,**kwargs):raise AssertionError('training is not a configuration check')
    monkeypatch.setattr(train,'run_train',forbidden)
    for reference_id in human.REFERENCE_IDS:
        for index,seed in enumerate(entry.SEEDS):
            task,cfg=entry.build_train_config(index,reference_id=reference_id)
            assert task.endswith('-'+reference_id)
            assert cfg.env.seed==cfg.agent.seed==seed
            assert cfg.env.scene.num_envs==entry.WORLDS
            assert cfg.agent.max_iterations==entry.UPDATES
            assert cfg.sampled_pd500 and cfg.sampled_pd500_gain_mode=='variable'
            assert cfg.speed_bounds==(1.,1.5) and cfg.speed_cost==.8493676
            assert cfg.speed_mode=='policy' and cfg.agent.resume is False
            assert cfg.env.events['sample_strike_route_signs'].params['reference_id']==reference_id
    for bad in [-1,3,True]:
        with pytest.raises(ValueError):entry.build_train_config(bad,reference_id='U22')


@pytest.mark.parametrize('reference_id', ['U22','U20'])
def test_existing_progress_reward_credits_ascent_and_has_one_episode_budget(reference_id):
    from src.tasks.hammer.mdp.spline_curriculum import SplineProgressReward
    env,head,_=observation_env(reference_id)
    env.step_dt=.02
    env._hammer_first_strike=SimpleNamespace(started=torch.zeros(env.num_envs,dtype=torch.bool))
    params=env.cfg.observations['actor'].terms['strike_phase'].params
    human.human_phase(env,**params)
    reward=SplineProgressReward(None,env)
    spec=human.reference_spec(reference_id)
    apex=human.reference_spec('D'+reference_id[1:])['source_frames'][0]
    paid=torch.zeros(env.num_envs)
    ascent_paid=None
    for point,frame in zip(spec['points_m'][1:],spec['source_frames'][1:]):
        head[:]=torch.tensor(point)
        env.episode_length_buf+=1
        human.human_phase(env,**params)
        paid+=reward(env,robot_cfg=params['robot_cfg'])*env.step_dt
        assert reward(env,robot_cfg=params['robot_cfg']).eq(0).all()
        if frame==apex:ascent_paid=paid.clone()
    assert ascent_paid is not None and ascent_paid.gt(0).all()
    torch.testing.assert_close(paid,torch.ones_like(paid),atol=2e-5,rtol=0)


@pytest.mark.parametrize('reference_id',human.REFERENCE_IDS)
def test_full_metadata_builder_uses_real_human_branch_with_synthetic_lower_plant(monkeypatch,reference_id):
    from src.tasks.hammer.rl import impact_speed_contract as contract,runner
    from src.tasks.hammer.mdp.impact_speed import ImpactSpeedAction,ImpactSpeedState,ImpactSpeedCost
    from src.tasks.hammer.rl.exploration038_contract import MARKER,identity
    env=metadata_env(reference_id)
    speed=object.__new__(ImpactSpeedAction)
    speed.cfg=SimpleNamespace(bounds=(1.,1.5),mode='policy')
    speed.state=ImpactSpeedState(env.num_envs,'cpu',(1.,1.5),'policy')
    terms={'strike_speed':speed,'joint_position':SimpleNamespace(action_dim=6)}
    env.action_manager=SimpleNamespace(active_terms=('joint_position','joint_stiffness','strike_speed'),
        action_term_dim=[6,6,1],total_action_dim=13,get_term=lambda name:terms[name])
    cost=deepcopy(env.cfg.rewards['speed_goal']);cost.func=ImpactSpeedCost(cost,env)
    prior=env.reward_manager.get_term_cfg
    env.reward_manager.get_term_cfg=lambda name:cost if name=='speed_goal' else prior(name)
    # Physical-bank identity is covered by unchanged native tests. Keep the
    # new human/reference physical-treatment builder itself real here.
    monkeypatch.setattr(runner,'_joint_position_metadata',lambda e,p,**kw:
        dict(run_path=p,fixed_actuator_signature=[],action_term='joint_position',**kw['observation_metadata']))
    monkeypatch.setattr(runner,'_vic_controller_metadata',lambda *args,**kw:dict(variable_impedance={}))
    fields=('body_mass','body_inertia','body_gravcomp','dof_frictionloss','dof_damping','jnt_stiffness')
    env.sim=SimpleNamespace(model=SimpleNamespace(**{k:torch.zeros(1,2) for k in fields}))
    metadata=contract.build_impact_speed_metadata(env,1.)
    assert metadata[MARKER]==identity('independent')
    assert metadata['human_reference']==human.reference_identity(reference_id)
    for key in ('sampled_vic_treatment','split_physical_treatment'):
        assert metadata[key]['reference']['path_shape']=='human_polyline'
        assert metadata[key]['reference']['reference_id']==reference_id
        assert set(metadata[key]['load'])=={'body_mass_kg','body_inertia_kg_m2','body_gravcomp',
            'dof_frictionloss_nm','dof_damping','jnt_stiffness'}
    contract.validate_impact_speed_metadata(deepcopy(metadata),metadata)


@pytest.mark.parametrize('correct',[True,False])
def test_initial_gate_binds_reference_before_delegate_without_learning(monkeypatch,tmp_path,correct):
    from scripts import z1_exploration038 as baseline
    from src.tasks.hammer.rl.reward_exploration038 import ExplorationRunner038
    output=tmp_path/'gate';output.mkdir()
    called=[]
    def delegate(runner,num_learning_iterations,init_at_random_ep_len=False):
        called.append(dict(runner.study_cell))
        runner.initial_state_record={'cell':dict(runner.study_cell)}
        (output/'initial-state.json').write_text('{}')
        return 'no-training-delegate'
    monkeypatch.setattr(ExplorationRunner038,'learn',delegate)
    env=metadata_env('U22' if correct else 'U20')
    def recipe(runner,cell):
        assert cell['reference_id']=='U22'
        return {'human_reference':human.human_metadata(env)}
    monkeypatch.setattr(baseline,'_live_recipe',recipe)
    dummy=SimpleNamespace(current_learning_iteration=0,
        env=SimpleNamespace(unwrapped=SimpleNamespace(common_step_counter=0)),
        cfg={'resume':False},alg=SimpleNamespace(optimizer=SimpleNamespace(state={})))
    with baseline.initial_state_gate(1,output,reference_id='U22') as evidence:
        if correct:
            assert ExplorationRunner038.learn(dummy,baseline.UPDATES)=='no-training-delegate'
            assert called[0]['reference_id']=='U22' and called[0]['seed']==baseline.SEEDS[1]
            assert evidence[0]['cell']==called[0]
        else:
            with pytest.raises(ValueError,match='human reference'):ExplorationRunner038.learn(dummy,baseline.UPDATES)
            assert called==[]
    assert ExplorationRunner038.learn is delegate


def test_entry_forwards_reference_seed_and_output_to_existing_pipeline_without_training(monkeypatch,tmp_path):
    from contextlib import contextmanager
    from scripts import z1_exploration038 as entry,train
    calls=[]
    @contextmanager
    def initial(index,output,*,reference_id):
        calls.append(('initial',index,output,reference_id));yield []
    @contextmanager
    def saves(index,output):
        calls.append(('saves',index,output));yield []
    monkeypatch.setattr(entry,'initial_state_gate',initial)
    monkeypatch.setattr(entry,'selected_checkpoint_saves',saves)
    monkeypatch.setattr(train,'run_train',lambda *args:calls.append(('trainer-placeholder',*args)))
    output=tmp_path/'prepared'
    entry.main(['--reference','U20','--index','2','--output',str(output)])
    assert calls[0]==('initial',2,output,'U20') and calls[1]==('saves',2,output)
    _,task,cfg,logdir=calls[2]
    assert task.endswith('-U20') and cfg.agent.seed==entry.SEEDS[2]
    assert logdir==output/'train'
    assert (output/'human-reference.json').is_file()


def test_ordered_evaluation_labels_and_separate_leg_errors_preserve_legacy_output():
    from tests.test_strike_evaluation import collector, sample
    legacy=collector();sample(legacy,started=False)
    old=legacy.records()[0]['precontact_path']
    assert 'height_coordinate' in old and 'path_coordinate' not in old
    c=collector();c.path_coordinate='ordered precontact arc-length';c.path_split_fraction=.25
    sample(c,started=False,phase=.1,error=.002)
    sample(c,started=False,phase=.5,error=.004)
    sample(c,started=False,phase=1.,error=.006)
    record=c.records()[0]['precontact_path']
    assert record['path_coordinate']=='ordered precontact arc-length'
    assert 'height_coordinate' not in record and 'approach_height_extent' not in record
    assert record['stages']['windup']['sample_count']==1
    assert record['stages']['windup']['rms_m']==pytest.approx(.002)
    assert record['stages']['windup']['maximum_ordered_progress']==1.
    assert record['stages']['descent']['sample_count']==2
    assert record['stages']['descent']['maximum_ordered_progress']==1.
    c.reset(torch.tensor([0]));empty=c.records()[0]['precontact_path']['stages']
    assert empty['windup']['rms_m'] is None and empty['descent']['sample_count']==0


def test_descent_only_evaluation_does_not_invent_windup_observations():
    from tests.test_strike_evaluation import collector, sample
    c=collector();c.path_coordinate='ordered precontact arc-length';c.path_split_fraction=0.
    sample(c,started=False,phase=0.,error=.002)
    sample(c,started=False,phase=1.,error=.004)
    stages=c.records()[0]['precontact_path']['stages']
    assert stages['windup']['sample_count']==0 and stages['windup']['rms_m'] is None
    assert stages['windup']['maximum_ordered_progress']==0.
    assert stages['descent']['sample_count']==2
    assert stages['descent']['maximum_ordered_progress']==1.


def test_first_observation_records_real_anchor_error_and_rejects_shifted_start():
    env,head,_=observation_env('U22')
    env.observation_manager=SimpleNamespace(get_term_cfg=lambda group,name:env.cfg.observations[group].terms[name])
    env.reward_manager=SimpleNamespace(get_term_cfg=lambda name:env.cfg.rewards[name])
    params=env.cfg.observations['actor'].terms['strike_phase'].params
    human.human_phase(env,**params)
    state=human.human_initial_state(env)
    assert state['reference_id']=='U22' and state['max_anchor_error_m']<1e-6
    head[1,0]+=.02
    with pytest.raises(ValueError,match='declared path start'):human.human_initial_state(env)
