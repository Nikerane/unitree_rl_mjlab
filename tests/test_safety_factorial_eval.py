"""New evaluation keeps the original bank and validates normalizer provenance."""
from copy import deepcopy
import importlib
import json
from pathlib import Path
import numpy as np
import pytest


def api():
    assert (Path(__file__).parents[1]/'scripts/z1_safety_factorial_eval.py').is_file()
    return importlib.import_module('scripts.z1_safety_factorial_eval')


def bank_fixture(tmp_path):
    from scripts.z1_reward_transform_eval import bind_bank,sha
    from src.tasks.hammer.mdp.sampled_pd500 import ARM_KP,ARM_KD
    baseline=tmp_path/'original.py';baseline.write_text('original evaluator')
    old=dict(source_sha256={'evaluator':sha(baseline),'event':'same'},
        observation_config={g:{'terms':{'startup_age':{'params':{'setting':'vic_baseline'}}}} for g in ('actor','critic')},physics_dt_s=.00025)
    gain=np.zeros((32,7,10),dtype=np.float32);bias=gain.copy();ids=[0,5,1,2,3,4]
    gain[:,:,0]=[1000,1000,1000,1000,1000,1500,100]
    bias[:,:,1]=-gain[:,:,0];bias[:,:,2]=[-100,-100,-100,-100,-100,-150,-20]
    arrays={'model.jnt_solref':np.array([.02,1.]),'obs.actor':np.ones((32,43)),
            'data.qacc_warmstart':np.zeros((32,8)),
            'model.actuator_gainprm':gain,'model.actuator_biasprm':bias}
    bank=tmp_path/'bank.npz';bind_bank(bank,arrays,old,create=True)
    current=deepcopy(old);current['source_sha256']['evaluator']='new helper source'
    for g in ('actor','critic'):current['observation_config'][g]['terms']['startup_age']['params']['setting']='fixed_nominal'
    actual=deepcopy(arrays);actual['model.actuator_gainprm'][:,ids,0]=ARM_KP
    actual['model.actuator_biasprm'][:,ids,1]=-np.array(ARM_KP,dtype=np.float32)
    actual['model.actuator_biasprm'][:,ids,2]=-np.array(ARM_KD,dtype=np.float32)
    return bank,baseline,arrays,actual,current,ids


def test_original_bank_all_arrays_and_only_declared_metadata_differences(tmp_path):
    from scripts.z1_reward_transform_eval import array_digest
    m=api();bank,baseline,arrays,actual,current,ids=bank_fixture(tmp_path)
    before=deepcopy(actual)
    receipt=m.bind_original_bank(bank,actual,current,'E',baseline,controller_ids=ids)
    assert receipt['exact_all_arrays'] is False and receipt['archived_evaluator_source_verified']
    assert receipt['exact_except_declared_controller_reset_buffers']
    assert receipt['physical_context_sha256']==array_digest({k:v for k,v in actual.items() if not k.startswith('obs.')})
    assert receipt['comparison_normalized_physical_context_sha256']==array_digest({k:v for k,v in arrays.items() if not k.startswith('obs.')})
    assert set(receipt['controller_reset_buffer_equivalence']['fields'])=={'model.actuator_gainprm','model.actuator_biasprm'}
    for key in actual:assert actual[key].tobytes()==before[key].tobytes()
    assert current['source_sha256']['evaluator']=='new helper source'
    changed=deepcopy(current);changed['source_sha256']['event']='changed'
    with pytest.raises(ValueError):m.bind_original_bank(bank,actual,changed,'E',baseline,controller_ids=ids)
    with pytest.raises(ValueError):m.bind_original_bank(bank,actual,current,'B',baseline,controller_ids=ids)


@pytest.mark.parametrize('field,index',[
    ('model.actuator_gainprm',(0,6,0)),('model.actuator_gainprm',(0,0,1)),
    ('model.actuator_gainprm',(1,0,0)),('model.actuator_biasprm',(0,0,0)),
    ('model.actuator_biasprm',(0,0,2)),('model.jnt_solref',(0,)),
    ('data.qacc_warmstart',(0,0)),('obs.actor',(0,0))])
def test_fixed_reset_exception_rejects_every_undeclared_slot_or_field(tmp_path,field,index):
    m=api();bank,baseline,arrays,actual,current,ids=bank_fixture(tmp_path)
    actual[field][index]+=1
    with pytest.raises(ValueError):m.bind_original_bank(bank,actual,current,'E',baseline,controller_ids=ids)


def test_fixed_reset_exception_rejects_changed_archived_native_defaults(tmp_path):
    from scripts.z1_reward_transform_eval import bind_bank
    m=api();bank,baseline,arrays,actual,current,ids=bank_fixture(tmp_path)
    arrays['model.actuator_gainprm'][0,ids[0],0]=999
    with np.load(bank) as saved:metadata=json.loads(str(saved['__metadata__']))
    changed=tmp_path/'badbank.npz';bind_bank(changed,arrays,metadata,create=True)
    with pytest.raises(ValueError):m.bind_original_bank(changed,actual,current,'E',baseline,controller_ids=ids)


def test_evaluator_requires_explicit_scoped_profile_and_default_restored():
    import inspect
    from scripts.z1_reward_transform_eval import evaluate
    assert inspect.signature(evaluate).parameters['safety_factorial_cell'].default is None
    assert inspect.signature(evaluate).parameters['cat_normalizers'].default=='restored'


def test_motor_recorder_indexes_controller_joints_and_copies_native_fields():
    from types import SimpleNamespace
    import torch
    m=api();c=SimpleNamespace(ids=torch.tensor([2,0,3,1,5,4]))
    for name in ('requested_torque','torque','saturated'):
        setattr(c,name,torch.arange(14.).reshape(2,7))
    for name in ('applied_kp','applied_kd','requested_joint_position','applied_joint_position'):
        setattr(c,name,torch.arange(12.).reshape(2,6))
    c.kp=c.kd=torch.full((2,7),999.)
    class Base:
        def __call__(self,env):self.samples=[{}];return 3
    recorder=m.motor_recorder(Base)();env=SimpleNamespace(_sampled_pd500=c)
    assert recorder(env)==3
    row=recorder.samples[-1]
    assert np.array_equal(row['controller.torque'],c.torque[:,c.ids].numpy())
    assert np.array_equal(row['controller.applied_kp'],c.applied_kp.numpy())
    c.applied_kp.zero_();assert row['controller.applied_kp'][0,1]==1.


def test_motor_recorder_reads_actual_sampled_variable_gains_on_real_controller():
    import torch
    from tests.test_sampled_pd500 import _variable_controller
    m=api();env,controller=_variable_controller()
    class Base:
        def __call__(self,env):self.samples=[{}];return 0
    try:
        env.reset();controller.process_actions(torch.full((2,6),.5,device=env.device))
        env.sim.step()
        recorder=m.motor_recorder(Base)();recorder(env)
        row=recorder.samples[-1]
        assert controller.kp.shape==(2,7) and controller.applied_kp.shape==(2,6)
        assert not torch.equal(controller.applied_kp,controller.kp[:,controller.ids])
        assert np.array_equal(row['controller.applied_kp'],controller.applied_kp.numpy())
        assert np.array_equal(row['controller.applied_kd'],controller.applied_kd.numpy())
    finally:env.close()


def test_fixed_reset_feedback_values_are_overwritten_before_all80_native_substeps():
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from src.tasks.hammer.mdp.sampled_pd500 import configure_sampled_pd500,install_sampled_pd500
    from tests.test_sampled_pd500 import config
    cfg=config();configure_sampled_pd500(cfg,gain_mode='fixed')
    env=ManagerBasedRlEnv(cfg,device='cpu');controller=install_sampled_pd500(env,gain_mode='fixed')
    def run(use_legacy_reset_buffers):
        env.seed(2026110701);env.reset()
        if use_legacy_reset_buffers:
            env.sim.model.actuator_gainprm.copy_(env.sim.get_default_field('actuator_gainprm').expand_as(env.sim.model.actuator_gainprm))
            env.sim.model.actuator_biasprm.copy_(env.sim.get_default_field('actuator_biasprm').expand_as(env.sim.model.actuator_biasprm))
        before={k:getattr(env.sim.data,k).clone() for k in ('qpos','qvel','ctrl','qacc_warmstart')}
        history=[]
        for _ in range(80):
            env.sim.step()
            history.append({k:getattr(env.sim.data,k).clone() for k in ('qpos','qvel','qacc','qfrc_constraint','actuator_force')})
            history[-1].update(requested=controller.requested_torque.clone(),applied=controller.torque.clone())
        return before,history
    try:
        original,reference=run(False);compared,alternate=run(True)
        for key in original:assert torch.equal(original[key],compared[key]),key
        for i,(a,b) in enumerate(zip(reference,alternate)):
            for key in a:assert torch.equal(a[key],b[key]),(i,key)
    finally:env.close()
