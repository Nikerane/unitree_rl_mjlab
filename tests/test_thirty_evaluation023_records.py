"""Metadata, tensor-shape protocol and adapter seams; no physical/model execution."""
from collections import OrderedDict
import copy
import importlib.util
from pathlib import Path
import sys
import types
import unittest
W=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(W/'scripts'),str(W)]
from z1_thirty_evaluation023 import release as a
from scripts.z1_exploration_pilot_campaign import expected_pilot_identity
from scripts.z1_timing_noise020.split_contract import split_identity


def contract_for(index):
    d=a.case_for_index(index);c=d['training_cell'];split=d['training_family']=='split_credit'
    marker=split_identity(c['setting']) if split else expected_pilot_identity(c['setting'],credit_deadline_ms=c['credit_deadline_ms'],critic_mode=c['critic_mode'])
    result=dict(schema_version='impact_speed_v1',action_type='joint_position_variable_impedance_sampled_pd',controller_identity='sampled_vic500_v1',action_dim=13,
        physics_dt_s=.00025,control_decimation=80,speed_bounds_mps=[1.,1.5],speed_mode='policy',observation_widths={'actor':43,'critic':marker['critic_width']},
        sampled_pd=dict(version='variable_impedance_pd500_v1',gain_mode='variable',mapping_family='author_v1_exponential',C=1.25,p_bounds=[-1.,1.],physics_dt_s=.00025,pd_dt_s=.002,policy_dt_s=.02,kp=marker['fixed_nominal_kp'],kd=marker['fixed_nominal_kd']),
        safety=dict(cat_soft=dict(use_vel=True,use_impulse=True,imp_limit=[.369,.246,.738,.369,.246,.0164],imp_max_p=.2,imp_seed=.001,limit=3.1415,max_p=.5,min_p=0.,tau=.95,vel_detection='substep')),
        sampled_vic_treatment={'reference':{'identity':'fixture'},'guidance':{'identity':'fixture'},'load':{'identity':'fixture'}})
    result['spline_split_credit' if split else 'spline_exploration_pilot']=marker
    result['split_physical_treatment' if split else 'pilot_physical_treatment']=result['sampled_vic_treatment']
    if not split:result['credit_critic_experiment']=marker['credit_critic_experiment']
    return result


def bound_for(index):
    d=a.case_for_index(index)
    ref=lambda path:dict(path=path,sha256='a'*64,size=10)
    return dict(descriptor=d,checkpoint=ref(d['checkpoint_path']),live=ref(d['checkpoint_live_receipt']),
        initial=ref(d['producer_case_output']+'/initial-state.json'),completion=ref(d['producer_cell_final']),
        slot_final=ref(d['producer_slot_final']),impact_speed_contract=contract_for(index))


class TensorFixture:
    """Shape/finite protocol only; never a runner/model or callable policy."""
    def __init__(self,shape,finite=True):self.shape=shape;self.finite=finite
    def detach(self):return self
    def isfinite(self):return self
    def all(self):return self
    def item(self):return self.finite

class RecordTests(unittest.TestCase):
    def api(self):
        self.assertIsNotNone(importlib.util.find_spec('z1_thirty_evaluation023.records'),'truthful family records missing')
        from z1_thirty_evaluation023 import records
        return records

    def test_all_sixty_truthful_families_and_selected_checkpoint_clocks(self):
        r=self.api()
        for i in range(60):
            record=r.record_for_binding(bound_for(i),'b'*64);self.assertEqual(r.validate_record(record),record)
            self.assertEqual(record['common_step_counter'],2400 if i%2==0 else 12000)
            self.assertEqual(record['schema'],'z1_thirty_evaluation_policy023')
            args=r.evaluator_arguments(record,output='/tmp/raw',seed=2026103001)
            self.assertIn('--sampled-pd500-gain-mode',args);self.assertIn('variable',args)
            self.assertIn('--measurement-protocol',args);self.assertIn('native',args)

    def test_old_or_mixed_identity_counter_gains_and_contract_drift_rejected(self):
        r=self.api();record=r.record_for_binding(bound_for(49),'b'*64)
        for change in ({'schema':'z1_credit_screen_final_policy_v1'},{'common_step_counter':2400},{'checkpoint_path':'/tmp/model_499.pt'}):
            with self.assertRaises(ValueError):r.validate_record(dict(record,**change))
        for field,value in (('spline_exploration_pilot',{}),('pilot_physical_treatment',{}),('spline_learning_variant',{})):
            altered=copy.deepcopy(record);altered['impact_speed_contract'][field]=value
            with self.assertRaises(ValueError):r.validate_record(altered)
        altered=copy.deepcopy(record);altered['impact_speed_contract']['sampled_pd']['gain_mode']='fixed'
        with self.assertRaises(ValueError):r.validate_record(altered)
        altered=copy.deepcopy(record);altered['impact_speed_contract']['safety']['cat_soft']['limit']=9
        with self.assertRaises(ValueError):r.validate_record(altered)

    def test_payload_ordereddict_exact_actor_critic_keys_widths_and_nonfinite(self):
        r=self.api()
        for index in (0,1,28,29,48,49):
            record=r.record_for_binding(bound_for(index),'b'*64)
            state=lambda width,actor:OrderedDict((key,TensorFixture(shape)) for key,shape in r.expected_state_shapes(width,actor).items())
            payload=OrderedDict(iter=record['checkpoint_label'],infos={'env_state':{'common_step_counter':record['common_step_counter']},'impact_speed_contract':record['impact_speed_contract']},
                actor_state_dict=state(43,True),critic_state_dict=state(record['impact_speed_contract']['observation_widths']['critic'],False))
            self.assertEqual(r.validate_payload(payload,record)['common_step_counter'],record['common_step_counter'])
            changed=copy.deepcopy(payload);changed['critic_state_dict']['mlp.0.weight'].shape=(256,99)
            with self.assertRaises(ValueError):r.validate_payload(changed,record)
            changed=copy.deepcopy(payload);changed['actor_state_dict']['mlp.0.weight'].finite=False
            with self.assertRaises(ValueError):r.validate_payload(changed,record)
            changed=copy.deepcopy(payload);changed['infos']['env_state']['common_step_counter']=0
            with self.assertRaises(ValueError):r.validate_payload(changed,record)
            changed=copy.deepcopy(payload);changed['critic_state_dict']['extra']=TensorFixture(())
            with self.assertRaises(ValueError):r.validate_payload(changed,record)

if __name__=='__main__':unittest.main()
