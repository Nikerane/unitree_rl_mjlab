"""Evaluate the new scoped profile with explicit ordinary-CaT state semantics."""
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
from src.tasks.hammer.rl.safety_factorial_campaign import CELLS,identity


def bind_original_bank(bank,arrays,metadata,cell,baseline_evaluator,*,controller_ids=None):
    """Verify every byte; declare only evaluator and fixed-gain label differences."""
    from scripts.z1_reward_transform_eval import bind_bank,sha,canonical,array_digest
    marker=identity(cell)
    with np.load(bank,allow_pickle=False) as saved:
        old=json.loads(str(saved['__metadata__']))
        original_buffers={k:saved[k].copy() for k in ('model.actuator_gainprm','model.actuator_biasprm') if k in saved}
    if sha(baseline_evaluator)!=old['source_sha256']['evaluator']:
        raise ValueError('pristine evaluator source differs from original bank producer')
    compared=deepcopy(metadata);changes=[]
    compared['source_sha256']['evaluator']=old['source_sha256']['evaluator']
    changes.append('evaluator source: explicit new-profile adapter; archived producer verified separately')
    if marker['gain_mode']=='fixed':
        for group in ('actor','critic'):
            previous=old['observation_config'][group]['terms']['startup_age']['params']
            current=compared['observation_config'][group]['terms']['startup_age']['params']
            if previous!={'setting':'vic_baseline'} or current!={'setting':'fixed_nominal'}:
                raise ValueError('fixed nominal startup-age labels differ from declared contrast')
            compared['observation_config'][group]['terms']['startup_age']['params']=deepcopy(previous)
        changes.append('E startup_age setting label fixed_nominal; raw observations byte-identical')
    if canonical(compared)!=canonical(old):
        raise ValueError('factorial bank metadata differs beyond declared evaluator/fixed-gain labels')
    comparison=dict(arrays);buffer_evidence=None
    if marker['gain_mode']=='fixed':
        from src.tasks.hammer.mdp.sampled_pd500 import ARM_KP,ARM_KD
        ids=controller_ids
        if (type(ids) is not list or len(ids)!=6 or len(set(ids))!=6
                or any(type(i) is not int or not 0<=i<7 for i in ids)
                or set(original_buffers)!={'model.actuator_gainprm','model.actuator_biasprm'}):
            raise ValueError('fixed reset comparison requires exact six-joint controller mapping/buffers')
        buffer_evidence=dict(schema='z1_fixed_reset_buffer_equivalence_v1',control_ids=ids,fields={},
            scope='read-only comparison copies; native fixed reset and physics are untouched; sampled controller overwrites all feedback before integration')
        for key,archived in original_buffers.items():
            actual=arrays.get(key)
            if (archived.shape!=(32,7,10) or archived.dtype!=np.float32 or actual is None
                    or actual.shape!=archived.shape or actual.dtype!=archived.dtype):
                raise ValueError('fixed reset controller buffer shape/dtype differs')
            expected=archived.copy()
            if key.endswith('gainprm'):
                legacy=np.array([1000,1500,1000,1000,1000,1000],dtype=np.float32)
                if not np.array_equal(archived[:,ids,0],np.broadcast_to(legacy,(32,6))):
                    raise ValueError('archived reset stiffness differs from frozen native defaults')
                expected[:,ids,0]=np.array(ARM_KP,dtype=np.float32)
            else:
                for slot,legacy,nominal in ((1,[-1000,-1500,-1000,-1000,-1000,-1000],-np.array(ARM_KP,dtype=np.float32)),
                                            (2,[-100,-150,-100,-100,-100,-100],-np.array(ARM_KD,dtype=np.float32))):
                    if not np.array_equal(archived[:,ids,slot],np.broadcast_to(np.array(legacy,dtype=np.float32),(32,6))):
                        raise ValueError('archived reset feedback differs from frozen native defaults')
                    expected[:,ids,slot]=nominal
            if actual.tobytes()!=expected.tobytes():
                raise ValueError('fixed reset buffer differs outside exact nominal arm feedback: '+key)
            # Keep raw values auditable without storing repeated homogeneous rows.
            if not np.array_equal(actual,np.broadcast_to(actual[:1],actual.shape)) or not np.array_equal(archived,np.broadcast_to(archived[:1],archived.shape)):
                raise ValueError('fixed reset controller buffers are unexpectedly heterogeneous')
            buffer_evidence['fields'][key]=dict(shape=list(actual.shape),dtype=str(actual.dtype),
                actual_sha256=array_digest({key:actual}),archived_sha256=array_digest({key:archived}),
                changed_entries=int(np.count_nonzero(actual!=archived)),
                changed_row0_slots=np.argwhere(actual[0]!=archived[0]).tolist(),
                actual_row0=actual[0].tolist(),archived_row0=archived[0].tolist())
            comparison[key]=archived
    result=bind_bank(bank,comparison,old,create=False)
    result['comparison_normalized_physical_context_sha256']=result['physical_context_sha256']
    result['physical_context_sha256']=array_digest({k:v for k,v in arrays.items() if not k.startswith('obs.')})
    return dict(**result,exact_all_arrays=buffer_evidence is None,
                exact_except_declared_controller_reset_buffers=buffer_evidence is not None,
                controller_reset_buffer_equivalence=buffer_evidence,archived_evaluator_source_verified=True,
                declared_metadata_changes=changes,current_metadata=metadata,
                archived_source_sha256=old['source_sha256'],current_source_sha256=metadata['source_sha256'])


def motor_recorder(base):
    """Observe the same post-sim substep; retain sampled-and-held motor values."""
    class MotorEvidence(base):
        def __call__(self,env):
            result=super().__call__(env)
            controller=env._sampled_pd500
            values={name:getattr(controller,name)[:,controller.ids] for name in ('requested_torque','torque','saturated')}
            values.update(applied_kp=controller.applied_kp,applied_kd=controller.applied_kd,
                requested_joint_position=controller.requested_joint_position,
                applied_joint_position=controller.applied_joint_position)
            for name,value in values.items():
                if value.ndim!=2 or value.shape[1]!=6:raise ValueError('factorial motor mapping is not six joints')
                self.samples[-1]['controller.'+name]=value.detach().cpu().numpy().copy()
            return result
    return MotorEvidence


def main(argv=None):
    import argparse
    from scripts.z1_reward_transform_eval import evaluate
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cell',choices=CELLS,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--bank',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--cat-normalizers',choices=('restored','fresh'),default='restored')
    args=parser.parse_args(argv)
    evaluate(args.checkpoint,args.output,args.bank,args.device,
             safety_factorial_cell=args.cell,cat_normalizers=args.cat_normalizers)


if __name__=='__main__':main()
