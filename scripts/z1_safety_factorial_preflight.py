"""Fresh-process live gates for each authorized safety cell; no learner updates."""
from __future__ import annotations
import argparse
from copy import copy, deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

WITNESS_SHA='308aa3a8d833d7ab3a29ec2d233a922fa38eaee1df7ea7134624c0563170d49b'
REFERENCE_HELPER_SHA='11d3eaac1fe282afa7a5f6f744f7226675a8e5a9bbcd688cf9b87bf422d4bc54'


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_nominal_gains(kp,kd):
    from src.tasks.hammer.mdp.sampled_pd500 import ARM_KP,ARM_KD
    if not (torch.equal(kp,kp.new_tensor(ARM_KP).expand_as(kp)) and torch.equal(kd,kd.new_tensor(ARM_KD).expand_as(kd))):
        raise ValueError('actual applied gains differ from nominal')


def check_payment(record,*,early_fraction,expected_earned):
    targets=dict(earned=expected_earned,early_paid=expected_earned*early_fraction,
        reserve_paid=expected_earned*(1-early_fraction),discarded=0.,unpaid=0.)
    if any(not np.isclose(record[key],value,rtol=2e-5,atol=1e-7) for key,value in targets.items()):
        raise ValueError('actual early/reserve ledger does not conserve declared J50 budget')


def check_tranche_timing(policy):
    for tranche,due in (('early_paid',200),('reserve_paid',800)):
        paid=(policy['ledger.'+tranche]>0)&policy['active']
        elapsed=policy['elapsed'][paid]
        if not (np.all(paid.sum(0)==1) and np.all((elapsed>=due)&(elapsed<due+80))):
            raise ValueError('actual tranche not paid once at first due policy boundary')
        if tranche=='reserve_paid' and not policy['true_done'][paid].all():
            raise ValueError('native terminal reserve not recorded before reset')


def probability_probe(distribution,mean,*,fixed):
    """Actual distribution methods on independent tensors; never populate parameter grads."""
    from src.tasks.hammer.rl.reward_exploration038 import ExplorationGaussian038
    if type(distribution) is not ExplorationGaussian038 or distribution.mode!='independent' or distribution.fixed_nominal!=fixed:
        raise ValueError('wrong actual exploration distribution')
    probe=mean.detach().clone().requires_grad_(True)
    devices=[mean.device.index or 0] if mean.is_cuda else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(2026111701)
        if mean.is_cuda:torch.cuda.manual_seed_all(2026111701)
        distribution.update(probe)
        raw=distribution.sample()
        mask=distribution.activity_mask
        if not ((mask[:,:6]==1).all() and (mask[:,6:12]==(0 if fixed else 1)).all()):
            raise ValueError('actual gain likelihood mask differs')
        log_gradient=torch.autograd.grad(distribution.log_prob(raw.detach()).sum(),probe,retain_graph=True)[0]
        entropy_gradient=torch.autograd.grad(distribution.entropy.sum(),distribution.std_param,retain_graph=True)[0]
        old=(probe.detach(),distribution.std.detach(),mask.clone())
        new=(probe+.01,distribution.std*1.01,mask.clone())
        kl_gradient=torch.autograd.grad(distribution.kl_divergence(old,new).sum(),probe)[0]
        zero=[bool(torch.count_nonzero(g[...,6:12])==0) for g in (log_gradient,entropy_gradient,kl_gradient)]
        if zero != [fixed]*3:
            raise ValueError('ignored gain probability/entropy/KL gradients differ')
        if not bool(torch.all(raw!=probe.detach())):
            raise ValueError('all13 independent Gaussian draws must be present')
        return dict(gain_logprob_gradient_zero=zero[0],gain_entropy_gradient_zero=zero[1],
            gain_kl_gradient_zero=zero[2],all13_draws_nonzero=True,
            gain_commands=raw.detach()[:,6:12].clamp(-1,1).cpu().tolist(),
            semantics='actual distribution methods; private forked RNG; no optimizer or live parameter updates')


def state_roundtrip_probe(hook,env,profile):
    """Replay the next actual margin update on two detached hook copies, never the live hook."""
    from src.tasks.hammer.rl.safety_factorial_state import export_state,restore_state,state_digest,JOINTS
    state=export_state(hook,profile,JOINTS,env.common_step_counter)
    before=state_digest(state)
    def detached():
        clone=copy(hook)
        clone._cat=deepcopy(hook._cat)
        clone._imp_cmax=hook._imp_cmax.clone()
        clone._imp_seeded=hook._imp_seeded.clone()
        clone._cat.reset()
        return clone
    direct,restored=detached(),detached()
    restore_state(restored,state,profile,JOINTS,env.common_step_counter)
    for clone in (direct,restored):
        clone._cat.add('joint_velocity_excess',clone._vel_margin(env),clone._max_p)
        clone._add_impulse_constraint(env)
    if not (torch.equal(direct._cat.get_probs(),restored._cat.get_probs())
            and torch.equal(direct._imp_cmax,restored._imp_cmax)
            and torch.equal(direct._imp_seeded,restored._imp_seeded)
            and state_digest(export_state(hook,profile,JOINTS,env.common_step_counter))==before):
        raise ValueError('ordinary CaT state next-update roundtrip or live nonmutation failed')
    return dict(status='PASS',counter=env.common_step_counter,state_sha256=before,
        next_actual_margin_delta_exact=True,live_hook_unchanged=True,
        source_sha256=state['source_sha256'],
        raw_impulse_cmax=state['impulse_cmax'].tolist(),impulse_seeded=state['impulse_seeded'].tolist(),
        running_maxes={k:v.tolist() for k,v in state['running_maxes'].items()},
        scope='detached hook copies and actual native margins, no simulator or episode-prefix restoration')


def prepare_commands(env,tape):
    from scripts.z1_reference_baseline import inverse_position_action,scratch_fk,check_realization
    from src.tasks.hammer.config.z1.joint_position_contract import PHYSICAL_CLIP_RAD
    controller=env._sampled_pd500
    position=env.action_manager.get_term('joint_position')
    cpu=lambda v:v.detach().cpu().numpy().copy()
    offset,scale=cpu(position._offset),cpu(position._scale)
    for value in (offset,scale):
        if value.ndim==2 and not np.array_equal(value,np.broadcast_to(value[:1],value.shape)):
            raise ValueError('per-world position mapping differs')
    offset=offset[0] if offset.ndim==2 else offset
    scale=scale[0] if scale.ndim==2 else scale
    if np.any(cpu(env.scene['robot'].data.encoder_bias[:,position.target_ids])):
        raise ValueError('reference qualification requires original zero encoder bias')
    if not np.array_equal(cpu(controller.reset_joint_position),np.broadcast_to(tape.joints[0].astype(np.float32),(32,6))):
        raise ValueError('reference start/reset differs')
    if not np.allclose(cpu(env._strike_reference._nail),tape.points[-1],rtol=0,atol=1e-7):
        raise ValueError('reference anchor differs')
    clipping=cpu(position._clip)
    if not np.array_equal(clipping,np.broadcast_to(np.asarray(PHYSICAL_CLIP_RAD,dtype=clipping.dtype),clipping.shape)):
        raise ValueError('original physical command clipping differs')
    times=np.arange(51)*env.step_dt
    samples=tape.sample(times)
    raw=inverse_position_action(samples['q_rad'],offset,scale,np.asarray(PHYSICAL_CLIP_RAD)).astype(np.float32)
    model=env.sim.mj_model
    sites=[i for i in range(model.nsite) if (model.site(i).name or '').split('/')[-1]=='hammer_head_site']
    if len(sites)!=1:raise ValueError('unique hammer-head site required')
    qids=cpu(controller.qids[controller.ids]).tolist()
    qpos=cpu(env.sim.data.qpos)
    if not np.array_equal(qpos[:,qids],cpu(controller.reset_joint_position)):
        raise ValueError('actual qpos differs from reference reset')
    executed_target=raw[:,:6]*scale+offset
    realization=check_realization(scratch_fk(model,qpos[0],qids,sites[0],executed_target),samples['head_m'])
    return torch.tensor(raw,device=env.device),dict(realization=realization,
        command_timing='current beginning-of20msinterval;nominal.54s thenhold',command_samples=len(raw),
        site_name=model.site(sites[0]).name,raw_action_abs_max=float(np.abs(raw).max()),
        no_qpos_writes=True,original_human_timing=False)


def run(args):
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.manager_base import ManagerTermBase
    from mjlab.managers.metrics_manager import MetricsTermCfg
    from mjlab.tasks.registry import load_runner_cls
    from scripts.z1_safety_factorial import build_config
    from scripts import z1_reference_baseline as reference
    from src.tasks.hammer.rl.safety_factorial_campaign import identity,live,validate_metadata
    from src.tasks.hammer.rl.impact_speed_contract import build_impact_speed_metadata
    from src.tasks.hammer.rl.impact_speed_wrapper import (configure_impact_speed_experiment,
        configure_impact_speed_controller,install_impact_speed_controller,wrap_impact_speed_env)
    from src.tasks.hammer.mdp.human_reference import reference_spec
    from src.tasks.hammer.mdp.spline_curriculum import SplineProgressReward
    from src.tasks.hammer.rl.cat_ppo import CatPPO

    output=args.output.resolve();artifacts=output.with_suffix('')
    if output.exists():raise FileExistsError(output)
    artifacts.mkdir(parents=True,exist_ok=False)
    if digest(reference.__file__)!=REFERENCE_HELPER_SHA:
        raise ValueError('qualified reference helper changed')
    tape,witness=reference.load_witness(args.witness,WITNESS_SHA,reference_spec('U22'))
    marker=identity(args.cell)
    task,cfg=build_config(args.cell,1)
    cfg.env.scene.num_envs=32
    configure_impact_speed_experiment(cfg.env,bounds=cfg.speed_bounds,cost=cfg.speed_cost,mode=cfg.speed_mode)
    configure_impact_speed_controller(cfg.env,sampled_pd500=True,gain_mode=marker['gain_mode'])
    state=dict(ready=False,physics=[],policy=[],finals=[None]*32,shadow=None,roundtrip=None)

    class Physics(ManagerTermBase):
        def __init__(self,cfg,env):super().__init__(env)
        def reset(self,env_ids):
            if state['ready']:state['finished'][slice(None) if env_ids is None else env_ids]=True
        def __call__(self,env):
            tracker=env._hammer_first_strike
            controller=env._sampled_pd500
            check_nominal_gains(controller.applied_kp,controller.applied_kd)
            if args.cell=='E' and not torch.equal(env.action_manager.action[:,6:12],state['gain_commands']):
                raise ValueError('nonzero ignored gain commands did not reach action manager')
            head=tracker._robot.data.site_pos_w[:,tracker._site_ids].squeeze(1)
            values=dict(tick=tracker._substep_count,active=~state['finished'],started=tracker.started,
                onset_s=tracker.first_contact_time_s,head=head,v_precontact=tracker.v_precontact,
                force=tracker._impulse_sensor.data.force.sum(-2),axis=tracker._axis.expand(32,3),
                contact=(tracker._contact_sensor.data.found>0).any(-1),
                kp=controller.applied_kp,kd=controller.applied_kd)
            state['physics'].append({k:v.detach().cpu().numpy().copy() for k,v in values.items()})
            return torch.zeros(32,device=env.device)

    class Policy(ManagerTermBase):
        def __init__(self,cfg,env):super().__init__(env)
        def reset(self,env_ids):pass
        def __call__(self,env):
            if not state['ready']:return torch.zeros(32,device=env.device)
            owner=env._split_impulse;tracker=env._hammer_first_strike
            manager=env.reward_manager
            rates=manager._step_reward
            if not torch.allclose(rates.sum(-1)*env.step_dt,env.reward_buf,rtol=1e-5,atol=1e-7):
                raise ValueError('live reward component sum differs')
            index=manager.active_terms.index('delivered_impulse')
            if not torch.allclose(rates[:,index]*env.step_dt,owner.step['raw_impulse_payout'],rtol=1e-5,atol=1e-7):
                raise ValueError('actual delivered reward differs from ledger payout')
            delta=env.extras['cat_delta'];rpos=env.extras['cat_r_pos']
            if not torch.allclose(owner.step['post_cat_impulse_payout'],owner.step['raw_impulse_payout']*(1-delta),rtol=1e-6,atol=1e-7):
                raise ValueError('actual current CaT/ledger payment alignment differs')
            neg_ids=[i for i,name in enumerate(manager.active_terms) if manager.get_term_cfg(name).weight<0]
            negative=rates[:,neg_ids].sum(-1)*env.step_dt
            transformed=CatPPO._cat_scale_reward(env.reward_buf,torch.full_like(delta,.5),rpos)
            if not torch.allclose(transformed,negative+.5*rpos,rtol=1e-5,atol=1e-7):
                raise ValueError('existing transform did not preserve actual negative penalties')
            progress=manager.get_term_cfg('spline_progress')
            credited_before=progress.func._credited.clone()
            raw_progress=state['shadow'](env,**progress.params)
            if not torch.equal(progress.func._credited,credited_before):raise ValueError('shadow reader mutated live progress')
            progress_index=manager.active_terms.index('spline_progress')
            if not torch.allclose(rates[:,progress_index],raw_progress*marker['progress_weight'],rtol=1e-5,atol=1e-7):
                raise ValueError('progress reward weight or independent reader differs')
            from scripts.z1_nail_load_replay import flatten_tensors
            from src.tasks.hammer.mdp.spline_credit_deadline import elapsed_contact_ticks
            sample=dict(tick=tracker._substep_count,elapsed=elapsed_contact_ticks(env),active=~state['finished'],delta=delta,
                negative=negative,raw_progress=raw_progress,weighted_progress=rates[:,progress_index],
                true_done=env.reset_buf,ledger=owner.step)
            state['policy'].append(flatten_tensors(sample))
            if env.common_step_counter==24:state['roundtrip']=state_roundtrip_probe(env.metrics_manager.cfg['cat_soft'].func,env,marker)
            for i in torch.nonzero(env.reset_buf & ~state['finished']).flatten().tolist():
                record=owner.records()[i]
                state['finals'][i]=dict(context=i,productive=bool(tracker.productive[i]),
                    accepted=bool(tracker.started[i]),delivered_ns=float(tracker.delivered[i]),
                    onset_s=float(tracker.first_contact_time_s[i]),terminal_tick=int(tracker._substep_count[i]),ledger=record)
            return torch.zeros(32,device=env.device)

    cfg.env.metrics['factorial_live_physics']=MetricsTermCfg(func=Physics,per_substep=True,reduce='last')
    cfg.env.metrics['factorial_live_policy']=MetricsTermCfg(func=Policy,reduce='last')
    env=None
    try:
        env=ManagerBasedRlEnv(cfg.env,device=args.device)
        install_impact_speed_controller(env,sampled_pd500=True,gain_mode=marker['gain_mode'],startup_ramp_s=0.)
        wrapped=wrap_impact_speed_env(env,clip_actions=cfg.agent.clip_actions)
        runner=load_runner_cls(task)(wrapped,asdict(cfg.agent),device=args.device)
        actor=runner.get_inference_policy(device=args.device)
        env.seed(2026110701);obs,_=wrapped.reset()
        contract=build_impact_speed_metadata(env,wrapped.clip_actions)
        if validate_metadata(contract)!=marker or live(env)!=marker:raise ValueError('actual cell contract differs')
        probability=probability_probe(actor.distribution,actor(obs),fixed=args.cell=='E')
        commands,mapping=prepare_commands(env,tape)
        gain_commands=torch.tensor(probability['gain_commands'],device=env.device)
        state['gain_commands']=gain_commands
        progress=env.reward_manager.get_term_cfg('spline_progress')
        if type(progress.func) is not SplineProgressReward:raise ValueError('original geometric progress reader differs')
        state['shadow']=copy(progress.func);state['shadow']._credited=progress.func._credited.clone()
        state['finished']=torch.zeros(32,dtype=torch.bool,device=env.device);state['ready']=True
        with torch.inference_mode():
            for step in range(50):
                action=commands[step].expand(32,-1).clone()
                if args.cell=='E':action[:,6:12]=gain_commands
                wrapped.step(action)
                if state['finished'].all():break
        if any(row is None for row in state['finals']):raise ValueError('controlled reference did not complete32 native contact episodes')
        i_ref=env.reward_manager.get_term_cfg('delivered_impulse').params['i_ref']
        for row in state['finals']:
            if not row['productive'] or not row['accepted'] or row['delivered_ns']<=0:
                raise ValueError('controlled reference did not exercise productive contact')
            check_payment(row['ledger'],early_fraction=marker['early_fraction'],expected_earned=row['delivered_ns']/i_ref)
        physics={k:np.stack([s[k] for s in state['physics']]) for k in state['physics'][0]}
        policy={k:np.stack([s[k] for s in state['policy']]) for k in state['policy'][0]}
        check_tranche_timing(policy)
        onset_checks=[]
        for world in range(32):
            indices=np.flatnonzero(physics['started'][:,world]&physics['active'][:,world])
            onset=int(indices[0])
            if onset==0:raise ValueError('no preceding site sample for onset velocity')
            velocity=max(0.,float(((physics['head'][onset,world]-physics['head'][onset-1,world])/.00025*physics['axis'][onset,world]).sum()))
            if not np.isclose(velocity,physics['v_precontact'][onset,world],rtol=1e-5,atol=1e-6):
                raise ValueError('native impact speed differs from hammer-site finite difference')
            if not physics['contact'][onset,world] or not np.linalg.norm(physics['force'][:,world],axis=-1).max()>0:
                raise ValueError('contact sensor/force missing from controlled strike')
            onset_checks.append(velocity)
        if not np.any(policy['negative']<0) or not np.any(policy['raw_progress']>0):
            raise ValueError('controlled motion did not exercise penalties/geometric reader')
        if state['roundtrip'] is None:raise ValueError('actual CaT checkpoint boundary not reached')
        for name,arrays in (('physics',physics),('policy',policy)):
            with (artifacts/(name+'.npz')).open('xb') as f:np.savez_compressed(f,**arrays)
        result=dict(status='PASS',identity=marker,worlds=32,training_updates=0,optimizer_steps=0,
            native_contact_episodes=32,probability_probe=probability,reference_witness=witness,
            command_mapping=mapping,actual_nominal_gains_every_physics_sample=True,
            actual_nonzero_gain_commands=args.cell=='E',site_impact_speed_mps=onset_checks,
            actual_reward_ledger_and_negative_terms=True,actual_first_due50_200ms_boundaries=True,
            terminal_reserve_captured_before_reset=True,progress_reader_positive=True,
            progress_weight=marker['progress_weight'],ordinary_cat_state=state['roundtrip'],
            contexts=state['finals'],physics_or_cap_changes=False,
            force_threshold_n=None,performance_claim='controlled instrumentation qualification only',
            input_sha256=dict(witness=WITNESS_SHA,reference_helper=REFERENCE_HELPER_SHA),
            source_sha256={str(p):digest(p) for p in (Path(__file__),Path(reference.__file__),Path(__import__(build_config.__module__,fromlist=['']).__file__))},
            evidence_sha256={name+'.npz':digest(artifacts/(name+'.npz')) for name in ('physics','policy')})
        with output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
        return result
    except Exception as error:
        with (artifacts/'failed.json').open('x') as f:json.dump(dict(type=type(error).__name__,error=str(error)),f,indent=2)
        raise
    finally:
        if env is not None:env.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cell',choices=tuple('ABCDEF'),required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--witness',type=Path,required=True)
    parser.add_argument('--device',default='cuda:0')
    args=parser.parse_args();result=run(args)
    print(json.dumps(dict(status=result['status'],cell=args.cell,output=str(args.output))))


if __name__=='__main__':main()
