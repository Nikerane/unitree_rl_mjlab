"""Recorded-time, position-only IK commands through the native Z1 fixed PD plant."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import random
import numpy as np


def recorded_targets(points, times):
    points=np.asarray(points,dtype=float);times=np.asarray(times,dtype=float)
    if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all() or not np.isfinite(times).all() or (times<0).any():
        raise ValueError('finite recorded positions and nonnegative times required')
    return np.stack([np.interp(times,np.arange(len(points))*.01,points[:,j]) for j in range(3)],axis=-1)


def solve_joint_tape(model, initial_qpos, qids, vids, site_id, targets, bounds):
    """Solve in private scratch state; never move the physical robot by teleporting."""
    import mujoco
    from scipy.optimize import least_squares
    data=mujoco.MjData(model);data.qpos[:]=initial_qpos
    bounds=np.asarray(bounds);q=np.asarray(initial_qpos)[qids].copy();tape=[];errors=[]
    for i,target in enumerate(targets):
        previous=q.copy()
        def evaluate(value):
            data.qpos[qids]=value;mujoco.mj_kinematics(model,data);mujoco.mj_comPos(model,data)
        def residual(value):
            evaluate(value)
            return np.r_[data.site_xpos[site_id]-target,1e-6*(value-previous)]
        def jac(value):
            evaluate(value);jp=np.zeros((3,model.nv));jr=np.zeros_like(jp)
            mujoco.mj_jacSite(model,data,jp,jr,site_id)
            return np.vstack([jp[:,vids],1e-6*np.eye(len(q))])
        result=least_squares(residual,q,jac=jac,bounds=(bounds[:,0],bounds[:,1]),
                             ftol=1e-12,xtol=1e-12,gtol=1e-12,max_nfev=300)
        q=result.x;evaluate(q);error=float(np.linalg.norm(data.site_xpos[site_id]-target))
        if not np.isfinite(q).all() or error>1e-4:
            raise ValueError(f'IK target {i} unreachable to 0.1mm: error={error}')
        tape.append(q.copy());errors.append(error)
    return np.asarray(tape),np.asarray(errors)


def reference_derivatives(times, joints, query):
    """Clamped cubic derivative estimates; keep original knots and recorded clock."""
    from scipy.interpolate import CubicSpline
    spline = CubicSpline(times, joints, axis=0, bc_type="clamped")
    if query >= times[-1] or query < times[0]:
        return np.zeros(joints.shape[1]), np.zeros(joints.shape[1])
    return spline(query, 1), spline(query, 2)


def inverse_dynamics_feedforward(model, qpos, qvel, vids, desired_acceleration, *, scratch=None):
    """Rigid-body inverse dynamics without cancelling contact/constraint forces."""
    import mujoco
    data = mujoco.MjData(model) if scratch is None else scratch
    data.qpos[:] = qpos
    data.qvel[:] = qvel
    data.qacc[:] = 0.
    data.qacc[vids] = desired_acceleration
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_comVel(model, data)
    mujoco.mj_passive(model, data)
    force = np.zeros(model.nv)
    mujoco.mj_rne(model, data, 1, force)
    force += model.dof_armature * data.qacc - data.qfrc_passive
    return force[vids]


class ReplayFeedforward:
    """Replay-local torque correction; native RL controller source is unchanged."""

    def __init__(self, env, controller, times, joints, *, enabled, continuous=False):
        import mujoco
        import torch
        self.env, self.controller, self.enabled = env, controller, enabled
        self.times, self.joints = times, joints
        self.continuous = continuous
        self.interval_start = 0.
        from scipy.interpolate import CubicSpline
        self.spline = CubicSpline(times,joints,axis=0,bc_type="clamped")
        self.qdot = np.zeros(6)
        self.qddot = np.zeros(6)
        self.vids = controller.vids[controller.ids].cpu().numpy()
        self.scratch = [mujoco.MjData(env.sim.mj_model) for _ in range(env.num_envs)] if enabled else []
        self.torque_peak = torch.zeros((env.num_envs,6),device=env.device)
        self.saturation_count = torch.zeros_like(self.torque_peak,dtype=torch.long)
        self.pd_samples = 0
        self.original_step = controller.original_step
        controller.original_step = self.step

    def command(self, time_s):
        self.interval_start = time_s-self.env.step_dt
        self.qdot, self.qddot = reference_derivatives(self.times, self.joints, time_s)
        self.torque_peak.zero_()
        self.saturation_count.zero_()
        self.pd_samples = 0

    def step(self):
        import torch
        c = self.controller
        if c.count % c._pd_substeps == 0:
            if self.enabled:
                desired_position = None
                if self.continuous:
                    time = self.interval_start + (c.count % self.env.cfg.decimation)*self.env.physics_dt
                    desired_position = self.spline(min(time,self.times[-1]))
                    if time >= self.times[-1]:
                        self.qdot,self.qddot = np.zeros(6),np.zeros(6)
                    else:
                        self.qdot,self.qddot = self.spline(time,1),self.spline(time,2)
                qpos = self.env.sim.data.qpos.detach().cpu().numpy()
                qvel = self.env.sim.data.qvel.detach().cpu().numpy()
                ff = np.stack([inverse_dynamics_feedforward(
                    self.env.sim.mj_model, qpos[i], qvel[i], self.vids,
                    self.qddot, scratch=self.scratch[i]) for i in range(self.env.num_envs)])
                correction = torch.as_tensor(ff,device=self.env.device,dtype=c.torque.dtype)
                correction += c.kd[:,c.ids] * torch.as_tensor(self.qdot,device=self.env.device,dtype=c.torque.dtype)
                if desired_position is not None:
                    correction += c.kp[:,c.ids]*(torch.as_tensor(desired_position,device=self.env.device,dtype=c.torque.dtype)-c.applied_joint_position)
                c.requested_torque[:,c.ids] += correction
                c.torque = torch.maximum(torch.minimum(c.requested_torque,c.limits[:,1]),c.limits[:,0])
                c.saturated = c.requested_torque.ne(c.torque)
                self.env.sim.model.actuator_biasprm[:,:,0].copy_(c.torque)
            self.torque_peak = torch.maximum(self.torque_peak,c.torque[:,c.ids].abs())
            self.saturation_count += c.saturated[:,c.ids].long()
            self.pd_samples += 1
        self.original_step()


def accumulate_j200(env):
    import torch
    from src.tasks.hammer.mdp.spline_credit_deadline import elapsed_contact_ticks
    tracker=env._hammer_first_strike
    if not hasattr(env,'_ik_j200'):env._ik_j200=torch.zeros(env.num_envs,device=env.device)
    contact=(env.scene['hammer_nail_contact'].data.found>0).any(-1)
    force=env.scene['hammer_nail_impulse'].data.force.sum(-2)
    axial=(-force[:,2]).clamp_min(0.)
    eligible=tracker.started & (elapsed_contact_ticks(env)<round(.2/env.physics_dt)) & contact
    env._ik_j200+=axial*env.physics_dt*eligible
    if not hasattr(env,'_ik_stop_j50'):
        env._ik_stop_j50 = torch.zeros_like(env._ik_j200)
        env._ik_raw_peak = torch.zeros_like(env._ik_j200)
    raw_depth = env.scene['nail_block'].data.joint_pos[:,0]
    env._ik_raw_peak = torch.maximum(env._ik_raw_peak,raw_depth)
    first50 = elapsed_contact_ticks(env)<round(.05/env.physics_dt)
    env._ik_stop_j50 += axial*env.physics_dt*eligible*first50*(raw_depth>=.032)
    return env._ik_j200.clone()


def main():
    from src.tasks.hammer.config.z1.position_action_mapping import MECHANICAL, MAPPING_VERSIONS
    from src.tasks.hammer.mdp.timed_reference_bank import CLIP_IDS
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bank-reference', choices=(*CLIP_IDS, 'all'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--worlds',type=int,default=32)
    parser.add_argument('--seed-index',type=int,choices=range(3),default=0)
    parser.add_argument('--controller',choices=('pd','feedforward','trajectory'),default='pd')
    parser.add_argument('--device',choices=('cpu','cuda:0'),default='cpu')
    parser.add_argument('--position-action-mapping', choices=MAPPING_VERSIONS, default=MECHANICAL,
                        help='Use the mechanical map or reproduce the banked legacy replay')
    parser.add_argument('--physics-dt-s',type=float,choices=(.00025,.002),default=None,
                        help='physics timestep in seconds (default: historical 0.00025)')
    args=parser.parse_args()
    if args.bank_reference and (args.controller != "pd" or args.physics_dt_s not in (None, .002)
                                or args.position_action_mapping != MECHANICAL):
        parser.error("bank replay requires plain PD, the mechanical map and 2 ms physics")
    args.physics_dt_s = args.physics_dt_s or (.002 if args.bank_reference else .00025)
    args.output.mkdir(parents=True,exist_ok=False)
    if args.bank_reference == "all":
        records = {}
        for clip in CLIP_IDS:
            output = args.output / clip
            output.mkdir()
            records[clip] = run_replay(args, output, clip)
        (args.output / "all-clips.json").write_text(json.dumps(records, indent=2, allow_nan=False))
    else:
        run_replay(args, args.output, args.bank_reference)


def run_replay(args, output, clip):
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.metrics_manager import MetricsTermCfg
    from scripts.z1_safety_factorial import build_config
    from scripts.z1_u22_timed_pair import configure_termination
    from src.tasks.hammer.config.z1.position_action_mapping import (
        LEGACY, MECHANICAL, MAPPING_VERSIONS, configure_position_action_mapping,
        live_position_action_mapping,
    )
    from src.tasks.hammer.mdp.human_reference import reference_spec
    from src.tasks.hammer.rl.impact_speed_wrapper import configure_impact_speed_controller,configure_impact_speed_experiment,install_impact_speed_controller

    _,cfg=build_config('B',args.seed_index);seed=cfg.agent.seed
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    cfg.env.scene.num_envs=args.worlds;configure_termination(cfg.env,21,'contact')
    configure_impact_speed_experiment(cfg.env,bounds=cfg.speed_bounds,cost=cfg.speed_cost,mode=cfg.speed_mode)
    configure_impact_speed_controller(cfg.env,sampled_pd500=True,gain_mode=cfg.sampled_pd500_gain_mode,
                                      physics_dt_s=args.physics_dt_s)
    cfg.env.metrics['ik_j200']=MetricsTermCfg(func=accumulate_j200,per_substep=True,reduce='last')
    configure_position_action_mapping(cfg.env, args.position_action_mapping)
    env=ManagerBasedRlEnv(cfg.env,device=args.device)
    try:
        position_mapping = live_position_action_mapping(env, args.position_action_mapping)
        controller=install_impact_speed_controller(env,sampled_pd500=True,gain_mode=cfg.sampled_pd500_gain_mode)
        if clip:
            from src.tasks.hammer.mdp.timed_reference_bank import SPLITS
            from src.tasks.hammer.mdp.timed_reference_runtime import bind_study_reference, load_study_bank
            role = "train" if clip in SPLITS["main"]["train"] else "test"
            bank = load_study_bank("main", role)
            ref = bind_study_reference(env, bank, seed=seed, assignment=[clip]*args.worlds, training=False)
            record = bank.records[bank.ids.index(clip)]
            points, reference_digest = np.asarray(record.points_m), bank.digest
        else:
            spec = reference_spec("U22")
            points, reference_digest = np.asarray(spec["points_m"]), spec["data_sha256"]
        env.reset();env.sim.forward();robot=env.scene['robot'];hook=env.metrics_manager.cfg['cat_soft'].func
        duration = (len(points)-1)*.01
        cutoff = len(points)//2
        anchor=env._strike_reference._nail.detach().cpu().numpy()
        if not np.allclose(anchor,anchor[:1],atol=1e-7):raise ValueError('IK assumes identical reference registration across worlds')
        world_points=points-points[-1]+anchor[0]
        model=env.sim.mj_model;qids=controller.qids[controller.ids].cpu().numpy();vids=controller.vids[controller.ids].cpu().numpy()
        site=model.site('robot/hammer_head_site').id
        initial=env.sim.data.qpos[0].cpu().numpy().copy()
        times=np.arange(251)*env.step_dt
        targets=recorded_targets(world_points,times)
        cpu=lambda v:v.detach().cpu().numpy()
        bounds = position_mapping.command_bounds_rad
        if args.position_action_mapping == LEGACY:
            # Preserve the original solver's margin at the normalized endpoints.
            offset, scale = position_mapping.offset_rad, position_mapping.scale_rad
            bounds[:, 0] = np.maximum(bounds[:, 0], offset - scale + 1e-7)
            bounds[:, 1] = np.minimum(bounds[:, 1], offset + scale - 1e-7)
        q,error=solve_joint_tape(model,initial,qids,vids,site,targets[:cutoff+1],bounds)
        q=np.vstack([q,np.repeat(q[-1:],251-len(q),axis=0)])
        actions = np.column_stack((position_mapping.inverse(q), np.zeros((len(q), 7))))
        command_velocity=np.diff(q,axis=0)/env.step_dt
        derivative_times=times[:cutoff+1].copy()
        derivative_times[-1]=(len(points)-1)*.01
        correction=ReplayFeedforward(env,controller,derivative_times,q[:cutoff+1],enabled=args.controller!='pd',continuous=args.controller=='trajectory')
        dense_times=np.linspace(0,derivative_times[-1],2061)
        dense_joints=correction.spline(dense_times)
        dense_speed=np.abs(correction.spline(dense_times,1)).max(0)
        if args.controller=='trajectory' and ((dense_joints<bounds[:,0]).any() or (dense_joints>bounds[:,1]).any()):
            raise ValueError('Interpolated reference exceeds admitted joint command bounds')
        protocol=dict(reference=clip or 'U22',reference_sha256=reference_digest,seed=seed,worlds=args.worlds,
          recorded_source_dt_s=.01,duration_s=duration,control_dt_s=env.step_dt,physics_dt_s=env.physics_dt,
          physics_decimation=env.cfg.decimation,J50_window_substeps=cfg.env.metrics['first_strike'].params['window_substeps'],
          command_schedule='q(t+20ms) applied over [t,t+20ms); fixed recorded clock; endpoint held after410ms',
          replay_controller=args.controller,
          position_action_mapping=position_mapping.metadata(),
          continuous_reference_max_speed_rad_s=dense_speed.tolist(),
          admitted_joint_bounds_rad=bounds.tolist(),
          correction='Kd*desired_qdot + rigid-body RNE/armature/passive compensation; same20ms position commands' if args.controller!='pd' else 'none',
          reference_feedback='current-time500Hz clamped cubic' if args.controller=='trajectory' else 'original20ms heldfuture-position',
          derivative_reference='clamped cubic through original20ms IK knots and exact410ms endpoint; derivative only, no position retiming',
          controller=controller.metadata(),ik='bounded position-only scratch FK, 1e-6 neighboring-q regularization',
          max_ik_error_m=float(error.max()),max_command_velocity_rad_s=np.abs(command_velocity).max(0).tolist(),
          command_velocity_exceeds_3p1415=bool((np.abs(command_velocity)>3.1415).any()),
          no_command_clipping=True,termination='first contact+200ms or5s',device=args.device,
          source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          interpretation=('local CPU comparator; historical RL rollouts used GPU; no claim of matched backend'
                          if args.device == 'cpu' else 'GPU scripted IK replay comparator'))
        if clip:
            protocol.update(cohort="main", role=role, reset_source=record.provenance.reset_source,
                reset_q_rad=initial[qids].tolist(), reset_joint_velocity_rad_s=cpu(env.sim.data.qvel[0])[vids].tolist(),
                source_frames=list(record.source_frames), cutoff=cutoff,
                command_schedule="q(t+20ms) held for one control, endpoint clamped at the source end",
                derivative_reference="diagnostic cubic only, no feedforward or derivative command",
                gain_command="p=0 for all six stiffness coordinates",
                load_caps_nms=list(env.metrics_manager.cfg["cat_soft"].params["imp_limit"]), speed_limit_rad_s=env.metrics_manager.cfg["cat_soft"].params["limit"])
        (output/'protocol.json').write_text(json.dumps(protocol,indent=2))
        np.savez(output/'ik-tape.npz',time_s=times,target_m=targets,q_rad=q,ik_error_m=error)
        head_ids=env.reward_manager.get_term_cfg('spline_progress').params['robot_cfg'].site_ids
        initial_error = (robot.data.site_pos_w[:,head_ids].squeeze(1) -
                         torch.as_tensor(targets[0], device=env.device)).norm(dim=-1).cpu()
        captured={};original_metrics=env.metrics_manager.compute;original_reset=env._reset_idx
        active=torch.ones(args.worlds,dtype=torch.bool,device=env.device);trace=[]
        def capture(*a,**kw):
            result=original_metrics(*a,**kw);env.sim.forward();tr=env._hammer_first_strike
            t=cpu(env.episode_length_buf)*env.step_dt;target=recorded_targets(world_points,t)
            telemetry=hook.constraint_telemetry()
            captured.clear();captured.update(step=env.episode_length_buf.clone(),head=robot.data.site_pos_w[:,head_ids].squeeze(1).clone(),
                target=torch.tensor(target,device=env.device),contact=tr.started.clone(),contact_time=tr.first_contact_time_s.clone(),
                J50=tr.delivered.clone(),J50_complete=tr.finalized.clone(),J200=env._ik_j200.clone(),
                load=telemetry['lambda_per_joint'].clone(),velocity=hook._substep_tracker(env).peak_qv_joint.clone(),
                load_excess=hook._cat.raw_constraints['joint_impulse_excess'].clone(),
                speed_excess=hook._cat.raw_constraints['joint_velocity_excess'].clone(),
                depth=tr.peak_depth.clone(),time_out=env.reset_time_outs.clone(),
                torque_peak=correction.torque_peak.clone(),saturation_count=correction.saturation_count.clone(),
                stop_j50=env._ik_stop_j50.clone(),raw_peak_depth=env._ik_raw_peak.clone())
            if clip:
                captured.update(productive=tr.productive.clone(), precontact_speed=tr.v_precontact.clone(),
                                terminated=env.reset_terminated.clone(), clip_index=ref.batch.clip_index,
                                cutoff=ref.batch.cutoffs(), requested_q=controller.requested_joint_position.clone(),
                                applied_q=controller.applied_joint_position.clone())
            return result
        def reset(ids):
            result=original_reset(ids)
            for name in ('_ik_j200','_ik_stop_j50','_ik_raw_peak'):
                if hasattr(env,name):getattr(env,name)[ids]=0.
            return result
        env.metrics_manager.compute=capture;env._reset_idx=reset
        action=torch.zeros((args.worlds,13),device=env.device)
        for step in range(1,251):
            correction.command(step*env.step_dt)
            action[:]=torch.tensor(actions[step],device=env.device)
            _,_,terminated,truncated,_=env.step(action)
            done=terminated | truncated
            row={k:v.detach().cpu().clone() for k,v in captured.items()};row['active']=active.cpu().clone();row['done']=done.cpu().reshape(-1).bool();trace.append(row)
            active &= ~done.reshape(-1).bool()
            if not active.any():break
        torch.save(trace,output/'tracking.pt')
        records=[]
        for w in range(args.worlds):
            rows=[r for r in trace if r['active'][w]];last=rows[-1]
            err=torch.stack([(r['head'][w]-r['target'][w]).norm() for r in rows]);clip_mask=torch.tensor([r['step'][w]<=cutoff for r in rows])
            loads=torch.stack([r['load'][w] for r in rows]);vel=torch.stack([r['velocity'][w] for r in rows])
            records.append(dict(world=w,J50_ns=float(last['J50'][w]),J50_complete=bool(last['J50_complete'][w]),J200_ns=float(last['J200'][w]),
             clip_rmse_mm=float(err[clip_mask].square().mean().sqrt()*1000),episode_rmse_mm=float(err.square().mean().sqrt()*1000),
             contact_time_s=float(last['contact_time'][w]) if last['contact'][w] else None,end_time_s=float(last['step'][w]*env.step_dt),
             peak_depth_m=float(last['depth'][w]),raw_peak_depth_m=float(last['raw_peak_depth'][w]),
             J50_at_or_above_model_stop_ns=float(last['stop_j50'][w]),joint_load_peak_nms=loads.max(0).values.tolist(),joint_speed_peak_rad_s=vel.max(0).values.tolist(),
             actuator_torque_peak_nm=torch.stack([r['torque_peak'][w] for r in rows]).max(0).values.tolist(),
             saturated_pd_samples_per_joint=torch.stack([r['saturation_count'][w] for r in rows]).sum(0).tolist(),
             load_violation=any(bool((r['load_excess'][w]>0).any()) for r in rows),speed_violation=any(bool((r['speed_excess'][w]>0).any()) for r in rows)))
            if clip:
                current = records[-1]
                current["prefix_rmse_mm"] = current.pop("clip_rmse_mm")
                count = int(clip_mask.sum())
                current.update(initial_error_mm=float(1000*initial_error[w]), scored_controls=count,
                    required_controls=cutoff, endpoint_reached=count == cutoff, endpoint_missing=count < cutoff,
                    endpoint_error_mm=float(1000*err[cutoff-1]) if count == cutoff else None,
                    coverage_adjusted_tracking_return=float(torch.exp(-100*err[clip_mask].square()).sum()/cutoff),
                    contact=bool(last["contact"][w]), censored_J50=bool(last["contact"][w] and not last["J50_complete"][w]),
                    action_clip_count=[0]*13)
        rmse_name = "prefix_rmse_mm" if clip else "clip_rmse_mm"
        summary=dict(protocol=protocol,episodes=records,mean_J50_ns=float(np.mean([r['J50_ns'] for r in records])),
          mean_J200_ns=float(np.mean([r['J200_ns'] for r in records])),mean_clip_rmse_mm=float(np.mean([r[rmse_name] for r in records])),
          load_violating_episodes=sum(r['load_violation'] for r in records),speed_violating_episodes=sum(r['speed_violation'] for r in records))
        if clip:
            summary["mean_prefix_rmse_mm"] = summary.pop("mean_clip_rmse_mm")
        (output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
        print(json.dumps({k:v for k,v in summary.items() if k not in ('protocol','episodes')}),flush=True)
        return records
    finally:env.close()


if __name__=='__main__':main()
