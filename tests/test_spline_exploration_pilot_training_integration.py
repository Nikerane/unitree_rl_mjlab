"""Bounded actual four-arm CPU pilot qualification: at most384 world transitions."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil

import pytest
import torch


def _rows(path):return [json.loads(line) for line in path.read_bytes().splitlines()]


@pytest.mark.integration
def test_actual_four_arm_two_update_paired_training_and_checkpoint_paths(tmp_path,monkeypatch):
    from scripts import z1_exploration_pilot_training as adapter
    from scripts.train import run_train
    from dataclasses import asdict
    from mjlab.envs import ManagerBasedRlEnv
    from src.tasks.hammer.rl.impact_speed_wrapper import (configure_impact_speed_experiment,configure_impact_speed_controller,install_impact_speed_controller,wrap_impact_speed_env)
    from scripts.z1_credit_critic_campaign import validate_trace
    from src.tasks.hammer.rl.runner import HammerOnPolicyRunner
    from src.tasks.hammer.rl.impact_speed_contract import build_impact_speed_metadata,validate_impact_speed_metadata
    from src.tasks.hammer.mdp.sampled_pd500 import ARM_KP,ARM_KD
    assert os.environ.get('CUDA_VISIBLE_DEVICES','')==''
    output=Path(os.environ.get('Z1_PILOT_SMOKE_OUTPUT',str(tmp_path/'paired'))).resolve()
    assert shutil.disk_usage(output.parent).free>=600*1024**2
    output.mkdir(exist_ok=False)
    monkeypatch.setattr(adapter,'UPDATES',2);monkeypatch.setattr(adapter,'WORLDS',2)
    monkeypatch.setattr(adapter,'SAVE_INDICES',(0,1))
    original=HammerOnPolicyRunner.learn
    seen=[];progress=[];reference=None
    def receipt(status,error=None):
        row=dict(status=status,cells=deepcopy(progress),world_transitions=sum(x['world_transitions'] for x in progress),
            maximum_world_transitions=384,prior_development_world_transitions=int(os.environ.get('Z1_PILOT_PRIOR_TRANSITIONS','0')),
            cumulative_development_world_transitions=int(os.environ.get('Z1_PILOT_PRIOR_TRANSITIONS','0'))+sum(x['world_transitions'] for x in progress),
            learning_updates_completed=sum(x.get('updates_completed',0) for x in progress),
            error=error,scope='Actual CPU development PPO updates; no fixed-policy evaluation, GPU or campaign issue.')
        (output/'receipt.json').write_text(json.dumps(row,indent=2)+'\n')
    def checked_learn(runner,*args,**kwargs):
        env=runner.env.unwrapped;index=len(seen);seen.append(runner)
        cell=progress[index];cell['entered_learn']=True
        controller=env._sampled_pd500;reset_owner=env._reset_idx
        try:
            result=original(runner,*args,**kwargs)
            assert env._reset_idx==reset_owner
            assert env.common_step_counter==48
            cell['updates_completed']=2
            metadata=build_impact_speed_metadata(env,1.)
            assert 'spline_learning_variant' not in metadata
            assert metadata['spline_exploration_pilot']['setting']==adapter.PILOT_SETTINGS[index]
            hook=env.metrics_manager.cfg['cat_soft'].func
            assert hook._max_p==.5 and hook._imp_max_p==.2 and hook._use_vel and hook._use_impulse
            mask=runner.alg.storage.distribution_params[2]
            assert mask.shape==(24,2,13) and mask[...,:6].eq(1).all()
            assert mask[...,6:12].eq(0 if index==3 else 1).all()
            assert ((mask[...,12]==0)|(mask[...,12]==1)).all()
            assert runner.alg.actor.distribution.gain_entropy_weight==(1/6 if index==2 else 1.)
            if index==3:
                assert torch.equal(controller.applied_kp,controller.applied_kp.new_tensor(ARM_KP).expand(2,-1))
                assert torch.equal(controller.applied_kd,controller.applied_kd.new_tensor(ARM_KD).expand(2,-1))
                cell['actual_fixed_applied_kp']=controller.applied_kp.tolist()
                cell['actual_fixed_applied_kd']=controller.applied_kd.tolist()
            checkpoint=output/f'cell-{index:02d}'/'train/model_1.pt'
            saved=torch.load(checkpoint,weights_only=False)
            validate_impact_speed_metadata(saved['infos']['impact_speed_contract'],metadata)
            cell['final_metadata']=metadata
            return result
        finally:
            cell['world_transitions']=int(env.common_step_counter)*env.num_envs
            receipt('RUNNING')
    monkeypatch.setattr(HammerOnPolicyRunner,'learn',checked_learn)
    try:
        for index,setting in enumerate(adapter.PILOT_SETTINGS):
            directory=output/f'cell-{index:02d}';directory.mkdir()
            progress.append(dict(index=index,setting=setting,world_transitions=0,entered_learn=False))
            task,cfg=adapter.build_pilot_train_config(index);cfg.agent.upload_model=False
            assert cfg.env.episode_length_s==20.
            with adapter.selected_pilot_checkpoint_saves(index,directory):
                with adapter.matched_pilot_initial_state_gate(index,directory,enable_trace=True,reference_initial_state=reference):
                    run_train(task,cfg,directory/'train')
            # Resume into a fresh constructor with ordinary normalization buffers.
            # Never copy into the just-trained inference-mode buffers above.
            _,reload_cfg=adapter.build_pilot_train_config(index);reload_cfg.agent.upload_model=False
            configure_impact_speed_experiment(reload_cfg.env,bounds=(1.,1.5),cost=.8493676,mode='policy')
            configure_impact_speed_controller(reload_cfg.env,sampled_pd500=True,gain_mode=reload_cfg.sampled_pd500_gain_mode)
            reload_env=ManagerBasedRlEnv(reload_cfg.env,device='cpu')
            try:
                install_impact_speed_controller(reload_env,sampled_pd500=True,gain_mode=reload_cfg.sampled_pd500_gain_mode)
                resumed=HammerOnPolicyRunner(wrap_impact_speed_env(reload_env,1.),asdict(reload_cfg.agent))
                assert reload_env.common_step_counter==0
                checkpoint=directory/'train/model_1.pt';saved=torch.load(checkpoint,weights_only=False)
                resumed.load(str(checkpoint))
                assert reload_env.common_step_counter==48
                validate_impact_speed_metadata(saved['infos']['impact_speed_contract'],build_impact_speed_metadata(reload_env,1.))
                for name,key in (('actor','actor_state_dict'),('critic','critic_state_dict')):
                    actual=getattr(resumed.alg,name).state_dict()
                    assert actual.keys()==saved[key].keys()
                    for k,v in actual.items():assert torch.equal(v,saved[key][k])
                progress[index]['checkpoint_reload']='FRESH_CONSTRUCTOR_PASS_NO_LEARN'
            finally:reload_env.close()
            initial=json.loads((directory/'initial-state.json').read_text())
            assert initial['actual_counter']==0 and initial['cell']['setting']==setting
            if reference is None:reference=initial
            for key in adapter.COMMON_INITIAL_HASHES:assert initial['hashes'][key]==reference['hashes'][key]
            for key in ('actor_sha256','critic_shared43_sha256'):assert initial['initial_observations'][key]==reference['initial_observations'][key]
            if index!=1:assert initial['hashes']['actor']==reference['hashes']['actor']
            expected=[.1]*6+[.3]*6+[1.] if index==1 else [.3]*12+[1.]
            assert torch.equal(torch.tensor(initial['initial_std']),torch.tensor(expected))
            trace=_rows(directory/'training-trace.jsonl');assert len(trace)==2
            for update,row in enumerate(trace):validate_trace(row,update)
            assert torch.equal(torch.tensor(trace[0]['steps'][0]['pre_reset']['distribution_std']),torch.tensor(initial['initial_std']).expand(2,-1))
            population=_rows(directory/'velocity-population.jsonl')
            assert [r['kind'] for r in population]==['update','update','final']
            for update,row in enumerate(population[:2]):
                assert row['schema']=='z1_velocity_population_v1' and row['update']==update
                assert row['scope']=='ALL_WORLDS_POLICY_STEP_ENVELOPE'
                assert row['worlds']==2 and row['world_transitions']==48 and row['common_step_counter']==24*(update+1)
                assert row['velocity']['joint_names']==[f'joint{i}' for i in range(1,7)]
                assert row['velocity']['threshold_rad_s']==3.1415
                assert sum(row['pressure_winner_policy_steps'].values())==48
                assert row['exact_200ms_contact_window_safety'] is None
            assert population[-1]['updates']==2 and population[-1]['partial_policy_steps']==0
            assert population[-1]['status']=='COMPLETE_OBSERVATION_NOT_SAFETY_CERTIFICATION'
            assert sorted(p.name for p in (directory/'train').glob('model_*.pt'))==['model_0.pt','model_1.pt']
            assert json.loads((directory/'checkpoint-1-final-save-deduplicated.json').read_text())['deduplicated_final_save'] is True
            for label in (0,1):
                live=json.loads((directory/f'checkpoint-{label}-live.json').read_text())
                assert live['common_step_counter']==24*(label+1)
                assert live['checkpoint_sha256']==hashlib.sha256((directory/'train'/f'model_{label}.pt').read_bytes()).hexdigest()
            progress[index]['evidence_validation']='PASS'
        assert len(seen)==4 and sum(x['world_transitions'] for x in progress)==384
        receipt('PASS')
    except BaseException as exc:
        receipt('FAILED_PRESERVED',f'{type(exc).__name__}: {exc}')
        raise
