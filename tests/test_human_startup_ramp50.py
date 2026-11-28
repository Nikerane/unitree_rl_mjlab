"""Human startup delivery changes without changing legacy observation clocks."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tests.test_sampled_pd500_startup import make_env
from src.tasks.hammer.mdp.human_reference import reset_human_reference
from src.tasks.hammer.rl.impact_speed_wrapper import install_impact_speed_controller


def test_50ms_blend_and_partial_reset_preserve_100ms_observation_clock(make_env):
    env, ctl = make_env(.05)
    reset = ctl.reset_joint_position.clone()
    env.sim.data.ctrl[:, ctl.ids] = reset + .1
    env.sim.step()
    torch.testing.assert_close(ctl.applied_joint_position, reset, rtol=0, atol=0)
    from src.tasks.hammer.mdp.trackability import joint_target_squared_error
    arm = env.reward_manager.get_term_cfg('r_tt').params['robot_cfg']
    actual = env.scene['robot'].data.joint_pos[:,arm.joint_ids]
    torch.testing.assert_close(joint_target_squared_error(env,arm),
                               ((ctl.applied_joint_position-actual)**2).sum(-1))
    for _ in range(79):
        env.sim.step()
    # New policy target at20ms:40% delivery, while saved actor clock remains20%.
    env.sim.data.ctrl[:, ctl.ids] = reset - .1
    torch.testing.assert_close(ctl.startup_age, torch.full((2,), .2))
    env.sim.step()
    torch.testing.assert_close(ctl.applied_joint_position, reset - .04)
    for _ in range(79):
        env.sim.step()
    env.sim.data.ctrl[:, ctl.ids] = reset + .05
    torch.testing.assert_close(ctl.startup_age, torch.full((2,), .4))
    env.sim.step()
    torch.testing.assert_close(ctl.applied_joint_position, reset + .04)
    for _ in range(39):
        env.sim.step()
    env.sim.data.ctrl[:, ctl.ids] = reset + .2
    env.sim.step()
    torch.testing.assert_close(ctl.applied_joint_position, reset + .2, rtol=0, atol=0)
    assert ctl.metadata()['startup_target_ramp']['duration_s'] == .05
    other_target = ctl.applied_joint_position[1].clone()
    env._reset_idx(torch.tensor([0]))
    assert int(ctl.physics_substeps_since_reset[0]) == 0
    assert int(ctl.physics_substeps_since_reset[1]) == 201
    torch.testing.assert_close(ctl.applied_joint_position[1], other_target, rtol=0, atol=0)


@pytest.mark.parametrize('human,override,expected', [(False,None,0.),(True,None,0.),(True,0.,0.),(True,.05,.05)])
def test_installer_defaults_and_explicit_historical_replay(human, override, expected):
    event = SimpleNamespace(func=reset_human_reference if human else object())
    env = SimpleNamespace(cfg=SimpleNamespace(events={'sample_strike_route_signs':event}))
    with patch('src.tasks.hammer.rl.impact_speed_wrapper._require_pilot_controller'), \
         patch('src.tasks.hammer.mdp.spline_learning_variants.learning_variant',return_value=None), \
         patch('src.tasks.hammer.mdp.sampled_pd500.install_sampled_pd500') as install:
        kwargs = {} if override is None else {'startup_ramp_s':override}
        install_impact_speed_controller(env,sampled_pd500=True,gain_mode='variable',**kwargs)
        assert install.call_args.kwargs['startup_ramp_s'] == expected


@pytest.mark.parametrize('reference_id',['D22','U22','D20','U20'])
@pytest.mark.parametrize('ramp',[None,.05])
def test_real_human_recipe_default_zero_and_explicit50_preserve_contract(reference_id,ramp):
    from copy import deepcopy
    from mjlab.envs import ManagerBasedRlEnv
    from scripts.z1_exploration038 import build_train_config
    from src.tasks.hammer.rl.impact_speed_wrapper import (
        configure_impact_speed_controller,configure_impact_speed_experiment)
    from src.tasks.hammer.rl.impact_speed_contract import (
        build_impact_speed_metadata,validate_impact_speed_metadata)
    _,cfg=build_train_config(0,reference_id=reference_id)
    cfg.env.scene.num_envs=2
    configure_impact_speed_experiment(cfg.env,bounds=cfg.speed_bounds,cost=cfg.speed_cost,mode=cfg.speed_mode)
    configure_impact_speed_controller(cfg.env,sampled_pd500=True,gain_mode='variable')
    reward_weights={name:term.weight for name,term in cfg.env.rewards.items()}
    env=ManagerBasedRlEnv(cfg.env,device='cpu')
    try:
        ctl=install_impact_speed_controller(env,sampled_pd500=True,gain_mode='variable',startup_ramp_s=ramp)
        metadata=build_impact_speed_metadata(env,cfg.agent.clip_actions)
        assert ctl.startup_ramp_s == (0. if ramp is None else ramp)
        if ramp is None:
            assert 'startup_target_ramp' not in metadata['sampled_pd']
        else:
            assert metadata['sampled_pd']['startup_target_ramp']['duration_s']==.05
        assert metadata['sampled_pd']['kp']==[256.,384.,384.,256.,192.,128.]
        assert {name:term.weight for name,term in cfg.env.rewards.items()}==reward_weights
        obs,_=env.reset()
        assert obs['actor'].shape==(2,43) and obs['critic'].shape==(2,47)
        torch.testing.assert_close(ctl.reset_joint_position,
            env.sim.data.qpos[:,ctl.qids[ctl.ids]],rtol=0,atol=0)
        validate_impact_speed_metadata(metadata,deepcopy(metadata))
        legacy=deepcopy(metadata)
        if ramp is None:
            legacy['sampled_pd']['startup_target_ramp']={'duration_s':.05}
        else:
            del legacy['sampled_pd']['startup_target_ramp']
        with pytest.raises(ValueError,match='mismatch: exploration038'):
            validate_impact_speed_metadata(legacy,metadata)
    finally:
        env.close()
