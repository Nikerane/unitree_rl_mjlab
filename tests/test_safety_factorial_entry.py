"""The training entry binds all authorized treatments to the original learner."""
import importlib
from pathlib import Path
import pytest


def entry():
    assert (Path(__file__).parents[1]/'scripts/z1_safety_factorial.py').is_file(), 'factorial training entry is not implemented'
    return importlib.import_module('scripts.z1_safety_factorial')


@pytest.mark.parametrize('cell',tuple('ABCDEF'))
def test_training_config_preserves_learner_budget_and_gain_action_semantics(cell):
    m=entry();task,cfg=m.build_config(cell,1)
    assert cfg.agent.seed==2026110202 and cfg.env.seed==2026110202
    assert cfg.env.scene.num_envs==1024 and cfg.agent.max_iterations==200
    assert cfg.agent.resume is False and cfg.agent.num_steps_per_env==24
    assert cfg.agent.algorithm.cat_reward_transform=='preserve_negative'
    assert cfg.speed_cost==0.
    assert cfg.sampled_pd500_gain_mode==('fixed' if cell=='E' else 'variable')
    assert cfg.agent.actor.distribution_cfg['fixed_nominal']==(cell=='E')
    assert cfg.agent.actor.distribution_cfg['mode']=='independent'
    assert cfg.env.safety_factorial['cell_id']==cell
    assert cfg.env.metrics['cat_soft'].params['imp_limit']==[.369,.246,.738,.369,.246,.0164]


def test_invalid_seed_does_not_silently_select_existing_policy():
    m=entry()
    for seed in (True,-1,3):
        with pytest.raises(ValueError):m.build_config('A',seed)


@pytest.mark.parametrize('cell',tuple('ABCDEF'))
def test_native_entry_configuration_admits_only_scoped_zero_speed_goal(cell):
    from src.tasks.hammer.rl.impact_speed_wrapper import configure_impact_speed_experiment,configure_impact_speed_controller
    m=entry();_,cfg=m.build_config(cell,1)
    configure_impact_speed_experiment(cfg.env,bounds=cfg.speed_bounds,cost=cfg.speed_cost,mode=cfg.speed_mode)
    configure_impact_speed_controller(cfg.env,sampled_pd500=True,gain_mode=cfg.sampled_pd500_gain_mode)
    assert cfg.env.rewards['speed_goal'].weight==0.


@pytest.mark.parametrize('cell',tuple('ABCDEF'))
def test_native_zero_speed_reward_constructor_is_scoped_and_inherits_unchanged_call(cell):
    from types import SimpleNamespace
    from src.tasks.hammer.mdp.impact_speed import ImpactSpeedCost
    m=entry();_,cfg=m.build_config(cell,1)
    term=cfg.env.rewards['speed_goal'];env=SimpleNamespace(cfg=cfg.env,device='cpu',num_envs=2)
    instance=term.func(term,env)
    assert type(instance).__call__ is ImpactSpeedCost.__call__
    assert type(instance).__name__=='FactorialSpeedCost'
    delattr(cfg.env,'safety_factorial')
    with pytest.raises(ValueError):term.func(term,env)
