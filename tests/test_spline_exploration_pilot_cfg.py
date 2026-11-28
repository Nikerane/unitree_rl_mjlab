"""Pure opt-in pilot configuration/clock regressions; no environments or steps."""
from copy import deepcopy
import importlib
from types import SimpleNamespace

import pytest
import torch

from tests.test_spline_speed_variants import config_value
from src.tasks.hammer.config.z1.spline_credit_critic_cfg import credit_critic_env_cfg,credit_critic_rl_cfg,TASKS
from src.tasks.hammer.rl.spline_exploration_pilot import PILOT_SETTINGS,PILOT_ACTOR_CLASSES


def api():return importlib.import_module('src.tasks.hammer.config.z1.spline_exploration_pilot_cfg')
def marker():return importlib.import_module('src.tasks.hammer.mdp.spline_exploration_pilot')


@pytest.mark.parametrize('setting',PILOT_SETTINGS)
@pytest.mark.parametrize('anchor',[(d,m) for d in (50,100,150,200) for m in ('current','event')])
@pytest.mark.parametrize('play',[False,True])
def test_exact_pilot_config_delta_and_explicit_anchor(setting,anchor,play):
    deadline,mode=anchor;m=api();p=marker()
    baseline=credit_critic_env_cfg(play=play,credit_deadline_ms=deadline,critic_mode=mode)
    cfg=m.pilot_env_cfg(play=play,setting=setting,credit_deadline_ms=deadline,critic_mode=mode)
    assert p.pilot_setting(cfg)==setting
    for group in ('actor','critic'):
        term=cfg.observations[group].terms['startup_age']
        assert term.func is p.pilot_startup_age and term.params=={'setting':setting}
        term.func=baseline.observations[group].terms['startup_age'].func
        term.params=deepcopy(baseline.observations[group].terms['startup_age'].params)
    assert config_value(cfg)==config_value(baseline)
    agent=m.pilot_rl_cfg(setting=setting,critic_mode=mode);old=credit_critic_rl_cfg(critic_mode=mode)
    assert agent.actor.class_name=='src.tasks.hammer.rl.spline_exploration_pilot:'+PILOT_ACTOR_CLASSES[setting].__name__
    assert agent.actor.distribution_cfg['class_name']=='src.tasks.hammer.rl.spline_exploration_pilot:PilotGaussian'
    agent.actor.class_name=old.actor.class_name
    agent.actor.distribution_cfg=deepcopy(old.actor.distribution_cfg)
    assert config_value(agent)==config_value(old)
    assert m.pilot_task_id(setting=setting,credit_deadline_ms=deadline,critic_mode=mode)==TASKS[deadline,mode]+'-Pilot-'+setting


def test_startup_probe_zero_only_before_manager_then_reads_exact_clock():
    p=marker();env=SimpleNamespace(num_envs=2,device='cpu')
    assert torch.equal(p.pilot_startup_age(env,setting='vic_baseline'),torch.zeros(2,1))
    env.observation_manager=object()
    with pytest.raises(RuntimeError):p.pilot_startup_age(env,setting='vic_baseline')
    env._sampled_pd500=SimpleNamespace(startup_age=torch.tensor([.2,1.]))
    assert torch.equal(p.pilot_startup_age(env,setting='fixed_nominal'),torch.tensor([[.2],[1.]]))
    with pytest.raises(ValueError):p.pilot_startup_age(env,setting='unknown')


@pytest.mark.parametrize('bad',['unknown','mismatch','extra','missing','wrong_func'])
def test_marker_refuses_corruption(bad):
    m=api();p=marker();cfg=m.pilot_env_cfg(play=False,setting='vic_baseline')
    term=cfg.observations['critic'].terms['startup_age']
    if bad=='unknown':term.params['setting']='unknown'
    elif bad=='mismatch':term.params['setting']='fixed_nominal'
    elif bad=='extra':term.params['extra']=0
    elif bad=='missing':del cfg.observations['critic'].terms['startup_age']
    else:term.func=lambda env:None
    with pytest.raises(ValueError):p.pilot_setting(cfg)


def test_absent_markers_and_legacy_n_are_not_pilot_and_unchanged():
    p=marker();cfg=credit_critic_env_cfg(play=False,credit_deadline_ms=200,critic_mode='current')
    old=config_value(cfg);assert p.pilot_setting(cfg) is None
    assert config_value(cfg)==old
    for group in ('actor','critic'):del cfg.observations[group].terms['startup_age']
    assert p.pilot_setting(cfg) is None


@pytest.mark.parametrize('setting',[None,True,1,'unknown','vic_both'])
def test_bad_settings_refused(setting):
    for call in (lambda:api().pilot_env_cfg(play=False,setting=setting),lambda:api().pilot_rl_cfg(setting=setting),lambda:api().pilot_task_id(setting=setting)):
        with pytest.raises(ValueError):call()


def test_registration_explicitly_registers_only_chosen_four(monkeypatch):
    m=api();calls=[];monkeypatch.setattr(m,'register_mjlab_task',lambda **kw:calls.append(kw))
    m.register_pilot_tasks(credit_deadline_ms=100,critic_mode='event')
    assert len(calls)==4
    assert {r['task_id'] for r in calls}=={m.pilot_task_id(setting=s,credit_deadline_ms=100,critic_mode='event') for s in PILOT_SETTINGS}
    assert all(marker().pilot_setting(r['env_cfg']) in PILOT_SETTINGS for r in calls)


@pytest.mark.parametrize('deadline,mode',[(True,'current'),(50.,'current'),(75,'current'),(200,None),(200,'unknown')])
def test_malformed_anchor_rejected_before_any_registration(deadline,mode,monkeypatch):
    m=api();calls=[];monkeypatch.setattr(m,'register_mjlab_task',lambda **kw:calls.append(kw))
    for call in (lambda:m.pilot_task_id(setting='vic_baseline',credit_deadline_ms=deadline,critic_mode=mode),lambda:m.pilot_env_cfg(play=False,setting='vic_baseline',credit_deadline_ms=deadline,critic_mode=mode),lambda:m.register_pilot_tasks(credit_deadline_ms=deadline,critic_mode=mode)):
        with pytest.raises(ValueError):call()
    assert calls==[]


def test_unknown_nonpilot_functions_are_left_to_strict_legacy_resolver():
    from src.tasks.hammer.mdp.spline_learning_variants import learning_variant
    cfg=credit_critic_env_cfg(play=False,credit_deadline_ms=200,critic_mode='current')
    for group in ('actor','critic'):cfg.observations[group].terms['startup_age'].func=lambda env:None
    assert marker().pilot_setting(cfg) is None
    with pytest.raises(ValueError):learning_variant(cfg)


def test_pilot_clock_is_exactly_legacy_n_clock_with_installed_controller():
    from src.tasks.hammer.mdp.spline_learning_variants import startup_age
    env=SimpleNamespace(_sampled_pd500=SimpleNamespace(startup_age=torch.tensor([0.,.5,1.])))
    for setting in PILOT_SETTINGS:
        assert torch.equal(marker().pilot_startup_age(env,setting=setting),startup_age(env,variant='N'))
