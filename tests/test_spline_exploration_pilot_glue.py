"""Opt-in pilot integration must not weaken legacy N/controller contracts."""
from types import SimpleNamespace

import pytest

from src.tasks.hammer.config.z1.spline_exploration_pilot_cfg import pilot_env_cfg
from src.tasks.hammer.rl.impact_speed_wrapper import (
    configure_impact_speed_controller, install_impact_speed_controller,
)
from src.tasks.hammer.rl.spline_exploration_pilot import PILOT_SETTINGS


@pytest.mark.parametrize('setting', PILOT_SETTINGS)
def test_pilot_requires_its_declared_sampled_gain_mode_before_construction(setting):
    cfg = pilot_env_cfg(play=False, setting=setting)
    wrong = 'variable' if setting == 'fixed_nominal' else 'fixed'
    with pytest.raises(ValueError, match='pilot'):
        configure_impact_speed_controller(cfg, sampled_pd500=True, gain_mode=wrong)


@pytest.mark.parametrize('setting', PILOT_SETTINGS)
def test_pilot_cannot_disable_sampled_controller_at_install(setting):
    env = SimpleNamespace(cfg=pilot_env_cfg(play=False, setting=setting))
    with pytest.raises(ValueError, match='pilot'):
        install_impact_speed_controller(env, sampled_pd500=False, gain_mode='fixed')


@pytest.mark.integration
@pytest.mark.parametrize('setting', PILOT_SETTINGS)
def test_real_pilot_metadata_and_runner_roundtrip(setting, tmp_path):
    from dataclasses import asdict
    from mjlab.envs import ManagerBasedRlEnv
    from src.tasks.hammer.config.z1.spline_exploration_pilot_cfg import pilot_rl_cfg
    from src.tasks.hammer.rl.impact_speed_wrapper import (
        configure_impact_speed_experiment, wrap_impact_speed_env,
    )
    from src.tasks.hammer.rl.impact_speed_contract import build_impact_speed_metadata
    from src.tasks.hammer.rl.runner import HammerOnPolicyRunner

    mode = 'fixed' if setting == 'fixed_nominal' else 'variable'
    cfg = pilot_env_cfg(play=False, setting=setting)
    cfg.scene.num_envs = 2
    configure_impact_speed_experiment(cfg, bounds=(1., 1.5), cost=.8493676, mode='policy')
    configure_impact_speed_controller(cfg, sampled_pd500=True, gain_mode=mode)
    env = ManagerBasedRlEnv(cfg, device='cpu')
    try:
        install_impact_speed_controller(env, sampled_pd500=True, gain_mode=mode)
        metadata = build_impact_speed_metadata(env, 1.)
        assert metadata['spline_exploration_pilot']['setting'] == setting
        assert set(metadata['pilot_physical_treatment']) == {'reference','guidance','load'}
        assert 'spline_learning_variant' not in metadata
        assert metadata['observation_widths'] == {'actor': 43, 'critic': 43}
        agent = asdict(pilot_rl_cfg(setting=setting))
        agent['actor']['hidden_dims'] = [16, 8]
        agent['critic']['hidden_dims'] = [16, 8]
        agent['upload_model'] = False
        runner = HammerOnPolicyRunner(wrap_impact_speed_env(env, 1.), agent)
        path = tmp_path / (setting + '.pt')
        runner.save(str(path))
        runner.load(str(path))
        import torch
        saved = torch.load(path, weights_only=False)
        assert saved['infos']['impact_speed_contract']['spline_exploration_pilot']['setting'] == setting
        assert build_impact_speed_metadata(env, 1.)['spline_exploration_pilot']['setting'] == setting
    finally:
        env.close()


@pytest.mark.parametrize('setting',PILOT_SETTINGS)
def test_glue_model_dispatch_and_observation_marker(setting):
    from tests.test_spline_exploration_pilot_contract import pilot_env,models,api
    from src.tasks.hammer.rl.impact_speed_contract import _observation_metadata,validate_impact_speed_models
    env=pilot_env(setting);identity=api().pilot_metadata(env);a,c=models(setting)
    assert _observation_metadata(env)['observation_widths']=={'actor':43,'critic':43}
    validate_impact_speed_models(a,c,{'spline_exploration_pilot':identity})
    with pytest.raises(ValueError):validate_impact_speed_models(a,c,{})


@pytest.mark.parametrize('setting',PILOT_SETTINGS)
def test_explicit_pilot_rollout_mask_and_requested_gain_semantics(setting):
    from tests.test_impact_speed_contract import _storage
    from tests.test_spline_exploration_pilot_contract import pilot_env,api
    from src.tasks.hammer.rl.impact_speed_contract import summarize_impact_speed_rollout
    identity=api().pilot_metadata(pilot_env(setting));storage=_storage()
    if setting=='fixed_nominal':storage.distribution_params[2][...,6:12]=0
    telemetry=summarize_impact_speed_rollout(storage,(.2,.8),pilot_metadata=identity)
    assert telemetry['selection_count']==2
    assert telemetry['requested_gain_actions']['sampled_action']['clipped']['mean']==[-1.,-1.,0.,.5,1.,1.]
    assert 'sampled_action' not in telemetry
    if setting=='fixed_nominal':
        assert telemetry['applied_fixed_nominal_gains_kp']==[256.,384.,384.,256.,192.,128.]
        with pytest.raises(ValueError):summarize_impact_speed_rollout(storage,(.2,.8))
    storage.distribution_params[2][...,0]=0
    with pytest.raises(ValueError):summarize_impact_speed_rollout(storage,(.2,.8),pilot_metadata=identity)


def test_forged_pilot_rollout_metadata_cannot_relax_legacy_mask():
    from tests.test_impact_speed_contract import _storage
    from src.tasks.hammer.rl.impact_speed_contract import summarize_impact_speed_rollout
    with pytest.raises(ValueError):summarize_impact_speed_rollout(_storage(),(.2,.8),pilot_metadata={'setting':'fixed_nominal'})


@pytest.mark.parametrize('setting',PILOT_SETTINGS)
def test_wrong_controller_mode_does_not_partially_mutate_cfg(setting):
    from tests.test_spline_speed_variants import config_value
    cfg=pilot_env_cfg(play=False,setting=setting);before=config_value(cfg)
    with pytest.raises(ValueError,match='pilot'):
        configure_impact_speed_controller(cfg,sampled_pd500=False,gain_mode='fixed')
    assert config_value(cfg)==before


def test_variable_pilot_cannot_hide_gain_actions_or_forge_identity():
    from copy import deepcopy
    from tests.test_impact_speed_contract import _storage
    from tests.test_spline_exploration_pilot_contract import pilot_env,api
    from src.tasks.hammer.rl.impact_speed_contract import summarize_impact_speed_rollout
    from src.tasks.hammer.rl.spline_exploration_pilot_contract import validate_pilot_identity
    identity=api().pilot_metadata(pilot_env());storage=_storage();storage.distribution_params[2][...,6:12]=0
    with pytest.raises(ValueError):summarize_impact_speed_rollout(storage,(.2,.8),pilot_metadata=identity)
    forged=deepcopy(identity);forged['likelihood_gain_mask']=0
    with pytest.raises(ValueError):validate_pilot_identity(forged)


@pytest.mark.integration
def test_fixed_and_variable_pilot_preserve_identical_actual_plant_metadata(tmp_path):
    from src.tasks.hammer.rl.impact_speed_contract import build_impact_speed_metadata,validate_impact_speed_metadata
    from src.tasks.hammer.rl.impact_speed_wrapper import configure_impact_speed_experiment
    from mjlab.envs import ManagerBasedRlEnv
    from copy import deepcopy
    result={}
    for setting,mode in [('vic_baseline','variable'),('fixed_nominal','fixed')]:
        cfg=pilot_env_cfg(play=False,setting=setting);cfg.scene.num_envs=2
        configure_impact_speed_experiment(cfg,bounds=(1.,1.5),cost=.8493676,mode='policy')
        configure_impact_speed_controller(cfg,sampled_pd500=True,gain_mode=mode)
        env=ManagerBasedRlEnv(cfg,device='cpu')
        try:
            install_impact_speed_controller(env,sampled_pd500=True,gain_mode=mode)
            result[setting]=build_impact_speed_metadata(env,1.)
            assert set(result[setting]['pilot_physical_treatment'])=={'reference','guidance','load'}
        finally:env.close()
    assert result['fixed_nominal']['pilot_physical_treatment']==result['vic_baseline']['pilot_physical_treatment']
    corrupt=deepcopy(result['fixed_nominal'])
    corrupt['pilot_physical_treatment']['load']['body_mass_kg'][0]+=1.
    with pytest.raises(ValueError,match='mismatch'):validate_impact_speed_metadata(corrupt,result['fixed_nominal'])
