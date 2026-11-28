"""Explicit reward-only ablation, exact legacy identity, fail-closed checkpoint loading."""
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json

import pytest

from src.tasks.hammer.config.z1.spline_exploration038_cfg import (
    disable_impulse_reward, exploration_env_cfg,
)
from src.tasks.hammer.rl.exploration038_contract import identity, metadata038, validate_identity
from tests.test_exploration038_contract import live_env, models


LEGACY_HASHES = dict(
    independent='cf9502fe60f144658d335a6cd5a7191de7e2537536372049522b733373a9a8d7',
    dependent='3525919c7152f1c45159d12ad27f18330646de87a6d2963f38055d30da661b28',
    gsde='23ae05c58f134a3e9309322172be51052ea18de8970d8bfc9401a4df2775fd52',
    fixed_nominal='10121961a9054cf9548a18ccd4bbb1769758f02ec9951103d5281921297bb12b')


@pytest.mark.parametrize('setting', LEGACY_HASHES)
def test_legacy_on_identity_is_byte_exact(setting):
    marker = identity(setting)
    assert hashlib.sha256(json.dumps(marker, sort_keys=True, separators=(',', ':')).encode()).hexdigest() == LEGACY_HASHES[setting]
    assert identity(setting, 4.) == marker
    assert validate_identity(marker) == marker


def test_off_helper_changes_only_reward_weight_and_explicit_owner_flag():
    from tests.test_spline_speed_variants import config_value
    cfg = exploration_env_cfg(play=False, setting='independent')
    expected = asdict(cfg)
    expected['rewards']['delivered_impulse']['weight'] = 0.
    expected['metrics']['native_depth_owner031']['params']['impulse_reward_weight'] = 0.
    assert disable_impulse_reward(cfg) is cfg
    assert config_value(asdict(cfg)) == config_value(expected)
    assert exploration_env_cfg(play=False, setting='independent').rewards['delivered_impulse'].weight == 4.
    with pytest.raises(ValueError):
        disable_impulse_reward(cfg)


@pytest.mark.parametrize('setting', ['dependent', 'gsde', 'fixed_nominal'])
def test_off_rejects_other_exploration_modes_without_mutation(setting):
    cfg = exploration_env_cfg(play=False, setting=setting)
    with pytest.raises(ValueError): disable_impulse_reward(cfg)
    assert cfg.rewards['delivered_impulse'].weight == 4.
    assert 'impulse_reward_weight' not in cfg.metrics['native_depth_owner031'].params
    with pytest.raises(ValueError): identity(setting, 0.)


def off_env():
    env = live_env()
    disable_impulse_reward(env.cfg)
    env._z1_depth_credit031.impulse_reward_weight = 0.
    env.metrics_manager.cfg['native_depth_owner031'].params['impulse_reward_weight'] = 0.
    env.reward_manager.get_term_cfg('delivered_impulse').weight = 0.
    return env


def test_off_identity_loads_models_but_cannot_cross_load_on_checkpoint():
    from src.tasks.hammer.rl.exploration038_contract import validate_models
    from src.tasks.hammer.rl.impact_speed_contract import validate_impact_speed_metadata
    marker = metadata038(off_env())
    assert marker == identity('independent', 0.)
    assert marker['schema_version'] == 'spline_exploration038_impulse_reward_off_v1'
    assert marker['impulse']['weight'] == 0.
    assert marker['added_rewards']['delivered_impulse'] is False
    off = {'schema_version': 'impact_speed_v1', 'spline_exploration038': marker}
    on = dict(off, spline_exploration038=identity('independent'))
    validate_models(*models(), off)
    validate_impact_speed_metadata(deepcopy(off), off)
    for saved, expected in ((on, off), (off, on)):
        with pytest.raises(ValueError): validate_impact_speed_metadata(saved, expected)


@pytest.mark.parametrize('fault', ['configured_flag', 'live_flag', 'live_boolean_flag', 'owner_flag',
    'configured_weight', 'live_weight', 'constraint', 'depth_reward'])
def test_off_live_contract_still_rejects_partial_opt_in_and_native_drift(fault):
    env = off_env()
    if fault == 'configured_flag': env.cfg.metrics['native_depth_owner031'].params.pop('impulse_reward_weight')
    elif fault == 'live_flag': env.metrics_manager.cfg['native_depth_owner031'].params.pop('impulse_reward_weight')
    elif fault == 'live_boolean_flag': env.metrics_manager.cfg['native_depth_owner031'].params['impulse_reward_weight'] = False
    elif fault == 'owner_flag': env._z1_depth_credit031.impulse_reward_weight = 4.
    elif fault == 'configured_weight': env.cfg.rewards['delivered_impulse'].weight = 4.
    elif fault == 'live_weight': env.reward_manager.get_term_cfg('delivered_impulse').weight = 4.
    elif fault == 'constraint': env.metrics_manager.cfg['cat_soft'].func._imp_max_p = 0.
    else: env.cfg.rewards['native_depth_completion031'].weight = 0.
    with pytest.raises(ValueError): metadata038(env)


@pytest.mark.parametrize('fault', ['missing_weight', 'weight_only', 'on_flag_only', 'bad_schema', 'bool_weight', 'arbitrary_weight'])
def test_marker_cannot_relabel_or_partially_disable_reward(fault):
    marker = identity('independent')
    if fault == 'missing_weight': marker['impulse'].pop('weight')
    elif fault == 'weight_only': marker['impulse']['weight'] = 0.
    elif fault == 'on_flag_only': marker['added_rewards']['delivered_impulse'] = False
    elif fault == 'bad_schema': marker = dict(identity('independent', 0.), schema_version='spline_exploration038_v1')
    elif fault == 'bool_weight': marker['impulse']['weight'] = False
    else: marker['impulse']['weight'] = 1.
    with pytest.raises(ValueError): validate_identity(marker)
