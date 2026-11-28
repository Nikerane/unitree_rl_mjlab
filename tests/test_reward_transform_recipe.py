from dataclasses import asdict
import pytest
from scripts.z1_reward_transform import build_config
from scripts.z1_exploration038 import build_train_config

@pytest.mark.parametrize('index', [0,1,2])
def test_only_algorithm_transform_changes(index):
    task, original = build_train_config(index, reference_id='D22')
    for transform in ('preserve_negative','reference_clipped'):
        selected_task, cfg = build_config(index, transform)
        assert selected_task == task
        expected = asdict(original.agent)
        expected['algorithm']['cat_reward_transform'] = transform
        assert asdict(cfg.agent) == expected
        assert repr(cfg.env) == repr(original.env)
        for field in ('speed_bounds','speed_cost','speed_mode','sampled_pd500','sampled_pd500_gain_mode'):
            assert getattr(cfg,field) == getattr(original,field)

@pytest.mark.parametrize('value', ['unknown', None])
def test_invalid_transform(value):
    with pytest.raises(ValueError): build_config(0,value)
