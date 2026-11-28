"""Real CPU training smoke: two cells, two worlds, two updates, 192 transitions.

Uses the training task and real PPO updates, initial gate, trace and save path.
This is software preparation only, not a policy evaluation or campaign result.
"""
import json
import os
from pathlib import Path
import shutil

import pytest

pytestmark = pytest.mark.integration


@pytest.fixture(scope='module')
def paired_initial_states():
    return {}


@pytest.mark.parametrize('index', [0, 1])
def test_actual_train_adapter_trace_and_checkpoint_path(tmp_path, monkeypatch, index, paired_initial_states):
    from scripts import z1_credit_critic_training as adapter
    from scripts.train import run_train
    from scripts.z1_credit_critic_campaign import validate_trace

    assert os.environ.get('CUDA_VISIBLE_DEVICES', '') == ''
    base = Path(os.environ.get('Z1_CREDIT_SMOKE_OUTPUT', str(tmp_path / 'smoke'))).resolve()
    assert shutil.disk_usage(base.parent).free >= 600 * 1024**2
    base.mkdir(exist_ok=True)
    output = base / f'cell{index}'
    output.mkdir(exist_ok=False)
    monkeypatch.setattr(adapter, 'UPDATES', 2)
    monkeypatch.setattr(adapter, 'WORLDS', 2)
    monkeypatch.setattr(adapter, 'SAVE_INDICES', (0, 1))
    task, cfg = adapter.build_train_config(index)
    cfg.agent.upload_model = False
    assert cfg.env.scene.num_envs == 2
    assert cfg.agent.max_iterations == 2
    assert cfg.agent.num_steps_per_env == 24
    assert cfg.env.episode_length_s == 20.
    assert cfg.agent.resume is False
    reference = None
    if index == 1:
        assert 0 in paired_initial_states, 'paired current cell must execute before event cell'
        reference = paired_initial_states[0]
    with adapter.selected_checkpoint_saves(index, output) as saved:
        with adapter.matched_initial_state_gate(index, output, enable_trace=True,
                reference_initial_state=reference) as initial:
            run_train(task, cfg, output / 'train')
    assert len(initial) == 1
    assert initial[0]['actual_counter'] == 0
    assert initial[0]['critic_width'] == (43 if index == 0 else 47)
    paired_initial_states[index] = initial[0]
    if reference is not None:
        for key in adapter.COMMON_INITIAL_HASHES:
            assert initial[0]['hashes'][key] == reference['hashes'][key]
        for key in ('actor_sha256', 'critic_shared43_sha256'):
            assert initial[0]['initial_observations'][key] == reference['initial_observations'][key]
    assert initial[0]['cell']['worlds'] == 2
    assert [row['iteration'] for row in saved] == [0, 1, 1]
    assert [row['common_step_counter'] for row in saved] == [24, 48, 48]
    assert saved[-1]['deduplicated_final_save'] is True
    # Hashes are captured from live models after actual PPO updates.
    assert saved[0]['hashes']['actor'] != initial[0]['hashes']['actor']
    assert saved[1]['hashes']['critic'] != saved[0]['hashes']['critic']
    assert sorted(p.name for p in (output / 'train').glob('model_*.pt')) == ['model_0.pt', 'model_1.pt']
    rows = [json.loads(line) for line in (output / 'training-trace.jsonl').read_text().splitlines()]
    assert [row['update'] for row in rows] == [0, 1]
    for update, row in enumerate(rows):
        validate_trace(row, update)
    assert all(row['world_ids'] == [0, 1] and len(row['steps']) == 24 for row in rows)
    assert all('stored' in step and 'pre_reset' in step for row in rows for step in row['steps'])
