import pytest

from scripts.karolina_z1_discovery import budget_estimate, campaign_start, checkpoint_indices, run_spec


def test_matrix_is_fresh_and_balanced():
    cells = [run_spec(i) for i in range(12)]
    assert {(c['variant'], c['seed']) for c in cells} == {
        (arm, seed) for arm in ('O-long', 'A', 'N', 'R') for seed in (30, 31, 32)
    }
    assert all(c['iterations'] == 1000 and c['worlds'] == 1024
               and c['fresh_initialization'] for c in cells)
    for index in (-1, 12, True):
        with pytest.raises(ValueError):
            run_spec(index)


def test_update_cap_and_checkpoint_completion_counts():
    with pytest.raises(ValueError):
        run_spec(0, iterations=1001)
    assert checkpoint_indices(1000) == (0, 99, 249, 499, 999)
    assert checkpoint_indices(2) == (0, 1)


def test_main_payload_cannot_start_its_clock_after_imports(tmp_path):
    import json
    with pytest.raises(RuntimeError, match='Slurm allocation clock'):
        campaign_start(tmp_path)
    path = tmp_path / 'campaign-start.json'
    path.write_text(json.dumps(dict(epoch=123., budget_seconds=43200,
                                   training_reserve_seconds=36000,
                                   clock_origin='first_training_Slurm_allocation')))
    assert campaign_start(tmp_path) == 123.
    path.write_text(json.dumps(dict(epoch=123., budget_seconds=43200,
                                   training_reserve_seconds=36000,
                                   clock_origin='payload_start')))
    with pytest.raises(RuntimeError, match='contract drift'):
        campaign_start(tmp_path)


def test_budget_uses_one_gpu_per_remaining_cell_and_cannot_hide_slow_arm():
    fast = budget_estimate([5., 6., 7., 8.], initialization_s=120,
                           evaluation_s_per_cell=1000, backup_s=600,
                           cell_count=11, concurrent_cells=11)
    assert fast['waves'] == 1
    assert fast['concurrent_cells'] == 11
    assert fast['training_seconds'] == 10000
    assert fast['wall_seconds'] == 11840
    assert fast['feasible']
    slow = budget_estimate([5., 6., 7., 29.], initialization_s=120,
                           evaluation_s_per_cell=1000, backup_s=600,
                           cell_count=11, concurrent_cells=11)
    assert not slow['feasible']
    with pytest.raises(ValueError):
        budget_estimate([5.] * 3, initialization_s=0,
                        evaluation_s_per_cell=0, backup_s=0)
