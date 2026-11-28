"""Campaign gates prevent accidental treatment mixing and unbounded runs."""
import importlib
from pathlib import Path
import pytest


def runner():
    return importlib.import_module('scripts.vega_spline_overnight')


def test_six_fresh_cells_have_matched_seeds_and_no_external_arm():
    m=runner()
    specs=[m.run_spec(i) for i in range(6)]
    assert [(s['variant'],s['seed']) for s in specs]==[('B',20),('O',20),('P',20),('B',21),('O',21),('P',21)]
    assert all(s['worlds']==1024 and s['iterations']==500 and s['speed_mode']=='policy' for s in specs)
    for bad in (-1,6,True):
        with pytest.raises(ValueError):m.run_spec(bad)
    with pytest.raises(ValueError):m.run_spec(0,iterations=501)


def test_required_checkpoints_use_completed_update_counts():
    m=runner()
    assert m.checkpoint_indices(500)==(0,99,249,499)
    assert m.checkpoint_indices(2)==(0,1)
    assert m.checkpoint_indices(250)==(0,99,249)


def test_smoke_gate_requires_every_variant_and_exact_source(tmp_path):
    m=runner(); identity={'sha256':'abc'}
    import json
    (tmp_path/'PASS').write_text(json.dumps({'variants':['B','O'],'source_identity':identity}))
    with pytest.raises(ValueError):m.require_smoke_pass(tmp_path,identity)
    (tmp_path/'PASS').write_text(json.dumps({'variants':['B','O','P'],'iterations':2,'worlds':32,'source_identity':identity}))
    m.require_smoke_pass(tmp_path,identity)
    with pytest.raises(ValueError):m.require_smoke_pass(tmp_path,{'sha256':'changed'})


def test_training_schedule_preserves_contiguous_learning_and_is_fresh():
    m=runner(); cfg=m.training_config(m.run_spec(0))
    assert cfg.agent.max_iterations==500
    assert cfg.agent.save_interval==1
    assert cfg.agent.resume is False
    assert cfg.qualification_checkpoint is None
    assert cfg.speed_mode=='policy' and cfg.speed_bounds==(1.,1.5)


def test_eval_cohorts_are_balanced_and_separate_from_training():
    m=runner()
    for updates,n in ((100,96),(250,96),(500,384)):
        cmd=m.evaluation_command('B',Path('model.pt'),Path('out'),updates)
        assert cmd[cmd.index('--num-envs')+1]==str(n)
        assert '--balanced-routes' in cmd
        assert '--contact-safety-summary' in cmd
        assert cmd[cmd.index('--seed')+1] not in ('20','21')


def test_budget_estimate_uses_slowest_treatment_and_eval_reserve():
    m=runner()
    estimate=m.budget_estimate([9.,10.,12.],initialization_s=180,evaluation_s_per_cell=2700)
    assert estimate['training_seconds']==15000
    assert estimate['wall_seconds']==20760
    assert estimate['feasible'] is True
    assert m.budget_estimate([30.,30.,30.],initialization_s=180,evaluation_s_per_cell=2700)['feasible'] is False


def test_training_gate_rejects_stale_startup_or_infeasible_qualification(tmp_path):
    import json
    m=runner(); identity={'sha256':'verified'}
    def write(start_identity,budget=True):
        (tmp_path/'STARTUP_PASS.json').write_text(json.dumps({'gate':'PASS','source_identity':start_identity}))
        (tmp_path/'QUALIFICATION_PASS.json').write_text(json.dumps({'gate':'PASS','source_identity':identity,'variants':['B','O','P'],'budget_estimate':{'feasible':budget}}))
    write({'sha256':'stale'})
    with pytest.raises(ValueError):m.require_training_gates(tmp_path,identity)
    write(identity,False)
    with pytest.raises(ValueError):m.require_training_gates(tmp_path,identity)
    write(identity)
    m.require_training_gates(tmp_path,identity)


def test_late_allocations_cannot_start_training_after_reserve_deadline():
    m=runner()
    assert m.training_allowed(100.,now=21699.) is True
    assert m.training_allowed(100.,now=21700.) is False
    assert m.training_allowed(100.,now=28900.) is False
