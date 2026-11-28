import pytest
import torch

from scripts.z1_safety_factorial_preflight import probability_probe, check_payment, check_nominal_gains
from src.tasks.hammer.rl.reward_exploration038 import ExplorationGaussian038


@pytest.mark.parametrize('fixed',[False,True])
def test_actual_gaussian_gain_mask_retains_draws_and_excludes_only_fixed_gradients(fixed):
    distribution=ExplorationGaussian038(13,mode='independent',fixed_nominal=fixed,feature_dim=4)
    distribution.activity_mask=torch.ones(32,13)
    distribution.activity_mask[:,12]=0
    if fixed:distribution.activity_mask[:,6:12]=0
    rng=torch.random.get_rng_state().clone()
    result=probability_probe(distribution,torch.zeros(32,13),fixed=fixed)
    assert result['all13_draws_nonzero']
    assert result['gain_logprob_gradient_zero']==fixed
    assert torch.equal(rng,torch.random.get_rng_state())


def test_due_terminal_reserve_is_included_and_wrong_fraction_rejected():
    record=dict(earned=2.,early_paid=1.,reserve_paid=1.,discarded=0.,unpaid=0.)
    check_payment(record,early_fraction=.5,expected_earned=2.)
    with pytest.raises(ValueError):check_payment(record,early_fraction=.25,expected_earned=2.)
    with pytest.raises(ValueError):check_payment({**record,'unpaid':.1},early_fraction=.5,expected_earned=2.)


def test_nominal_check_rejects_executed_gain_drift():
    kp=torch.tensor([256,384,384,256,192,128]).expand(32,-1).float()
    kd=torch.full((32,6),6.4)
    check_nominal_gains(kp,kd)
    with pytest.raises(ValueError):check_nominal_gains(kp+1,kd)


def test_actual_tranche_boundary_gate_requires_recorded_elapsed_and_terminal_reserve():
    import numpy as np
    from scripts.z1_safety_factorial_preflight import check_tranche_timing
    row=dict(active=np.ones((2,32),bool),elapsed=np.broadcast_to(np.array([201,801])[:,None],(2,32)).copy(),
        true_done=np.broadcast_to(np.array([False,True])[:,None],(2,32)).copy())
    row['ledger.early_paid']=np.broadcast_to(np.array([1.,0.])[:,None],(2,32))
    row['ledger.reserve_paid']=np.broadcast_to(np.array([0.,1.])[:,None],(2,32))
    check_tranche_timing(row)
    row['elapsed'][0,0]=199
    with pytest.raises(ValueError,match='boundary'):check_tranche_timing(row)
    row['elapsed'][0,0]=201
    row['true_done'][1,0]=False
    with pytest.raises(ValueError,match='before reset'):check_tranche_timing(row)
