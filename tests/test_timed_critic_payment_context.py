"""Exclude four privileged payment columns from the critic network input."""
import torch
from scripts import z1_u22_timed_pair as timed


def test_payment_context_disabled_at_network_boundary_preserves_physical_inputs():
    native=torch.arange(94.).reshape(2,47)
    original=native.clone()
    assert timed.critic_payment_inputs(native,enabled=True) is native
    filtered=timed.critic_payment_inputs(native,enabled=False)
    assert filtered.shape==(2,43)
    torch.testing.assert_close(filtered,native[:,:43])
    torch.testing.assert_close(native,original)
