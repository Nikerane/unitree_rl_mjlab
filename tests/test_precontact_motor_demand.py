"""Check the motor-demand channel's contact boundary and independent resets."""

from types import SimpleNamespace

import pytest
import torch

from src.tasks.hammer.cat.constraint_manager import CaT
from src.tasks.hammer.rl.motor_demand import install_motor_demand


@pytest.mark.parametrize("max_p", [.2, .5])
def test_contact_latch_preserves_precontact_peak_and_reopens_only_reset_world(max_p):
    limits = torch.tensor([30., 60., 30., 30., 30., 30.])
    pd = SimpleNamespace(ids=torch.arange(6), limits=torch.stack((-limits, limits), dim=1),
                         requested_torque=limits.expand(2, 6).clone())
    sensor = SimpleNamespace(data=SimpleNamespace(found=torch.zeros(2, 1)))
    hook = SimpleNamespace(_cat=CaT())
    manager = SimpleNamespace(cfg={"cat_soft": SimpleNamespace(func=hook)},
                              compute_substep=lambda: None)
    env = SimpleNamespace(metrics_manager=manager, _sampled_pd500=pd,
                          scene={"hammer_nail_contact": sensor}, cfg=SimpleNamespace(decimation=3),
                          episode_length_buf=torch.zeros(2, dtype=torch.long), num_envs=2, device="cpu")
    install_motor_demand(SimpleNamespace(env=SimpleNamespace(unwrapped=env)), max_p=max_p)

    key = "joint_precontact_motor_demand"
    pd.requested_torque[0, 1] = -90.
    manager.compute_substep()
    sensor.data.found[0, 0] = 1.
    pd.requested_torque[0, 1] = 600.
    pd.requested_torque[1, 4] = 60.
    manager.compute_substep()
    sensor.data.found.zero_()
    manager.compute_substep()
    hook._peak_contact_update()

    expected = torch.zeros(2, 6)
    expected[0, 1], expected[1, 4] = .5, 1.
    torch.testing.assert_close(hook._cat.raw_constraints[key], expected)
    torch.testing.assert_close(hook._cat.get_probs(), torch.tensor([max_p, max_p]))

    # World zero has separated but has not reset. World one resets independently.
    env.episode_length_buf[:] = torch.tensor([1, 0])
    pd.requested_torque.fill_(0.)
    pd.requested_torque[0, 1] = 600.
    pd.requested_torque[1, 4] = -45.
    for _ in range(3):
        manager.compute_substep()
    hook._peak_contact_update()

    expected.zero_()
    expected[1, 4] = .5
    torch.testing.assert_close(hook._cat.raw_constraints[key], expected)
    torch.testing.assert_close(hook._cat.get_probs(), torch.tensor([0., max_p * .5 / .975]))
    assert pd.requested_torque[0, 1] == 600.
