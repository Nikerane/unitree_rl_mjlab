import pytest
import torch

from scripts.u20_constraint_screen import CHANNELS, LIMITS, apply_constraint, ceiling


@pytest.mark.parametrize("arm", LIMITS)
def test_modes_and_schedules(arm):
    start, end = LIMITS[arm]
    assert ceiling(arm, 0) == start and ceiling(arm, 199) == pytest.approx(end)
    assert ceiling(arm, 100) == pytest.approx(start + (end - start) * 100 / (159 if arm in ("softcurr","speedramp90","speedramp100") else 199))
    margins = {f"joint_{name}_excess": torch.tensor([[-1.,-2.], [1.,-.1], [-.5,-.4]])
               for name in CHANNELS}
    margins["joint_peak_torque_excess"][2, 1] = 4.
    probabilities = {name: torch.clamp(x, min=0., max=4.) / 8. for name,x in margins.items()}
    at_end = apply_constraint(arm, probabilities, margins, end)["combined"]
    expected = [0., 1., 1.] if arm == "hard" else [0., end * .25, end]
    if arm in ("speedramp90","speedconst90","speedramp100","speedconst100"):
        expected = [0., end * .25, .50]
    torch.testing.assert_close(at_end, torch.tensor(expected))


def test_invalid_clock():
    for index in (-1, 200):
        with pytest.raises(ValueError):
            ceiling("ramp50", index)
