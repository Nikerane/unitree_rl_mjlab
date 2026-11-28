"""Single-clip phase holds at completion; old checkpoints retain wrapping."""

import pytest
import torch

from scripts.z1_u22_timed_pair import recorded_time_phase


def test_phase_holds_at_one_after_the_reference_ends():
    elapsed = torch.tensor([0., .25, .5, .75, 1., 1.25, 5., -.25])
    expected = torch.tensor([0., .25, .5, .75, 1., 1., 1., 0.])
    torch.testing.assert_close(recorded_time_phase(elapsed, 1., 1.), expected)


@pytest.mark.parametrize("duration, cutoff", [(.38, 19), (.41, 21), (.73, 37)])
def test_phase_uses_selected_recording_duration(duration, cutoff):
    steps = torch.arange(cutoff + 12)
    phase = recorded_time_phase(steps, .02, duration)
    expected = (steps * (.02 / duration)).clamp(0., 1.)
    torch.testing.assert_close(phase, expected)
    assert phase[0] == 0.
    assert ((phase >= 0.) & (phase <= 1.)).all()
    assert (phase[cutoff:] == 1.).all()


def test_phase_reset_is_per_environment():
    phase = recorded_time_phase(torch.tensor([0, 21, 31, 250]), .02, .41)
    torch.testing.assert_close(phase, torch.tensor([0., 1., 1., 1.]))


def test_legacy_checkpoint_can_retain_wrapped_phase():
    elapsed = torch.tensor([0., .25, .5, .75, 1., 1.25, -.25])
    expected = torch.tensor([0., .25, .5, .75, 0., .25, .75])
    torch.testing.assert_close(
        recorded_time_phase(elapsed, 1., 1., wrap=True), expected)


@pytest.mark.parametrize("duration", [0., -1.])
def test_phase_requires_a_positive_recording_duration(duration):
    with pytest.raises(ValueError, match="positive"):
        recorded_time_phase(torch.tensor([0]), .02, duration)
