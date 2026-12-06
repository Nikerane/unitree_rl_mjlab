"""Standalone clock invariants for the U20 GPU preflight."""
import torch

from scripts.u20_reference_clock import ReferenceClock


def test_full_reference_budget_and_no_waiting_credit():
    for mode in ("fixed1", "half", "mixed", "learned"):
        clock = ReferenceClock(mode, 3, "cpu", 19., 7.)
        total = torch.zeros(3)
        counts = torch.zeros(3)
        requests = torch.tensor([-1., 0., 1.])
        for k in range(50):
            old = clock.step.clone()
            clock.advance(requests)
            torch.testing.assert_close(clock.progress, (clock.step-old) / 19.)
            assert (clock.progress >= 0).all() and (clock.step <= 19.).all()
            assert (clock.rate >= .5).all() and (clock.rate <= (2. if mode=="learned" else 1.)).all()
            counts += clock.progress > 0.
            total += .9 * clock.progress
        torch.testing.assert_close(total, torch.full_like(total,.9))
        assert not clock.progress.any()
        if mode == "learned":
            assert counts.tolist() == [38,19,10]
        if mode == "fixed1":
            assert counts.tolist() == [19,19,19]
        if mode == "half":
            assert counts.tolist() == [38,38,38]


def test_rate_slew_and_independent_reset():
    clock = ReferenceClock("learned", 2, "cpu", 19., 7.)
    clock.advance(torch.tensor([-1., 1.]))
    torch.testing.assert_close(clock.rate, torch.tensor([.5, 2.]))
    clock.advance(torch.tensor([1., -1.]))
    torch.testing.assert_close(clock.rate, torch.tensor([.6, 1.9]))
    clock.reset(torch.tensor([0]))
    torch.testing.assert_close(clock.step, torch.tensor([0., 3.945]))
    torch.testing.assert_close(clock.rate, torch.tensor([1., 1.9]))
    assert clock.progress[0] == 0.

def test_learned_first_solve_phase_and_neutral_parity():
    learned = ReferenceClock("learned", 3, "cpu", 19., 7.)
    baseline = ReferenceClock("fixed1", 3, "cpu", 19., 7.)
    requests = torch.tensor([-1., 0., 1.])
    for step in range(40):
        learned.advance(requests)
        baseline.advance(requests)
        torch.testing.assert_close(learned.step[1], baseline.step[1], atol=0,rtol=0)
        torch.testing.assert_close(learned.progress[1], baseline.progress[1], atol=0,rtol=0)
        if step == 0:
            torch.testing.assert_close(10*learned.step, torch.tensor([5.,10.,20.]))
        if step == 9:
            torch.testing.assert_close(learned.progress[2], torch.tensor(1./19.))
        if step >= 10:
            assert learned.progress[2] == 0.


def test_integrates_each_substep_during_slew():
    clock = ReferenceClock("learned", 2, "cpu", 19., 7.)
    clock.advance(torch.tensor([-1.,1.]))
    clock.advance(torch.tensor([1.,-1.]))
    torch.testing.assert_close(clock.mean_rate, torch.tensor([.555, 1.945]))
    torch.testing.assert_close(clock.rate, torch.tensor([.6, 1.9]))
    torch.testing.assert_close(clock.step, torch.tensor([1.055, 3.945]))


def test_fixture_expansion_keeps_checkpoint_dtype_and_device():
    from scripts.u20_reference_clock import expand_fixture
    from types import SimpleNamespace
    # Vega loads warm tensors on CPU and puts the fresh network on the GPU.
    # A dtype mismatch checks the conversion on CPU-only hosts too.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for name in ("actor", "critic"):
        for key, width, insertion in (("mlp.0.weight",56,55 if name=="actor" else 56),
                                      ("obs_normalizer._std",55,54 if name=="actor" else 55)):
            value = torch.arange(width, dtype=torch.float32).reshape(1,-1)
            dest = torch.full((1,width+1),.125, dtype=torch.float64, device=device)
            network = SimpleNamespace(state_dict=lambda: {key:dest})
            expanded = expand_fixture({key:value}, network, name)[key]
            assert expanded.device == value.device and expanded.dtype == value.dtype
            torch.testing.assert_close(expanded[:,insertion], torch.tensor([.125]))
            torch.testing.assert_close(torch.cat((expanded[:,:insertion],expanded[:,insertion+1:]), dim=1), value)
