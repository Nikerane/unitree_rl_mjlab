"""Checkpoint caller supplies opt-in pilot semantics without changing legacy calls."""
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize('pilot', [False, True])
def test_checkpoint_summary_dispatches_only_explicit_pilot_metadata(monkeypatch, pilot):
    import src.tasks.hammer.rl.runner as module

    marker = {'setting': 'fixed_nominal'}
    metadata = {'speed_bounds_mps': [1., 1.5]}
    if pilot:
        metadata['spline_exploration_pilot'] = marker
    runner = object.__new__(module.HammerOnPolicyRunner)
    runner.env = SimpleNamespace(
        unwrapped=SimpleNamespace(action_manager=SimpleNamespace(
            active_terms=('joint_position', 'joint_stiffness', 'strike_speed'))),
        clip_actions=1.)
    runner.alg = SimpleNamespace(actor=object(), critic=object(), storage=object())
    runner._impact_speed_phase_transition = None
    monkeypatch.setattr(module, 'build_impact_speed_metadata', lambda *args: metadata)
    monkeypatch.setattr(module, 'validate_impact_speed_models', lambda *args: None)
    monkeypatch.setattr(module, 'pressure_hook', lambda env: None)
    calls = []

    if pilot:
        def summary(storage, bounds, *, pilot_metadata):
            assert pilot_metadata is marker
            calls.append('pilot')
    else:
        def summary(storage, bounds):
            calls.append('legacy')
    monkeypatch.setattr(module, 'summarize_impact_speed_rollout', summary)

    class ReachedParent(Exception):
        pass

    def parent_save(self, path, infos):
        assert infos['impact_speed_contract'] is metadata
        raise ReachedParent

    monkeypatch.setattr(module.MjlabOnPolicyRunner, 'save', parent_save)
    with pytest.raises(ReachedParent):
        runner.save('/not-written.pt')
    assert calls == ['pilot' if pilot else 'legacy']
