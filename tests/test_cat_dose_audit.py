"""Tests for fixed-trace, evaluation-only CaT dose attribution."""

import importlib

import pytest
import torch


def audit():
    return importlib.import_module("scripts.cat_dose_audit")


def valid_contract():
    return {
        "safety": {
            "cat_soft": {
                "max_p": .5, "min_p": 0., "tau": .95,
                "imp_max_p": .2, "limit": 3.1415,
                "use_vel": True, "use_impulse": True,
                "vel_detection": "substep",
                "imp_limit": [.369, .246, .738, .369, .246, .0164],
            },
            "substep_impulse": {"event_window_substeps": 200},
        },
    }


def test_counterfactual_recomputes_each_component_then_max_and_winner():
    module = audit()
    margin = torch.tensor([[.5, .4], [.5, .4]])
    denominator = torch.ones_like(margin)
    load = torch.tensor([[.40, 0.], [.26, 0.]])
    baseline_velocity = torch.tensor([[.25, .20], [.25, .20]])
    baseline_delta = torch.tensor([.40, .26])

    result = module.counterfactual_components(
        margin, denominator, load,
        baseline_max_p=.5, target_max_p=.75, min_p=0.,
        observed_velocity_per_joint=baseline_velocity,
        observed_combined_delta=baseline_delta,
    )

    torch.testing.assert_close(result["delta_velocity_baseline"], torch.tensor([.25, .25]))
    torch.testing.assert_close(result["delta_velocity_target"], torch.tensor([.375, .375]))
    torch.testing.assert_close(result["delta_load"], torch.tensor([.40, .26]))
    torch.testing.assert_close(result["delta_baseline"], baseline_delta)
    torch.testing.assert_close(result["delta_target"], torch.tensor([.40, .375]))
    assert result["winner_baseline"].tolist() == [module.WINNER_LOAD, module.WINNER_LOAD]
    assert result["winner_target"].tolist() == [module.WINNER_LOAD, module.WINNER_VELOCITY]
    assert result["winner_joint_target"].tolist() == [0, 0]
    torch.testing.assert_close(result["load_per_joint"], load)


@pytest.mark.parametrize("mutation", ["denominator", "observed_velocity", "combined"])
def test_counterfactual_rejects_inconsistent_or_invalid_replay_evidence(mutation):
    module = audit()
    margin = torch.tensor([[.5, 0.]])
    denominator = torch.ones_like(margin)
    load = torch.zeros_like(margin)
    kwargs = dict(
        observed_velocity_per_joint=torch.tensor([[.25, 0.]]),
        observed_combined_delta=torch.tensor([.25]),
    )
    if mutation == "denominator":
        denominator[0, 0] = 0.
    elif mutation == "observed_velocity":
        kwargs["observed_velocity_per_joint"][0, 0] = .2
    else:
        kwargs["observed_combined_delta"][0] = .2

    with pytest.raises(ValueError):
        module.counterfactual_components(
            margin, denominator, load, baseline_max_p=.5,
            target_max_p=.75, min_p=0., **kwargs,
        )


def test_counterfactual_preserves_none_tie_and_probability_saturation_semantics():
    module = audit()
    margin = torch.tensor([[.5, .0], [-.1, 0.], [2., 0.]])
    denominator = torch.ones_like(margin)
    load = torch.tensor([[.25, 0.], [0., 0.], [.2, 0.]])
    result = module.counterfactual_components(
        margin, denominator, load, baseline_max_p=.5, target_max_p=.75, min_p=0.,
        observed_velocity_per_joint=torch.tensor([[.25, 0.], [0., 0.], [.5, 0.]]),
        observed_combined_delta=torch.tensor([.25, 0., .5]),
    )

    assert result["winner_baseline"].tolist() == [module.WINNER_TIE, module.WINNER_NONE,
                                                  module.WINNER_VELOCITY]
    assert result["winner_joint_baseline"].tolist() == [-1, -1, 0]
    assert result["winner_target"].tolist() == [module.WINNER_VELOCITY, module.WINNER_NONE,
                                                module.WINNER_VELOCITY]
    torch.testing.assert_close(result["delta_velocity_target"], torch.tensor([.375, 0., .75]))
    torch.testing.assert_close(result["delta_load"], result["delta_load_target"])


def test_recorded_gpu_component_is_authoritative_for_baseline_near_tie():
    module = audit()
    recorded_velocity = torch.nextafter(torch.tensor(.25), torch.tensor(float("inf")))
    result = module.counterfactual_components(
        torch.tensor([[.5]]), torch.tensor([[1.]]), torch.tensor([[.25]]),
        baseline_max_p=.5, target_max_p=.75, min_p=0.,
        observed_velocity_per_joint=recorded_velocity.reshape(1, 1),
        observed_combined_delta=recorded_velocity.reshape(1),
    )

    # CPU reconstruction is an exact tie, but the recorded device-side component
    # was one ULP larger. Validation tolerates the reconstruction difference;
    # baseline classification must retain the simulator's actual winner.
    assert result["velocity_baseline_reconstructed_per_joint"].item() == .25
    assert result["winner_baseline"].item() == module.WINNER_VELOCITY
    assert result["winner_joint_baseline"].item() == 0
    assert result["delta_baseline"].item() == recorded_velocity.item()


def test_baseline_contract_is_explicit_and_rejects_live_dose_or_tau_drift():
    module = audit()
    assert module.validate_baseline_contract(valid_contract(), target_max_p=.75)[
        "offline_counterfactual_velocity_max_p"
    ] == .75
    for key, value in (("max_p", .75), ("min_p", .01), ("tau", .9), ("imp_max_p", .3)):
        contract = valid_contract()
        contract["safety"]["cat_soft"][key] = value
        with pytest.raises(ValueError, match="baseline|contract|target"):
            module.validate_baseline_contract(contract, target_max_p=.75)


def trace_payload(*, contact_transition, deltas, complete=True):
    steps = len(deltas)
    velocity = torch.zeros(steps, 6)
    velocity[:, 0] = torch.tensor(deltas)
    margin = torch.zeros(steps, 6)
    margin[:, 0] = torch.tensor(deltas) * 2.
    return {
        "schema_version": "cat_dose_trace_v1",
        "velocity_normalizer_by_global_step": torch.ones(steps, 6),
        "worlds": [{
            "world": 0, "route_sign": -1, "complete": complete,
            "contact_transition": contact_transition,
            "global_steps": torch.arange(steps),
            "velocity_margin": margin,
            "velocity_per_joint": velocity,
            "load_per_joint": torch.zeros(steps, 6),
            "combined_delta": torch.tensor(deltas),
            "winner_constraint": torch.ones(steps, dtype=torch.long),
            "winner_joint": torch.zeros(steps, dtype=torch.long),
        }],
    }


def test_contact_continuation_weights_distinguish_before_from_through_transition():
    result = audit().summarize_cat_dose_trace(
        trace_payload(contact_transition=1, deltas=[.1, .2, .3]),
        baseline_max_p=.5, target_max_p=.75,
    )

    weights = result["episodes"][0]["contact_continuation_weight"]
    assert weights["contact_transition"] == 1
    assert weights["baseline_before_contact_interval"] == pytest.approx(.9)
    assert weights["baseline_through_contact_interval"] == pytest.approx(.72)
    assert weights["baseline_log_through_contact_interval"] == pytest.approx(torch.log(torch.tensor(.72)).item())
    assert weights["target_before_contact_interval"] == pytest.approx(.85)
    assert weights["target_through_contact_interval"] == pytest.approx(.595)
    assert weights["target_log_through_contact_interval"] == pytest.approx(torch.log(torch.tensor(.595)).item())
    assert "not physical survival" in weights["semantics"]


def test_no_contact_stays_null_and_incomplete_coverage_is_reported():
    result = audit().summarize_cat_dose_trace(
        trace_payload(contact_transition=None, deltas=[.1, .2], complete=False),
        baseline_max_p=.5, target_max_p=.75,
    )

    episode = result["episodes"][0]
    assert episode["contact_continuation_weight"] is None
    assert episode["contact_transition"] is None
    assert episode["complete"] is False
    assert result["coverage"] == {
        "worlds": 1, "complete_episodes": 0, "incomplete_episodes": 1,
        "contact_episodes": 0, "no_contact_episodes": 1,
    }


def test_trace_keeps_terminal_transition_and_stops_after_first_episode():
    module = audit()
    trace = module.CatDoseTrace(num_envs=2)

    def physical(started, delta):
        return {
            "cat_velocity_margin_per_joint": torch.tensor([[1., 0.], [0., 1.]]),
            "cat_velocity_normalizer_per_joint": torch.ones(2, 2),
            "delta_velocity_per_joint": torch.tensor([[.5, 0.], [0., .5]]),
            "delta_impulse_per_joint": torch.zeros(2, 2),
            "cat_delta": torch.tensor(delta),
            "cat_winner_constraint": torch.ones(2, dtype=torch.long),
            "cat_winner_joint": torch.tensor([0, 1]),
            "started": torch.tensor(started),
            "route_sign": torch.tensor([-1, 1]),
        }

    trace.record_step(physical([False, True], [.5, .5]), done=torch.tensor([False, True]),
                      first_episode_mask=torch.tensor([True, True]))
    trace.record_step(physical([True, False], [.5, .5]), done=torch.tensor([True, False]),
                      first_episode_mask=torch.tensor([True, False]))
    payload = trace.to_payload()

    left, right = payload["worlds"]
    assert left["complete"] is True
    assert left["contact_transition"] == 1
    assert left["combined_delta"].tolist() == [.5, .5]
    assert right["complete"] is True
    assert right["contact_transition"] == 0
    assert right["combined_delta"].tolist() == [.5]
    assert payload["velocity_normalizer_by_global_step"].shape == (2, 2)
