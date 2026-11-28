"""Zero-optimizer-step likelihood checks against the real impact-speed actor."""
import pytest
import torch

from scripts.normalization_drift_probe import run_probe


@pytest.mark.parametrize("pending", [0, 1])
@pytest.mark.parametrize("width", [42, 43])
def test_unchanged_normalization_reproduces_collection_likelihood(width, pending):
    result = run_probe(width=width, pending=pending, mutate=False)
    assert result["ratio_max_abs_deviation"] == 0.0
    assert result["kl_max"] == 0.0
    assert result["value_max_abs_change"] == 0.0
    assert result["parameters_unchanged"]
    assert result["raw_tail_unchanged"]


@pytest.mark.parametrize("pending", [0, 1])
@pytest.mark.parametrize("width", [42, 43])
def test_normalization_alone_changes_likelihood_and_restore_recovers(width, pending):
    result = run_probe(width=width, pending=pending, mutate=True)
    assert result["ratio_max_abs_deviation"] > 1e-5
    assert result["kl_max"] > 1e-5
    assert result["value_max_abs_change"] > 1e-5
    assert result["parameters_unchanged"]
    assert result["raw_tail_unchanged"]
    assert result["restored_ratio_max_abs_deviation"] == 0.0
    assert result["restored_kl_max"] == 0.0
    assert result["restored_value_max_abs_change"] == 0.0


@torch.no_grad()
def test_actual_ppo_collection_stores_raw_input_then_updates_normalization():
    from tensordict import TensorDict
    from rsl_rl.algorithms import PPO
    from rsl_rl.storage import RolloutStorage
    from src.tasks.hammer.rl.impact_speed_policy import ImpactSpeedAgeModel

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(10721)
        raw = torch.randn(8, 43)
        raw[:, -1] = 1
        obs = TensorDict({"policy": raw}, batch_size=[8])
        groups = {"actor": ["policy"], "critic": ["policy"]}
        actor = ImpactSpeedAgeModel(obs, groups, "actor", 13, hidden_dims=(8, 8),
            distribution_cfg={"class_name": "src.tasks.hammer.rl.impact_speed_policy:ImpactSpeedGaussian"})
        critic = ImpactSpeedAgeModel(obs, groups, "critic", 1, hidden_dims=(8, 8))
        storage = RolloutStorage("rl", 8, 1, obs, [13])
        algorithm = PPO(actor, critic, storage)
        # Seed nondegenerate running statistics before collecting the test step.
        actor.update_normalization(obs)
        critic.update_normalization(obs)
        weights = [p.clone() for model in (actor, critic) for p in model.parameters()]
        algorithm.act(obs)
        before = actor.get_output_log_prob(algorithm.transition.actions).clone()
        next_raw = raw.clone()
        next_raw[:, :40] += 3
        algorithm.process_env_step(TensorDict({"policy": next_raw}, batch_size=[8]),
                                   torch.zeros(8), torch.zeros(8, dtype=torch.bool), {})
        torch.testing.assert_close(storage.observations[0]["policy"], raw, rtol=0, atol=0)
        actor(storage.observations[0], stochastic_output=True)
        ratio = torch.exp(actor.get_output_log_prob(storage.actions[0]) - before)
        assert (ratio - 1).abs().max() > 1e-5
        assert all(torch.equal(a, b) for a, b in zip(weights,
                   (p for model in (actor, critic) for p in model.parameters())))
        assert not algorithm.optimizer.state  # No optimizer step or moments initialized.
