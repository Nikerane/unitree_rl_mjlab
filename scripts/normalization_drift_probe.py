"""Bounded CPU mechanism probe; synthetic observations, actual impact-speed models.

Run with ``python -m scripts.normalization_drift_probe``. No simulator, optimizer,
checkpoint, training run, or production normalization behavior is changed.
"""
from __future__ import annotations

import copy
import json

import torch
from tensordict import TensorDict

from src.tasks.hammer.rl.impact_speed_policy import ImpactSpeedModel, ImpactSpeedAgeModel


@torch.no_grad()
def run_probe(*, width=43, pending=1, mutate=True):
    # fork_rng preserves callers' RNG state; all operations stay on CPU.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(10721)
        raw = torch.randn(16, width)
        raw[:, -1] = pending
        raw[:, -2] = 0.5
        if width == 43:
            raw[:, 40] = 0.25
        obs = TensorDict({"policy": raw}, batch_size=[16])
        model_type = {42: ImpactSpeedModel, 43: ImpactSpeedAgeModel}[width]
        groups = {"actor": ["policy"], "critic": ["policy"]}
        actor = model_type(obs, groups, "actor", 13, hidden_dims=(8, 8),
                           distribution_cfg={"class_name": "src.tasks.hammer.rl.impact_speed_policy:ImpactSpeedGaussian"})
        critic = model_type(obs, groups, "critic", 1, hidden_dims=(8, 8))
        # Warm statistics avoid the artificial count=0/zero-variance first update.
        initial = raw.clone()
        initial[:, :40] = torch.randn(16, 40)
        initial_obs = TensorDict({"policy": initial}, batch_size=[16])
        for model in (actor, critic):
            model.update_normalization(initial_obs)
        states = [copy.deepcopy(model.obs_normalizer.state_dict()) for model in (actor, critic)]
        weights = [parameter.clone() for model in (actor, critic) for parameter in model.parameters()]
        action = actor(obs, stochastic_output=True).clone()
        old_log_prob = actor.get_output_log_prob(action).clone()
        old_params = tuple(p.clone() for p in actor.output_distribution_params)
        old_value = critic(obs).clone()
        if mutate:
            # Emulates later collection changing running statistics; it is not a
            # physical Z1 rollout or an estimate of production drift magnitude.
            shifted = raw.clone()
            shifted[:, :40] = 3 + 2 * torch.randn(16, 40)
            next_obs = TensorDict({"policy": shifted}, batch_size=[16])
            for model in (actor, critic):
                model.update_normalization(next_obs)

        def measure():
            actor(obs, stochastic_output=True)
            ratio = torch.exp(actor.get_output_log_prob(action) - old_log_prob)
            kl = actor.get_kl_divergence(old_params, actor.output_distribution_params)
            return {
                "ratio_max_abs_deviation": (ratio - 1).abs().max().item(),
                "kl_max": kl.max().item(),
                "value_max_abs_change": (critic(obs) - old_value).abs().max().item(),
            }

        result = {"width": width, "pending": pending, "mutate": mutate, **measure()}
        result["parameters_unchanged"] = all(torch.equal(before, after) for before, after in zip(
            weights, (p for model in (actor, critic) for p in model.parameters())))
        result["raw_tail_unchanged"] = all(torch.equal(model.obs_normalizer(raw)[:, 40:], raw[:, 40:])
                                           for model in (actor, critic))
        for model, state in zip((actor, critic), states):
            model.obs_normalizer.load_state_dict(state)
        result.update({f"restored_{name}": value for name, value in measure().items()})
        return result


if __name__ == "__main__":
    print(json.dumps([run_probe(width=width, pending=pending, mutate=mutate)
                      for width in (42, 43) for pending in (0, 1)
                      for mutate in (False, True)], indent=2))
