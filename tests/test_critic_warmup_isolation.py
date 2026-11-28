"""CPU mechanics for a proposed warmup, using real models and CaT targets.

The private context below is a test harness, not a production warmup API. No
environment is constructed and no result here measures physical task benefit.
"""

from contextlib import contextmanager
from copy import deepcopy
from io import BytesIO

import pytest
import torch
from tensordict import TensorDict

from src.tasks.hammer.rl.cat_ppo import CatPPO
from src.tasks.hammer.rl.cat_storage import CatRolloutStorage
from src.tasks.hammer.rl.impact_speed_policy import (
    ImpactSpeedAgeModel,
    ImpactSpeedLowNoiseModel,
)


def _obs(count=16, *, heldout=False):
    x = torch.linspace(-0.9, 0.9, count) + (0.017 if heldout else 0.0)
    physical = x[:, None] * torch.linspace(0.5, 1.5, 40)[None, :]
    tail = torch.stack((x.abs(), x * 0.2, (torch.arange(count) % 2).float()), -1)
    raw = torch.cat((physical, tail), -1)
    return TensorDict({"actor": raw.clone(), "critic": raw.clone()}, batch_size=[count])


def _algorithm(*, momentum=False, seed=10722):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        obs = _obs()
        groups = {"actor": ["actor"], "critic": ["critic"]}
        actor = ImpactSpeedLowNoiseModel(
            obs, groups, "actor", 13, hidden_dims=(8, 8),
            distribution_cfg={
                "class_name": "src.tasks.hammer.rl.impact_speed_policy:ImpactSpeedGaussian",
                "init_std": 1.0, "std_type": "scalar",
            },
        )
        critic = ImpactSpeedAgeModel(obs, groups, "critic", 1, hidden_dims=(8, 8))
        algorithm = CatPPO(
            actor, critic, CatRolloutStorage("rl", 16, 1, obs, [13], "cpu"),
            num_learning_epochs=1, num_mini_batches=1, learning_rate=1e-3,
            use_clipped_value_loss=True, schedule="adaptive", desired_kl=0.01,
            normalize_advantage_per_mini_batch=True,
        )
        actor.update_normalization(obs)
        critic.update_normalization(obs)
        if momentum:
            # Exercise the resumed-optimizer case, not only empty Adam state.
            for parameter in (*actor.parameters(), *critic.parameters()):
                parameter.grad = torch.full_like(parameter, 0.003)
            algorithm.optimizer.step()
            algorithm.optimizer.zero_grad(set_to_none=True)
        return algorithm


def _equal_tree(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _equal_tree(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert type(left) is type(right) and len(left) == len(right)
        for a, b in zip(left, right):
            _equal_tree(a, b)
    else:
        assert left == right


@contextmanager
def _critic_only(algorithm, optimizer_state=None):
    """Freeze policy semantics and leave the shared PPO optimizer untouched."""
    actor, critic = algorithm.actor, algorithm.critic
    assert not ({id(p) for p in actor.parameters()} & {id(p) for p in critic.parameters()})
    assert all(p.grad is None for p in actor.parameters())
    modes = [(module, module.training) for model in (actor, critic) for module in model.modules()]
    flags = [(p, p.requires_grad) for p in actor.parameters()]
    actor.eval()
    actor.requires_grad_(False)
    critic.train()
    critic.obs_normalizer.eval()
    optimizer = torch.optim.Adam(critic.parameters(), lr=algorithm.learning_rate)
    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)
    try:
        yield optimizer
    finally:
        optimizer.zero_grad(set_to_none=True)
        for parameter, required in flags:
            parameter.requires_grad_(required)
        for module, training in modes:
            module.training = training


@torch.no_grad()
def _targets(algorithm, obs):
    """Small, realizable regression labels passed through actual CaT storage."""
    count = obs.batch_size[0]
    algorithm.storage = CatRolloutStorage("rl", count, 1, obs, [13], "cpu")
    algorithm.act(obs)
    old_values = algorithm.transition.values.clone()
    # A small smooth correction remains inside the production value clip.
    desired = old_values[:, 0] + 0.08 + 0.01 * obs["critic"][:, 0]
    delta = torch.linspace(0.0, 0.5, count)
    raw_reward = torch.where(desired >= 0, desired / (1 - delta), desired)
    r_pos = raw_reward.clamp_min(0)
    algorithm.process_env_step(
        obs, raw_reward, torch.ones(count, dtype=torch.bool),
        {"cat_delta": delta, "cat_r_pos": r_pos},
    )
    algorithm.compute_returns(obs)
    torch.testing.assert_close(algorithm.storage.returns[0, :, 0], desired)
    return obs.clone(), algorithm.storage.returns[0].clone(), old_values


def _critic_step(algorithm, optimizer, data):
    obs, targets, old_values = data
    values = algorithm.critic(obs)
    if algorithm.use_clipped_value_loss:
        clipped = old_values + (values - old_values).clamp(-algorithm.clip_param, algorithm.clip_param)
        loss = torch.maximum((values - targets).square(), (clipped - targets).square()).mean()
    else:
        loss = (values - targets).square().mean()
    optimizer.zero_grad(set_to_none=True)
    (algorithm.value_loss_coef * loss).backward()
    torch.nn.utils.clip_grad_norm_(algorithm.critic.parameters(), algorithm.max_grad_norm)
    optimizer.step()
    return float(loss.detach())


@torch.no_grad()
def _metrics(algorithm, data):
    obs, targets, _ = data
    residual = targets - algorithm.critic(obs)
    return {
        "mse": float(residual.square().mean()),
        "explained_variance": float(1 - residual.var(unbiased=False) / targets.var(unbiased=False)),
    }


@torch.no_grad()
def _policy_signature(actor, obs):
    # Deterministic mean first; sampling is unnecessary for a likelihood check.
    actor(obs, stochastic_output=True)
    params = tuple(value.clone() for value in actor.output_distribution_params)
    actions = params[0] + 0.2 * params[1]
    return params, actor.get_output_log_prob(actions).clone(), actions


@pytest.mark.parametrize("momentum", [False, True])
def test_critic_learning_preserves_actor_noise_normalizers_and_shared_optimizer(momentum):
    algorithm = _algorithm(momentum=momentum)
    if momentum:
        assert all(algorithm.optimizer.state[p]["exp_avg"].abs().sum() > 0
                   for p in algorithm.actor.parameters())
    actor_before = deepcopy(algorithm.actor.state_dict())
    critic_before = deepcopy(algorithm.critic.state_dict())
    shared_before = deepcopy(algorithm.optimizer.state_dict())
    learning_rate_before = algorithm.learning_rate
    with _critic_only(algorithm) as optimizer:
        train = _targets(algorithm, _obs())
        heldout = _targets(algorithm, _obs(11, heldout=True))
        frozen_targets = train[1].clone()
        behavior, old_log_prob, actions = _policy_signature(algorithm.actor, heldout[0])
        assert behavior[0].std(dim=0).max() > 1e-3
        before = _metrics(algorithm, heldout)
        initial_train = _metrics(algorithm, train)
        losses = [_critic_step(algorithm, optimizer, train) for _ in range(40)]
        after = _metrics(algorithm, heldout)
        final_train = _metrics(algorithm, train)
        algorithm.actor(heldout[0], stochastic_output=True)
        torch.testing.assert_close(
            algorithm.actor.get_output_log_prob(actions), old_log_prob, atol=0, rtol=0,
        )
        assert torch.count_nonzero(algorithm.actor.get_kl_divergence(
            behavior, algorithm.actor.output_distribution_params,
        )) == 0
        assert all(p.grad is None for p in algorithm.actor.parameters())
        assert optimizer.state and all(torch.isfinite(torch.tensor(losses)))
        assert final_train["mse"] < initial_train["mse"]
        assert after["mse"] < before["mse"]
        assert all(torch.isfinite(torch.tensor(list(after.values()))))
        assert torch.equal(train[1], frozen_targets)
    _equal_tree(algorithm.actor.state_dict(), actor_before)
    _equal_tree(algorithm.critic.obs_normalizer.state_dict(), {
        key.removeprefix("obs_normalizer."): value
        for key, value in critic_before.items() if key.startswith("obs_normalizer.")
    })
    assert any(not torch.equal(value, critic_before[key]) for key, value in algorithm.critic.state_dict().items())
    _equal_tree(algorithm.optimizer.state_dict(), shared_before)
    assert algorithm.learning_rate == learning_rate_before


def test_cat_reward_timeout_and_dual_mask_targets_match_literal_oracle():
    algorithm = _algorithm()
    obs = _obs(1)
    algorithm.gamma = algorithm.lam = 0.5
    algorithm.storage = CatRolloutStorage("rl", 1, 3, obs, [13], "cpu")
    with _critic_only(algorithm), torch.no_grad():
        for parameter in algorithm.critic.parameters():
            parameter.zero_()
        for value, reward, positive, delta, hard, timeout in zip(
            (2.0, 4.0, 6.0), (3.0, -1.0, 5.0), (4.0, 2.0, 5.0),
            (0.25, 0.5, 0.0), (False, True, False), (False, True, False),
        ):
            algorithm.critic.mlp[-1].bias.fill_(value)
            algorithm.act(obs)
            algorithm.process_env_step(
                obs, torch.tensor([reward]), torch.tensor([hard]),
                {"cat_delta": torch.tensor([delta]), "cat_r_pos": torch.tensor([positive]),
                 "time_outs": torch.tensor([timeout])},
            )
        algorithm.critic.mlp[-1].bias.fill_(8)
        algorithm.compute_returns(obs)
    torch.testing.assert_close(algorithm.storage.rewards[:, 0, 0], torch.tensor([2., -1., 5.]), atol=0, rtol=0)
    torch.testing.assert_close(algorithm.storage.returns[:, 0, 0], torch.tensor([2.5625, -1., 9.]), atol=0, rtol=0)
    torch.testing.assert_close(algorithm.storage.advantages[:, 0, 0], torch.tensor([0.5625, -5., 3.]), atol=0, rtol=0)
    torch.testing.assert_close(algorithm.storage.soft_dones[:, 0, 0], torch.tensor([.25, .5, 0.]), atol=0, rtol=0)
    # This preserves today's V(s_t) timeout convention; it does not certify that
    # convention as a terminal-observation bootstrap or correct it silently.


def test_empty_critic_context_is_identity_and_fresh_batch_allows_joint_ppo():
    algorithm = _algorithm(momentum=True)
    before = deepcopy(algorithm.save())
    with _critic_only(algorithm):
        pass
    _equal_tree(algorithm.save(), before)
    with _critic_only(algorithm) as optimizer:
        old_data = _targets(algorithm, _obs())
        _critic_step(algorithm, optimizer, old_data)
    warmed = deepcopy(algorithm.actor.state_dict())
    assert algorithm.storage.step == 1
    # Discard warmup data, re-enable actor gradients, and collect a fresh batch
    # using the fitted critic before handing off to the real PPO.update().
    warmup_storage = algorithm.storage
    with _critic_only(algorithm):
        _targets(algorithm, _obs(16, heldout=True))
    assert algorithm.storage is not warmup_storage
    assert all(p.requires_grad for p in algorithm.actor.parameters())
    losses = algorithm.update()
    assert algorithm.storage.step == 0
    assert all(torch.isfinite(torch.tensor(list(losses.values()))))
    assert any(not torch.equal(value, warmed[key]) for key, value in algorithm.actor.state_dict().items())


def test_ordinary_ppo_updates_actor_and_noise_on_the_same_synthetic_target_family():
    algorithm = _algorithm(momentum=True)
    with _critic_only(algorithm):
        _targets(algorithm, _obs())
    before = deepcopy(algorithm.actor.state_dict())
    std_before = algorithm.actor.distribution.std_param.detach().clone()
    algorithm.update()
    assert any(not torch.equal(value, before[key]) for key, value in algorithm.actor.state_dict().items())
    assert not torch.equal(algorithm.actor.distribution.std_param, std_before)


def test_critic_optimizer_resume_matches_uninterrupted_with_explicit_clocks():
    algorithm = _algorithm(momentum=True)
    with _critic_only(algorithm) as optimizer:
        data = _targets(algorithm, _obs())
        for _ in range(3):
            _critic_step(algorithm, optimizer, data)
        # Test-only artifact. Production PPO.save() has no separate warmup state.
        checkpoint = {
            "algorithm": deepcopy(algorithm.save()),
            "critic_optimizer": deepcopy(optimizer.state_dict()),
            "clocks": {"phase": "critic_warmup", "next_critic_update": 3,
                       "joint_ppo_updates": 0, "vector_transitions": 1, "samples": 16},
        }
        blob = BytesIO()
        torch.save(checkpoint, blob)
        blob.seek(0)
        saved = torch.load(blob, weights_only=False)
        for _ in range(4):
            _critic_step(algorithm, optimizer, data)
        final_critic = deepcopy(algorithm.critic.state_dict())
        final_optimizer = deepcopy(optimizer.state_dict())
    resumed = _algorithm(momentum=True, seed=999)
    resumed.load(saved["algorithm"], None, strict=True)
    shared_before = deepcopy(resumed.optimizer.state_dict())
    with _critic_only(resumed, saved["critic_optimizer"]) as optimizer:
        clocks = deepcopy(saved["clocks"])
        for _ in range(clocks["next_critic_update"], 7):
            _critic_step(resumed, optimizer, data)
            clocks["next_critic_update"] += 1
        _equal_tree(optimizer.state_dict(), final_optimizer)
    _equal_tree(resumed.critic.state_dict(), final_critic)
    _equal_tree(resumed.actor.state_dict(), saved["algorithm"]["actor_state_dict"])
    _equal_tree(resumed.optimizer.state_dict(), shared_before)
    assert clocks == {"phase": "critic_warmup", "next_critic_update": 7,
                      "joint_ppo_updates": 0, "vector_transitions": 1, "samples": 16}


def test_training_mode_reenables_normalizer_updates_despite_frozen_actor_weights():
    algorithm = _algorithm()
    algorithm.actor.requires_grad_(False)
    algorithm.actor.eval()
    before = deepcopy(algorithm.actor.obs_normalizer.state_dict())
    algorithm.train_mode()  # The existing runner calls this at learn() entry.
    shifted = _obs()
    shifted["actor"][:, :40] += 3
    algorithm.actor.update_normalization(shifted)
    assert any(not torch.equal(value, before[key]) for key, value in algorithm.actor.obs_normalizer.state_dict().items())
    assert not any(p.requires_grad for p in algorithm.actor.parameters())
