"""Pure model tests for a critic-only event-state treatment and paired initialization."""
from copy import deepcopy
import importlib
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from tensordict import TensorDict

from src.tasks.hammer.rl.impact_speed_policy import ImpactSpeedAgeModel, ImpactSpeedLowNoiseModel


def module():
    name = 'src.tasks.hammer.rl.spline_credit_critic'
    assert importlib.util.find_spec(name) is not None, 'credit event critic module is missing'
    return importlib.import_module(name)


def observations(width=43):
    x = torch.arange(3 * 43, dtype=torch.float32).reshape(3, 43) / 100
    x[:, 40:] = torch.tensor([[0., 1.1, 1.], [.5, 1.3, 0.], [1., 1.4, 0.]])
    critic = x.clone() if width == 43 else torch.cat((x, torch.tensor([[0., 0., 0., 0.], [1., .5, 1., .25], [1., 1., 0., 0.]])), dim=-1)
    return TensorDict({'actor': x, 'critic': critic}, batch_size=[3])


def actor(hidden=(16, 8)):
    return ImpactSpeedLowNoiseModel(observations(), {'actor': ['actor']}, 'actor', 13,
        hidden_dims=hidden, distribution_cfg={'class_name': 'src.tasks.hammer.rl.impact_speed_policy:ImpactSpeedGaussian', 'init_std': 1., 'std_type': 'scalar'})


def critic(event=False, hidden=(16, 8), activation='elu'):
    cls = module().CreditEventCritic if event else ImpactSpeedAgeModel
    return cls(observations(47 if event else 43), {'critic': ['critic']}, 'critic', 1,
        hidden_dims=hidden, activation=activation)


def first(model):
    return next(layer for layer in model.mlp if isinstance(layer, nn.Linear))


def equal_state(left, right):
    assert set(left) == set(right)
    for key in left:
        torch.testing.assert_close(left[key], right[key], rtol=0, atol=0)


def test_event_model_is_strict_deterministic_47_input_critic_and_keeps_raw_tail():
    model = critic(event=True)
    assert model.obs_dim == 47 and model.distribution is None
    obs = observations(47)
    model.obs_normalizer.update(torch.ones(5, 47))
    torch.testing.assert_close(model.obs_normalizer(obs['critic'])[:, 40:], obs['critic'][:, 40:], rtol=0, atol=0)
    assert torch.isfinite(model(obs)).all()
    assert model(obs).shape == (3, 1)
    assert first(model).weight[:, 42:].eq(0).all()


@pytest.mark.parametrize('bad', ['width', 'actor_group', 'output_dim', 'distribution'])
def test_event_model_rejects_wrong_width_actor_or_distribution(bad):
    cls = module().CreditEventCritic
    obs = observations(43 if bad == 'width' else 47)
    kwargs = dict(obs=obs, obs_groups={'critic': ['critic'], 'actor': ['actor']}, obs_set='critic', output_dim=1, hidden_dims=(8,))
    if bad == 'actor_group': kwargs['obs_set'] = 'actor'
    if bad == 'output_dim': kwargs['output_dim'] = 13
    if bad == 'distribution': kwargs['distribution_cfg'] = {'class_name': 'src.tasks.hammer.rl.impact_speed_policy:ImpactSpeedGaussian', 'init_std': 1., 'std_type': 'scalar'}
    with pytest.raises(ValueError): cls(**kwargs)


@pytest.mark.parametrize('event', [False, True])
def test_paired_initializer_copies_all_state_and_preserves_initial_function_rng_and_references(event):
    torch.manual_seed(2026102901)
    reference_actor, reference_critic = actor(), critic()
    reference_actor.obs_normalizer.update(observations()['actor'])
    reference_critic.obs_normalizer.update(observations()['critic'])
    actor_before = deepcopy(reference_actor.state_dict())
    critic_before = deepcopy(reference_critic.state_dict())
    torch.manual_seed(19)
    destination_actor, destination_critic = actor(), critic(event=event)
    state_before = torch.random.get_rng_state().clone()
    module().initialize_matched_credit_models(destination_actor, destination_critic, reference_actor, reference_critic)
    torch.testing.assert_close(torch.random.get_rng_state(), state_before, rtol=0, atol=0)
    equal_state(destination_actor.state_dict(), actor_before)
    equal_state(reference_actor.state_dict(), actor_before)
    equal_state(reference_critic.state_dict(), critic_before)
    torch.testing.assert_close(destination_actor(observations()), reference_actor(observations()), rtol=0, atol=0)
    torch.testing.assert_close(destination_critic(observations(47 if event else 43)), reference_critic(observations()), rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(first(destination_critic).weight[:, :43], first(reference_critic).weight, rtol=0, atol=0)
    assert first(destination_critic).weight[:, 42:].eq(0).all()
    if not event: equal_state(destination_critic.state_dict(), critic_before)
    destination_actor(observations(), stochastic_output=True)
    assert destination_actor.output_distribution_params[2][:, 12].tolist() == [1., 0., 0.]


@pytest.mark.parametrize('bad', ['hidden', 'activation', 'reference_actor', 'reference_critic', 'nonfinite', 'extra_state', 'group', 'pending', 'alias', 'distribution_range', 'distribution_learning'])
def test_invalid_pair_is_rejected_before_any_destination_mutation(bad):
    reference_actor, reference_critic = actor(), critic()
    destination_actor = actor()
    destination_critic = critic(event=True, hidden=(7,) if bad == 'hidden' else (16, 8), activation='relu' if bad == 'activation' else 'elu')
    if bad == 'reference_actor': reference_actor = reference_critic
    if bad == 'reference_critic': reference_critic = destination_critic
    if bad == 'nonfinite':
        with torch.no_grad(): next(reference_critic.parameters()).flatten()[0] = float('nan')
    if bad == 'extra_state': reference_critic.register_buffer('unreviewed_buffer', torch.ones(1))
    if bad == 'group': reference_critic.obs_groups = ['actor']
    if bad == 'pending':
        with torch.no_grad(): first(reference_critic).weight[:, 42] = .1
    if bad == 'alias': destination_actor = reference_actor
    if bad == 'distribution_range': destination_actor.distribution.std_range = [.001, 10.]
    if bad == 'distribution_learning': destination_actor.distribution.std_param.requires_grad_(False)
    before_actor, before_critic = deepcopy(destination_actor.state_dict()), deepcopy(destination_critic.state_dict())
    rng_before = torch.random.get_rng_state().clone()
    with pytest.raises(ValueError):
        module().initialize_matched_credit_models(destination_actor, destination_critic, reference_actor, reference_critic)
    equal_state(destination_actor.state_dict(), before_actor)
    equal_state(destination_critic.state_dict(), before_critic)
    torch.testing.assert_close(torch.random.get_rng_state(), rng_before, rtol=0, atol=0)
