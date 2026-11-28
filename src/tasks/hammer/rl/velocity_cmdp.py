"""Velocity-only CMDP ablation with the existing load CaT and PPO runner."""
from copy import deepcopy

import torch
from torch import nn

from src.tasks.hammer.rl.cat_ppo import CatPPO

METHODS = ("cat", "n-p3o", "ppo-lagrangian")
COST_KEY = "cmdp_velocity_cost"
LIMIT = 3.1415


def velocity_cost(peak):
    if peak.ndim != 2 or peak.shape[1] != 6:
        raise ValueError("velocity cost requires six arm-joint peaks")
    return (peak > LIMIT).any(dim=1).to(peak.dtype)


def discounted_cost_returns(costs, dones, last_value, gamma):
    """Episodic discounted cost. Bootstrap at rollout cuts, never across resets."""
    returns = torch.empty_like(costs)
    future = last_value
    for step in reversed(range(len(costs))):
        future = costs[step] + gamma * torch.where(dones[step].bool(), 0., future)
        returns[step] = future
    return returns


def policy_loss(method, ratio, clipped, reward_adv, cost_adv, offset, multiplier):
    if method == "ppo-lagrangian":
        advantage = (reward_adv - multiplier * cost_adv) / (1. + multiplier)
        return -torch.minimum(ratio * advantage, clipped * advantage).mean()
    reward = torch.minimum(ratio * reward_adv, clipped * reward_adv).mean()
    cost = torch.maximum(ratio * cost_adv, clipped * cost_adv).mean()
    return -reward + multiplier * (cost + offset).relu()


def install_cost(env, method):
    hook = env.metrics_manager.cfg["cat_soft"].func
    if (not hook._use_vel or not hook._use_impulse or hook._limit != LIMIT
            or hook._vel_detection != "substep" or hook._velocity_pressure is not None
            or getattr(hook, "_peak_contact_update", None) is not None):
        raise ValueError("CMDP requires the original spline velocity and load recipe")
    tracker = hook._substep_tracker(env)
    hook._assert_joint_sets_match(tracker, env, "CMDP velocity tracker")
    hook._velocity_cmdp_method = method
    hook._velocity_cost = lambda: velocity_cost(tracker.peak_qv_joint)


class VelocityCMDPPPO(CatPPO):
    """Shared cost collection and value learning; selectable policy objective."""

    def __init__(self, *args, cmdp_method, **kwargs):
        super().__init__(*args, **kwargs)
        if cmdp_method not in METHODS[1:]:
            raise ValueError("select one CMDP policy objective")
        if (self.rnd or self.symmetry or self.is_multi_gpu or self.actor.is_recurrent
                or self.critic.is_recurrent or self.normalize_advantage_per_mini_batch):
            raise ValueError("CMDP comparison uses single-device feedforward PPO")
        self.cmdp_method = cmdp_method
        self.cost_critic = deepcopy(self.critic)
        self.cost_optimizer = torch.optim.Adam(self.cost_critic.parameters(), lr=self.learning_rate)
        self.multiplier = 0.
        self.cost_estimate = None
        self.next_episode_start = None

    @staticmethod
    def construct_algorithm(obs, env, cfg, device):
        alg = CatPPO.construct_algorithm(obs, env, cfg, device)
        install_cost(env.unwrapped, alg.cmdp_method)
        alg.init_cost_storage()
        return alg

    def init_cost_storage(self):
        self.costs = torch.zeros_like(self.storage.rewards)
        self.cost_values = torch.zeros_like(self.costs)
        self.episode_starts = torch.zeros_like(self.costs, dtype=torch.bool)
        self.next_episode_start = torch.ones_like(self.episode_starts[0])

    def process_env_step(self, obs, rewards, dones, extras):
        step = self.storage.step
        self.costs[step].copy_(extras[COST_KEY].reshape(-1, 1))
        self.cost_values[step].copy_(self.cost_critic(self.transition.observations).detach())
        self.episode_starts[step].copy_(self.next_episode_start)
        self.next_episode_start.copy_(dones.reshape(-1, 1))
        super().process_env_step(obs, rewards, dones, extras)

    def compute_returns(self, obs):
        super().compute_returns(obs)
        with torch.no_grad():
            self.cost_returns = discounted_cost_returns(
                self.costs, self.storage.dones, self.cost_critic(obs).clamp_min(0.), self.gamma)
            if self.episode_starts.any():
                self.cost_estimate = self.cost_returns[self.episode_starts].mean().clamp_min(0.).item()

    def update(self):
        st = self.storage
        # Match the baseline PPO minibatch order and keep the cost targets aligned.
        raw_reward_adv = st.returns - st.values
        cost_adv = self.cost_returns - self.cost_values
        estimate = self.cost_estimate if self.cost_estimate is not None else 0.
        if self.cmdp_method == "n-p3o":
            mean = cost_adv.mean()
            scale = cost_adv.std(unbiased=False).clamp_min(1e-8)
            offset = ((1. - self.gamma) * estimate + mean) / scale
            cost_adv = (cost_adv - mean) / scale
            penalty = 1.  # fixed experimental hinge weight
        else:
            self.multiplier = max(0., self.multiplier + .01 * estimate)
            penalty, offset = self.multiplier, 0.
            # Put both advantages on the same scale while retaining PPO reward centering.
            cost_adv = cost_adv / (raw_reward_adv.std(unbiased=False) + 1e-8)

        reward_adv = st.advantages
        st.advantages = torch.cat((reward_adv, cost_adv, self.cost_returns), dim=-1)
        totals = dict(value=0., surrogate=0., entropy=0., cost_value=0.)
        try:
            for batch in st.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs):
                reward, cost, target = batch.advantages.unbind(-1)
                self.actor(batch.observations, stochastic_output=True)
                log_prob = self.actor.get_output_log_prob(batch.actions)
                ratio = (log_prob - batch.old_actions_log_prob.squeeze(-1)).exp()
                clipped = ratio.clamp(1. - self.clip_param, 1. + self.clip_param)
                surrogate = policy_loss(self.cmdp_method, ratio, clipped, reward, cost, offset, penalty)
                values = self.critic(batch.observations)
                value_error = (values - batch.returns).square()
                if self.use_clipped_value_loss:
                    clipped_values = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                    value_error = torch.maximum(value_error, (clipped_values - batch.returns).square())
                value_loss = value_error.mean()
                entropy = self.actor.output_entropy.mean()
                if self.desired_kl is not None and self.schedule == "adaptive":
                    with torch.no_grad():
                        kl = self.actor.get_kl_divergence(batch.old_distribution_params,
                                                          self.actor.output_distribution_params).mean()
                        if kl > 2. * self.desired_kl:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif 0. < kl < .5 * self.desired_kl:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                        for group in self.optimizer.param_groups:
                            group["lr"] = self.learning_rate
                loss = surrogate + self.value_loss_coef * value_loss - self.entropy_coef * entropy
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.optimizer.step()

                cost_loss = (self.cost_critic(batch.observations).squeeze(-1) - target).square().mean()
                self.cost_optimizer.zero_grad()
                cost_loss.backward()
                nn.utils.clip_grad_norm_(self.cost_critic.parameters(), self.max_grad_norm)
                self.cost_optimizer.step()
                for key, value in zip(totals, (value_loss, surrogate, entropy, cost_loss)):
                    totals[key] += value.item()
        finally:
            st.advantages = reward_adv
        with torch.no_grad():
            self.cost_critic.update_normalization(st.observations.flatten(0, 1))
        st.clear()
        updates = self.num_mini_batches * self.num_learning_epochs
        metrics = {key: value / updates for key, value in totals.items()}
        metrics.update(velocity_violation_count=self.costs.sum().item(), estimated_cost_return=estimate)
        if self.cmdp_method == "ppo-lagrangian":
            metrics["lagrange_multiplier"] = self.multiplier
        return metrics

    def save(self):
        return dict(super().save(), velocity_cmdp=dict(method=self.cmdp_method,
            critic=self.cost_critic.state_dict(), optimizer=self.cost_optimizer.state_dict(),
            multiplier=self.multiplier, cost_estimate=self.cost_estimate))

    def load(self, loaded_dict, load_cfg, strict):
        state = loaded_dict.get("velocity_cmdp")
        if state is None or state["method"] != self.cmdp_method:
            raise ValueError("checkpoint CMDP method differs")
        result = super().load(loaded_dict, load_cfg, strict)
        if load_cfg is None or load_cfg.get("critic"):
            self.cost_critic.load_state_dict(state["critic"], strict=strict)
        if load_cfg is None or load_cfg.get("optimizer"):
            self.cost_optimizer.load_state_dict(state["optimizer"])
            self.multiplier = state["multiplier"]
            self.cost_estimate = state["cost_estimate"]
        return result
