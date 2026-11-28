# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Paper-specific actor loss on the pinned RSL-RL 5.2.0 update interfaces.

The optimization loop is adapted from ``PPO.update`` at upstream commit
806857765d4bdb20d682aba6b06e4b202f3ae4fa, blob
f84ea7e5ce047a7d9d011496c135669615790b17. The full upstream license is retained
in ``LICENSES/RSL-RL-BSD-3-Clause.txt``. RND, symmetry, recurrent and distributed
branches are omitted because the calling adapter rejects those extensions.

The actor uses the separately clipped reward/cost equation selected from
arXiv:2309.15430. Cost-critic MSE, separate Adam optimization, and per-critic
gradient clipping are explicit local completions of unreported value-optimizer
details; they are not attributed to the paper or to stock RSL-RL.
"""

import torch
from torch import nn

from src.tasks.hammer.rl.np3o import np3o_surrogate


def standardize_cost_advantages(cost_advantages):
    """Center and sample-standardize each cost over the complete rollout."""
    if cost_advantages.ndim < 2:
        raise ValueError("cost advantages require sample axes and a final channel axis")
    axes = tuple(range(cost_advantages.ndim - 1))
    mean = cost_advantages.mean(dim=axes, keepdim=True)
    std = cost_advantages.std(dim=axes, keepdim=True)
    return (cost_advantages - mean) / (std + 1e-8)


def paper_surrogate(ratio, reward_adv, cost_adv, multipliers, clip_param):
    """Negative clipped reward plus independently max-clipped cost penalties."""
    ratio = ratio.reshape(-1)
    reward_adv = reward_adv.reshape(-1)
    clipped = ratio.clamp(1.0 - clip_param, 1.0 + clip_param)
    reward = torch.minimum(ratio * reward_adv, clipped * reward_adv).mean()
    costs = torch.maximum(ratio[:, None] * cost_adv, clipped[:, None] * cost_adv).mean(dim=0)
    return -reward + (multipliers * costs).sum()


class PaperLagrangianUpdate:
    """Mixin using prepared rollout cost advantages and fixed actor multipliers."""

    def update_paper(self):
        st = self.storage
        reward_advantages = st.advantages
        actor_enabled = self.cmdp_method != "n-p3o" or self.cost_offset is not None
        channels = self.multipliers.numel()
        st.advantages = torch.cat(
            (reward_advantages, self.cost_advantages, self.cost_targets), dim=-1
        )
        totals = dict(value=0.0, surrogate=0.0, entropy=0.0, cmdp_cost_value=0.0)
        try:
            generator = st.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
            for batch in generator:
                reward_adv, cost_adv, cost_target = batch.advantages.split((1, channels, channels), dim=-1)
                self.actor(batch.observations, masks=batch.masks,
                           hidden_state=batch.hidden_states[0], stochastic_output=True)
                log_prob = self.actor.get_output_log_prob(batch.actions)
                values = self.critic(batch.observations, masks=batch.masks,
                                     hidden_state=batch.hidden_states[1])
                distribution_params = self.actor.output_distribution_params
                entropy = self.actor.output_entropy

                # Unchanged single-device RSL-RL adaptive KL convention.
                if actor_enabled and self.desired_kl is not None and self.schedule == "adaptive":
                    with torch.inference_mode():
                        kl_mean = self.actor.get_kl_divergence(
                            batch.old_distribution_params, distribution_params
                        ).mean()
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif 0.0 < kl_mean < self.desired_kl / 2.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                        for group in self.optimizer.param_groups:
                            group["lr"] = self.learning_rate

                ratio = torch.exp(log_prob - batch.old_actions_log_prob.squeeze(-1))
                if not actor_enabled:
                    # Missing J is not J=0. Fit critics without actor/entropy gradients;
                    # Adam must see None gradients to avoid moving on stored momentum.
                    surrogate_loss = values.new_zeros(())
                elif self.cmdp_method == "n-p3o":
                    surrogate_loss = np3o_surrogate(
                        ratio, reward_adv, cost_adv, self.cost_offset, self.clip_param
                    )
                elif self.cmdp_method == "cat":
                    # Preserve stock RSL-RL's operations as well as its equation.
                    surrogate = -torch.squeeze(reward_adv) * ratio
                    surrogate_clipped = -torch.squeeze(reward_adv) * torch.clamp(
                        ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
                    )
                    surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()
                else:
                    surrogate_loss = paper_surrogate(
                        ratio, reward_adv, cost_adv, self.multipliers.detach(), self.clip_param
                    )
                value_losses = (values - batch.returns).square()
                if self.use_clipped_value_loss:
                    value_clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                    value_losses = torch.maximum(value_losses, (value_clipped - batch.returns).square())
                value_loss = value_losses.mean()
                if actor_enabled:
                    loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()
                else:
                    loss = self.value_loss_coef * value_loss
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.optimizer.step()

                # Fit each cost value on exactly the same shuffled transitions.
                # Summing independent MSEs preserves each critic's gradient scale.
                cost_losses = [
                    (critic(batch.observations).squeeze(-1) - cost_target[:, i]).square().mean()
                    for i, critic in enumerate(self.cost_critics)
                ]
                for group in self.cost_optimizer.param_groups:
                    group["lr"] = self.learning_rate
                self.cost_optimizer.zero_grad()
                torch.stack(cost_losses).sum().backward()
                for critic in self.cost_critics:
                    nn.utils.clip_grad_norm_(critic.parameters(), self.max_grad_norm)
                self.cost_optimizer.step()

                totals["value"] += value_loss.item()
                totals["surrogate"] += surrogate_loss.item()
                totals["entropy"] += entropy.mean().item()
                totals["cmdp_cost_value"] += torch.stack(cost_losses).mean().item()
        finally:
            st.advantages = reward_advantages
        st.clear()
        updates = self.num_mini_batches * self.num_learning_epochs
        return {name: total / updates for name, total in totals.items()}
