"""Three-cost PPO-Lagrangian for fixed-clock U20 with absolute actions and mixed starts."""
import torch

from src.tasks.hammer.rl.cat_ppo import CatPPO
from src.tasks.hammer.rl.cmdp import COST_KEY, SEVERITY_KEY, HammerCMDPPPO
from src.tasks.hammer.rl.reward_exploration032 import RewardExplorationPPO


class U20Lagrangian(HammerCMDPPPO, RewardExplorationPPO):
    channels = ("velocity", "impulse", "peak_torque")
    budgets = (6.05, 1.26, 0.05)

    @staticmethod
    def construct_algorithm(obs, env, cfg, device):
        # The timed runner snapshots all three physical channels before reset.
        # Keep the original exploratory sampler and the same soft-done storage.
        alg = CatPPO.construct_algorithm(obs, env, cfg, device)
        alg.reset_cost_collection()
        alg.history = []
        return alg

    def contract(self):
        return dict(schema="z1_u20_absolute_rsi_three_cost_lee2023_v1", method="ppo-lagrangian",
                    channels=list(self.channels), budgets=list(self.budgets),
                    units="expected discounted violating controls per physical episode",
                    cost="one indicator per family: any joint positive signed excess at a control",
                    actor="separate clipped reward and cost surrogates, per-channel standardized advantages",
                    cost_critic=f"one {self.cost_critics[0].obs_dim}-input critic with 128 ELU units and a Softplus output per family",
                    ppo_clip_epsilon=self.clip_param,
                    cost_advantage_standardization_epsilon=1e-8, strict_physical_excess_above=0.,
                    dual="Adam on raw parameters using completed-episode discounted costs minus budgets",
                    dual_lr=self.dual_lr, dual_raw_init=-1.3, gamma=self.gamma, gae_lambda=self.lam,
                    cost_gae_bootstrap="rollout cuts only; native episode ends terminal",
                    cat_applied=0., reference="arxiv:2309.15430")

    def update(self):
        before = self.multipliers.tolist()
        metrics = super().update()
        after = self.multipliers.tolist()
        self.history.append(dict(
            update=len(self.history) + 1, multipliers_before=before, multipliers=after,
            completed_episodes=len(self.completed_costs),
            completed_mean=(self.completed_costs.mean(0).tolist() if len(self.completed_costs) else None),
            rollout_mean_cost=self.costs.mean((0, 1)).tolist(),
            max_excess_each=self.severities.amax((0, 1)).tolist(),
            cost_value_loss=metrics["cmdp_cost_value"],
        ))
        return metrics

    def process_env_step(self, obs, rewards, dones, extras):
        if torch.any(extras[self.DELTA_KEY] != 0):
            raise ValueError("PPO-Lagrangian requires zero applied CaT")
        super().process_env_step(obs, rewards, dones, extras)

    def load(self, state, load_cfg, strict):
        result = super().load(state, load_cfg, strict)
        # Expose the fitted multipliers during read-only checkpoint analysis.
        if self._inference_only:
            with torch.no_grad():
                self.dual.raw.copy_(state["hammer_cmdp"]["dual_raw"])
        return result


def configure_lag(agent):
    agent["algorithm"].update(class_name=U20Lagrangian, cmdp_method="ppo-lagrangian", dual_lr=.01)


def lag_costs(excess):
    margins = torch.stack([excess[f"joint_{name}_excess"] for name in U20Lagrangian.channels], dim=-1)
    if margins.ndim != 3 or margins.shape[1:] != (6, 3) or not torch.isfinite(margins).all():
        raise ValueError("Expected finite per-joint excess for three six-joint constraint families")
    maximum = margins.amax(dim=1)
    return {COST_KEY: (maximum > 0).to(margins.dtype), SEVERITY_KEY: maximum.clamp_min(0)}
