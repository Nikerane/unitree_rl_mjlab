"""Z1 integration for PPO-Lagrangian and N-P3O following Lee et al. (2309.15430).

Task measurements/runner integration are local. PPO-Lagrangian retains its
Adam/Softplus dual; N-P3O uses fixed penalties and per-channel violation hinges.
The Z1 implementation follows Eq. 15–16 and Table III for N-P3O. The reset-bank
estimate, finite-episode cost GAE, and minibatch hinges are local choices.
"""
from copy import deepcopy
import math

import torch
from torch import nn

from src.tasks.hammer.rl.cat_ppo import CatPPO
from src.tasks.hammer.rl.paper_lagrangian_update import PaperLagrangianUpdate, standardize_cost_advantages
from src.tasks.hammer.rl.np3o import NORMALIZATION_EPS, normalized_cost_advantages, cost_violation_offset
from src.tasks.hammer.rl.np3o_reset_bank import BANK_SCHEMA, seal_bank, validate_bank
from src.tasks.hammer.mdp.impulse_bound import _ENV_SUBSTEP_IMPULSE_ATTR

CHANNELS = ("velocity", "impulse")
COST_KEY = "cmdp_costs"
SEVERITY_KEY = "cmdp_severity"
LIMIT = 3.1415
METHODS = ("cat", "ppo-lagrangian", "n-p3o")
NP3O_SCHEMA = "hammer_two_cost_lee2023_np3o_u22_v1"


def binary_costs(peak, impulse, caps):
    """One indicator per channel and control interval, using authoritative signals."""
    if peak.ndim != 2 or peak.shape[1] != 6 or impulse.shape != peak.shape:
        raise ValueError("CMDP requires matching six-joint signals")
    caps = torch.as_tensor(caps, device=peak.device, dtype=peak.dtype)
    if caps.shape != (6,) or not torch.isfinite(caps).all() or (caps <= 0).any():
        raise ValueError("CMDP requires six finite positive production impulse caps")
    if not torch.isfinite(peak).all() or not torch.isfinite(impulse).all():
        raise ValueError("nonfinite CMDP physical signal")
    margins = torch.stack((peak - LIMIT, impulse - caps), dim=-1)
    return (margins > 0).any(dim=1).to(peak.dtype), margins.clamp_min(0).amax(dim=1)


def install_costs(env, method):
    hook = env.metrics_manager.cfg["cat_soft"].func
    if (method not in METHODS or not hook._use_vel or not hook._use_impulse
            or hook._limit != LIMIT or hook._vel_detection != "substep"
            or hook._velocity_pressure is not None
            or getattr(hook, "_peak_contact_update", None) is not None
            or getattr(hook, "_velocity_cost", None) is not None):
        raise ValueError("two-cost CMDP requires the unmodified combined spline safety recipe")
    tracker = hook._substep_tracker(env)
    acc = getattr(env, _ENV_SUBSTEP_IMPULSE_ATTR)
    hook._assert_joint_sets_match(tracker, env, "CMDP velocity tracker")
    hook._assert_joint_sets_match(acc, env, "CMDP impulse accumulator")
    if not math.isclose(acc._window * env.physics_dt, .05, abs_tol=1e-9):
        raise ValueError("CMDP requires the production 50 ms rolling impulse window")
    if not acc._subtract_baseline:
        raise ValueError("CMDP requires production baseline-subtracted contact reaction")
    hook._cmdp_method = method
    def collect():
        costs, severity = binary_costs(tracker.peak_qv_joint, acc.impulse, hook._imp_limit.flatten())
        # Snapshot BEFORE native autoreset clears both source buffers.
        env.extras[COST_KEY] = costs.detach().clone()
        env.extras[SEVERITY_KEY] = severity.detach().clone()
    hook._cmdp_collect = collect
    if method == "n-p3o":
        caps = hook._imp_limit.flatten()
        if caps.numel() != 6 or not torch.isfinite(caps).all() or (caps <= 0).any():
            raise ValueError("N-P3O requires six finite positive production impulse caps")
        robot = env.scene[hook._robot_cfg.name]
        ids = hook._normalized_joint_ids(tracker._joint_ids, robot.data.joint_pos.shape[1])
        return dict(joints=[robot.joint_names[i] for i in ids],
                    peak_velocity_limit_rad_s=hook._limit,
                    rolling_impulse_caps_nms=caps.detach().cpu().tolist(),
                    physics_dt_s=env.physics_dt, control_dt_s=env.step_dt,
                    rolling_window_substeps=acc._window, baseline_subtracted=True)
    return None


def cost_gae(costs, dones, values, last_value, gamma, lam):
    """Paper Fig.1 GAE; host discount/trace settings, finite native cost episodes."""
    targets = torch.empty_like(costs)
    advantage = torch.zeros_like(last_value)
    for t in reversed(range(costs.shape[0])):
        next_value = last_value if t == costs.shape[0] - 1 else values[t + 1]
        continuation = 1 - dones[t].to(costs.dtype)
        residual = costs[t] + gamma * continuation * next_value - values[t]
        advantage = residual + gamma * lam * continuation * advantage
        targets[t] = advantage + values[t]
    return targets, targets - values


class DualMultipliers(nn.Module):
    """Paper Adam/Softplus; raw-parameter loss follows original SSA's released code.

    Lee et al. do not disclose the raw-vs-transformed loss. SSA's PPO-Lagrangian
    wrapper explicitly sets penalty_param_loss=True. Discounted completed costs
    here estimate Lee et al. Eq.3, rather than SSA's undiscounted episode logger.
    """
    def __init__(self, device="cpu", lr=.001, raw_init=-1.3):
        super().__init__()
        self.raw = nn.Parameter(torch.full((2,), raw_init, device=device))
        self.optimizer = torch.optim.Adam([self.raw], lr=lr)

    @property
    def multipliers(self):
        return torch.nn.functional.softplus(self.raw).detach()

    def update(self, completed_costs):
        if not len(completed_costs):
            return
        residual = completed_costs.mean(0).detach().clone()
        loss = -(self.raw * residual).sum()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()


class EpisodeCosts:
    """Native-episode discounted sums persist over rollout cuts, never stale dual data."""
    def __init__(self, worlds, device):
        self.prefix = torch.zeros(worlds, 2, device=device)
        self.discount = torch.ones(worlds, 1, device=device)
        self.eligible = torch.ones(worlds, dtype=torch.bool, device=device)
        self.excluded = torch.zeros((), dtype=torch.long, device=device)
        self.completed = []

    def mark_partial(self, mask):
        self.eligible.logical_and_(~mask.to(self.eligible.device))

    def step(self, costs, dones, gamma):
        self.prefix.add_(self.discount * costs)
        self.discount.mul_(gamma)
        done = dones.reshape(-1).bool()
        eligible_done = done & self.eligible
        if eligible_done.any():
            self.completed.append(self.prefix[eligible_done].clone())
        self.excluded.add_((done & ~self.eligible).sum())
        self.prefix[done] = 0
        self.discount[done] = 1
        self.eligible[done] = True

    def finish_rollout(self, last_value):
        completed = torch.cat(self.completed) if self.completed else self.prefix[:0]
        self.completed.clear()
        # Legacy overlap-weighted diagnostic only; N-P3O replaces it with its reset-bank estimate.
        active = (self.discount[:, 0] < 1) & self.eligible
        ongoing = self.prefix[active] + self.discount[active] * last_value[active].clamp_min(0)
        estimates = torch.cat((completed, ongoing))
        estimate = estimates.mean(0) if len(estimates) else self.prefix.new_zeros(2)
        return completed, estimate


def validate_model_state(model, state, strict):
    expected = model.state_dict()
    if strict and set(expected) != set(state):
        raise ValueError("checkpoint model keys differ")
    for key, value in state.items():
        if key in expected and (not torch.is_tensor(value) or value.shape != expected[key].shape
                or value.dtype != expected[key].dtype or not torch.isfinite(value).all()):
            raise ValueError(f"invalid checkpoint model tensor {key}")


def method_contract(method, gamma, dual_lr=.001, gae_lambda=.95, *,
                    critic_layout=None, measurement=None):
    if method not in METHODS:
        raise ValueError("unknown two-cost CMDP method")
    if method == "n-p3o":
        if not critic_layout:
            raise ValueError("N-P3O requires the live critic observation layout")
        return dict(schema=NP3O_SCHEMA, method=method,
                    reference="arxiv:2309.15430v1_eq15_eq16_tableIII",
                    channels=list(CHANNELS), budgets=[0., 0.], gamma=gamma, gae_lambda=gae_lambda,
                    penalty_coefficients=[1., 1.], dual_update="none",
                    episode_sampling="exclude_randomized_initial_ages_until_native_reset",
                    cost_return="gae_host_trace_native_timeout_terminal",
                    cost_critic=dict(groups=critic_layout, group_order=list(critic_layout),
                                     hidden_width=128, hidden="elu", output="softplus"),
                    cost_measurement=deepcopy(measurement),
                    policy="separate_reward_min_cost_max_then_per_channel_mean_offset_relu",
                    advantage_normalization="whole_rollout_per_channel_sample_std_plus_epsilon",
                    normalization_epsilon=NORMALIZATION_EPS,
                    cost_offset="((1-gamma)*(discounted_estimate-budget)+raw_advantage_mean)/scale",
                    cost_estimate="fixed_native_reset_raw_observation_bank_current_critic_mean",
                    reset_bank=BANK_SCHEMA,
                    missing_cost_estimate="skip_actor_entropy_kl_fit_critics",
                    cost_key=COST_KEY)
    return dict(schema="hammer_two_cost_lee2023_v3", method=method,
                reference="arxiv:2309.15430v1_eq10_eq11_appendix",
                channels=list(CHANNELS), budgets=[0., 0.], gamma=gamma, gae_lambda=gae_lambda,
                dual_lr=dual_lr, dual_raw_init=-1.3,
                dual_update="adam_raw_parameter_loss_softplus_completed_discounted_episodes",
                episode_sampling="exclude_randomized_initial_ages_until_native_reset",
                cost_return="gae_host_trace_native_timeout_terminal",
                cost_critic="47_input_128_elu_1_softplus",
                policy="separate_reward_min_cost_max_per_channel_standardized_no_denominator",
                cost_key=COST_KEY)


class HammerCMDPPPO(PaperLagrangianUpdate, CatPPO):
    """Shared two-cost collection, values, targets, logging and persistence for future methods."""
    def __init__(self, *args, cmdp_method="ppo-lagrangian", dual_lr=.001, **kwargs):
        super().__init__(*args, **kwargs)
        if cmdp_method not in METHODS or not math.isfinite(dual_lr) or dual_lr <= 0:
            raise ValueError("unsupported CMDP method or dual learning rate")
        if (self.rnd or self.symmetry or self.is_multi_gpu or self.actor.is_recurrent
                or self.critic.is_recurrent or self.normalize_advantage_per_mini_batch):
            raise ValueError("CMDP supports single-device feedforward PPO without extensions")
        self.cmdp_method, self.dual_lr = cmdp_method, dual_lr
        # Use Lee's hidden width and the live task's critic inputs and preprocessing.
        # Default Linear initialization is an explicitly unreported completion.
        devices = [torch.device(self.device)] if torch.device(self.device).type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            self.cost_critics = nn.ModuleList([deepcopy(self._raw_critic) for _ in CHANNELS])
            for critic in self.cost_critics:
                critic.mlp = nn.Sequential(nn.Linear(critic.obs_dim, 128), nn.ELU(),
                                           nn.Linear(128, 1), nn.Softplus()).to(self.device)
        self.cost_optimizer = torch.optim.Adam(self.cost_critics.parameters(), lr=self.learning_rate)
        self.dual = DualMultipliers(self.device, lr=dual_lr)
        self._inference_only = False
        self.np3o_reset_bank = None
        self._np3o_measurement = None
        self.reset_cost_collection()

    @property
    def multipliers(self):
        if self.cmdp_method == "n-p3o":
            return torch.ones_like(self.dual.raw)  # Table III: fixed kappa=1, no dual update.
        return self.dual.multipliers

    def reset_cost_collection(self):
        st = self.storage
        self.costs = torch.zeros(st.num_transitions_per_env, st.num_envs, 2, device=self.device)
        self.cost_values = torch.zeros_like(self.costs)
        self.severities = torch.zeros_like(self.costs)
        self.episodes = EpisodeCosts(st.num_envs, self.device)
        self.cost_estimate_count = 0
        self.cost_offset = None

    def capture_reset_bank(self, obs, episode_ages):
        """Capture once, after final native reset and before synthetic ages/actions."""
        if self.cmdp_method != "n-p3o" or self.np3o_reset_bank is not None:
            return
        if (self.storage.step or episode_ages.shape != (self.storage.num_envs,)
                or episode_ages.count_nonzero()):
            raise ValueError("N-P3O reset bank requires genuine age-zero observations")
        self.np3o_reset_bank = seal_bank(
            obs, self.cost_critics[0], self.storage.num_envs, layout=self._critic_layout()
        )

    def _critic_layout(self):
        return {name: self.storage.observations[name].shape[-1]
                for name in self.cost_critics[0].obs_groups}

    def reset_bank_estimate(self):
        if self.np3o_reset_bank is None:
            return self.costs.new_zeros(2), 0
        with torch.no_grad():
            values = self.values_cost(self.np3o_reset_bank["observations"])
            if not torch.isfinite(values).all() or (values < 0).any():
                raise ValueError("invalid N-P3O reset-bank cost predictions")
            return values.mean(0).detach(), len(values)

    @staticmethod
    def construct_algorithm(obs, env, cfg, device):
        alg = CatPPO.construct_algorithm(obs, env, cfg, device)
        alg._np3o_measurement = install_costs(env.unwrapped, alg.cmdp_method)
        env.unwrapped.metrics_manager.cfg["cat_soft"].func._cmdp_contract = alg.contract()
        alg.hook = env.unwrapped.metrics_manager.cfg["cat_soft"].func
        alg.reset_cost_collection()  # CatPPO replaced stock storage in its factory.
        return alg

    def values_cost(self, obs):
        return torch.cat([critic(obs) for critic in self.cost_critics], dim=-1)

    def act(self, obs):
        actions = super().act(obs)
        self.cost_values[self.storage.step].copy_(self.values_cost(obs).detach())
        return actions

    def process_env_step(self, obs, rewards, dones, extras):
        step = self.storage.step
        costs = extras[COST_KEY]
        severity = extras[SEVERITY_KEY]
        if (costs.shape != self.costs[step].shape or not torch.isfinite(costs).all()
                or not ((costs == 0) | (costs == 1)).all()
                or severity.shape != costs.shape or not torch.isfinite(severity).all()):
            raise ValueError("invalid CMDP frame")
        self.costs[step].copy_(costs)
        self.severities[step].copy_(severity)
        self.episodes.step(costs, dones, self.gamma)
        for critic in self.cost_critics:
            critic.update_normalization(obs)
        # Keep baseline reward/bootstrap behavior in the CaT arm. In the CMDP arm
        # both δ terms are zero; preserve the ordinary timeout reward convention.
        super().process_env_step(obs, rewards, dones, extras)

    def compute_returns(self, obs):
        super().compute_returns(obs)
        with torch.no_grad():
            last = self.values_cost(obs)
            self.cost_targets, raw_cost_advantages = cost_gae(
                self.costs, self.storage.dones, self.cost_values, last, self.gamma, self.lam)
            self.completed_costs, self.cost_estimate = self.episodes.finish_rollout(last)
            if self.cmdp_method == "n-p3o":
                self.cost_estimate, self.cost_estimate_count = self.reset_bank_estimate()
                self.cost_advantages, self.cost_advantage_mean, self.cost_advantage_scale = (
                    normalized_cost_advantages(raw_cost_advantages))
                self.cost_offset = (cost_violation_offset(
                    self.cost_estimate, self.cost_advantage_mean, self.cost_advantage_scale, self.gamma)
                    if self.cost_estimate_count else None)
            else:
                self.cost_advantages = standardize_cost_advantages(raw_cost_advantages)

    def update(self):
        if self._inference_only:
            raise ValueError("actor-only checkpoint load cannot resume training")
        if self.cmdp_method == "ppo-lagrangian":
            self.dual.update(self.completed_costs)
        metrics = self.update_paper()
        metrics["cmdp_completed_episodes"] = float(len(self.completed_costs))
        if self.cmdp_method == "n-p3o":
            metrics["np3o_cost_estimate_count"] = self.cost_estimate_count
            metrics["np3o_actor_skipped"] = float(self.cost_offset is None)
            for i, name in enumerate(CHANNELS):
                metrics[f"np3o_{name}_advantage_mean"] = self.cost_advantage_mean[i].item()
                metrics[f"np3o_{name}_advantage_scale"] = self.cost_advantage_scale[i].item()
                # Missing offsets are omitted, never logged as a valid zero estimate.
                if self.cost_offset is not None:
                    metrics[f"np3o_{name}_offset"] = self.cost_offset[i].item()
        metrics["cmdp_excluded_partial_episodes"] = self.episodes.excluded.item()
        self.episodes.excluded.zero_()
        for i, name in enumerate(CHANNELS):
            metrics[f"cmdp_{name}_raw_count"] = self.costs[..., i].sum().item()
            metrics[f"cmdp_{name}_discounted_estimate"] = self.cost_estimate[i].item()
            metrics[f"cmdp_{name}_completed_discounted_mean"] = self.completed_costs[:, i].mean().item() if len(self.completed_costs) else 0.
            metrics[f"cmdp_{name}_multiplier"] = self.multipliers[i].item()
            metrics[f"cmdp_{name}_max_excess"] = self.severities[..., i].max().item()
        return metrics

    def contract(self):
        if self.cmdp_method == "n-p3o":
            return method_contract(self.cmdp_method, self.gamma, self.dual_lr, self.lam,
                                   critic_layout=self._critic_layout(),
                                   measurement=self._np3o_measurement)
        return method_contract(self.cmdp_method, self.gamma, self.dual_lr, self.lam)

    def train_mode(self):
        super().train_mode()
        self.cost_critics.train()

    def eval_mode(self):
        super().eval_mode()
        self.cost_critics.eval()

    def cat_normalizers(self):
        hook = getattr(self, "hook", None)
        if hook is None:
            return None
        return dict(running={k: v.clone() for k, v in hook._cat.running_maxes.items()},
                    impulse=hook._imp_cmax.clone(), seeded=hook._imp_seeded.clone())

    def save(self):
        if self._inference_only:
            raise ValueError("actor-only checkpoint load cannot save a training checkpoint")
        if self.cmdp_method == "n-p3o" and self.np3o_reset_bank is None:
            raise ValueError("cannot save N-P3O before capturing the native reset bank")
        result = dict(super().save(), hammer_cmdp=dict(contract=self.contract(),
                    critics=self.cost_critics.state_dict(), optimizer=self.cost_optimizer.state_dict(),
                    dual_raw=self.dual.raw.detach().clone(), dual_optimizer=self.dual.optimizer.state_dict(),
                    learning_rate=self.learning_rate,
                    cat_normalizers=self.cat_normalizers()))
        if self.cmdp_method == "n-p3o":
            result["hammer_cmdp"]["reset_bank"] = deepcopy(self.np3o_reset_bank)
        return result

    def load(self, loaded_dict, load_cfg, strict):
        state = loaded_dict.get("hammer_cmdp")
        if state is None or state.get("contract") != self.contract():
            raise ValueError("checkpoint two-cost CMDP method/contract differs")
        if self.cmdp_method == "n-p3o":
            if not strict:
                raise ValueError("N-P3O checkpoint loading requires strict=True")
            bank = validate_bank(state.get("reset_bank"), self.cost_critics[0], self.device,
                                 layout=self._critic_layout())
            if state["dual_optimizer"]["state"]:
                raise ValueError("N-P3O uses fixed penalties and must have empty dual optimizer state")
        dual_raw = state["dual_raw"]
        if dual_raw.shape != (2,) or dual_raw.dtype != self.dual.raw.dtype or not torch.isfinite(dual_raw).all():
            raise ValueError("invalid CMDP dual raw parameters")
        lr = state["learning_rate"]
        if not isinstance(lr, (int, float)) or not math.isfinite(lr) or lr <= 0:
            raise ValueError("invalid CMDP learning rate")
        # Validate all requested model state and disposable optimizers before mutation.
        selected = dict(actor=True, critic=True, optimizer=True) if load_cfg is None else load_cfg
        for key, model in (("actor", self._raw_actor), ("critic", self._raw_critic)):
            if selected.get(key):
                model_state = loaded_dict[f"{key}_state_dict"]
                if any(not torch.isfinite(v).all() for v in model_state.values()):
                    raise ValueError("nonfinite model checkpoint")
                validate_model_state(model, model_state, strict)
        if selected.get("critic"):
            if any(not torch.isfinite(v).all() for v in state["critics"].values()):
                raise ValueError("nonfinite cost critic checkpoint")
            validate_model_state(self.cost_critics, state["critics"], strict)
        if selected.get("optimizer"):
            for optimizer, optimizer_state in ((self.optimizer, loaded_dict["optimizer_state_dict"]),
                                                (self.cost_optimizer, state["optimizer"]),
                                                (self.dual.optimizer, state["dual_optimizer"])):
                candidate = deepcopy(optimizer)
                candidate.load_state_dict(optimizer_state)
                if isinstance(candidate, (torch.optim.Adam, torch.optim.AdamW)):
                    for group in candidate.param_groups:
                        if (not all(math.isfinite(float(group[key])) and group[key] >= 0
                                    for key in ("lr", "eps", "weight_decay"))
                                or not all(0 <= value < 1 for value in group["betas"])):
                            raise ValueError("invalid Adam hyperparameters")
                    for values in candidate.state.values():
                        if values and (not {"step", "exp_avg", "exp_avg_sq"} <= set(values)
                                or not torch.is_tensor(values["step"]) or values["step"].ndim != 0):
                            raise ValueError("invalid Adam slots")
                for param, values in candidate.state.items():
                    for name, value in values.items():
                        if torch.is_tensor(value) and (not torch.isfinite(value).all()
                                or (name != "step" and value.shape != param.shape)):
                            raise ValueError("invalid optimizer tensor checkpoint")
        hook = getattr(self, "hook", None)
        normalizers = state.get("cat_normalizers")
        if hook is not None:
            if not isinstance(normalizers, dict) or set(normalizers) != {"running", "impulse", "seeded"}:
                raise ValueError("missing CaT normalizer checkpoint")
            for key, template in (("impulse", hook._imp_cmax), ("seeded", hook._imp_seeded)):
                value = normalizers[key]
                if value.shape != template.shape or value.dtype != template.dtype or not torch.isfinite(value).all():
                    raise ValueError("invalid CaT normalizer checkpoint")
            if set(normalizers["running"]) - {"joint_velocity_excess"}:
                raise ValueError("unexpected CaT normalizer term")
            for value in (normalizers["impulse"], *normalizers["running"].values()):
                if value.shape != hook._imp_cmax.shape or value.dtype != hook._imp_cmax.dtype or not torch.isfinite(value).all() or (value < 0).any():
                    raise ValueError("invalid CaT normalizer checkpoint")
        # EmpiricalNormalization replaces _std under the runner's inference_mode.
        # Convert such buffers before strict in-place state loading on an already-used runner.
        with torch.inference_mode(False):
            for model in (self._raw_actor, self._raw_critic, self.cost_critics):
                for module in model.modules():
                    for name, value in module._buffers.items():
                        if value is not None and value.is_inference():
                            module._buffers[name] = value.clone()
        result = super().load(loaded_dict, load_cfg, strict)
        if load_cfg is None or load_cfg.get("critic"):
            self.cost_critics.load_state_dict(state["critics"], strict=strict)
        if load_cfg is None or load_cfg.get("optimizer"):
            self.cost_optimizer.load_state_dict(state["optimizer"])
            self.dual.optimizer.load_state_dict(state["dual_optimizer"])
            with torch.no_grad():
                self.dual.raw.copy_(dual_raw)
            self.learning_rate = lr
            if hook is not None:
                hook._cat.running_maxes = {k: v.to(self.device).clone() for k, v in normalizers["running"].items()}
                hook._imp_cmax = normalizers["impulse"].to(self.device).clone()
                hook._imp_seeded = normalizers["seeded"].to(self.device).clone()
        # Runner checkpoints do not restore physical simulator state. A new native
        # reset starts fresh episode prefixes; NEVER join a saved partial episode.
        if self.cmdp_method == "n-p3o":
            self.np3o_reset_bank = bank
        self.storage.clear()
        self.transition.clear()
        self.reset_cost_collection()
        self._inference_only = not (selected.get("actor") and selected.get("critic") and selected.get("optimizer")
                                    and (load_cfg is None or selected.get("iteration")))
        return result
