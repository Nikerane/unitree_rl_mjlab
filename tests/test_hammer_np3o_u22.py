"""CPU regression oracles for the N-P3O learner port to the U22 observation layout."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from rsl_rl.models import MLPModel
from tensordict import TensorDict

from src.tasks.hammer.rl.cat_storage import CatRolloutStorage
from src.tasks.hammer.mdp.impulse_bound import _ENV_SUBSTEP_IMPULSE_ATTR
from src.tasks.hammer.mdp.velocity_bound import _ENV_SUBSTEP_ATTR
from src.tasks.hammer.rl.cmdp import (
    COST_KEY,
    LIMIT,
    SEVERITY_KEY,
    HammerCMDPPPO,
    cost_gae,
    install_costs,
)
from src.tasks.hammer.rl.np3o import (
    cost_violation_offset,
    normalized_cost_advantages,
    np3o_surrogate,
)
from src.tasks.hammer.rl.np3o_reset_bank import _digest, seal_bank, validate_bank
from tests.test_cat_soft_hook import ACTIVE, _env, _ihook


def _algorithm(method="n-p3o", *, worlds=2, critic_width=56):
    obs = TensorDict({
        "actor": torch.linspace(-1, 1, worlds * 56).reshape(worlds, 56),
        "critic": torch.linspace(-.5, 1.5, worlds * critic_width).reshape(worlds, critic_width),
    }, [worlds])
    groups = {"actor": ["actor"], "critic": ["critic"]}
    actor = MLPModel(obs, groups, "actor", 13, hidden_dims=[8], distribution_cfg={
        "class_name": "rsl_rl.modules:GaussianDistribution", "init_std": .1,
    })
    critic = MLPModel(obs, groups, "critic", 1, hidden_dims=[8], obs_normalization=True)
    storage = CatRolloutStorage("rl", worlds, 2, obs, [13], "cpu")
    rng = torch.get_rng_state().clone()
    alg = HammerCMDPPPO(actor, critic, storage, cmdp_method=method, num_learning_epochs=1,
                        num_mini_batches=1, schedule="fixed", desired_kl=None, device="cpu")
    assert torch.equal(rng, torch.get_rng_state())
    return alg, obs


def _collect_two_steps(alg, obs):
    # Finite-horizon wrappers collapse terminal/time-limit flags into dones and
    # omit time_outs. Each channel gets a distinct positive terminal cost.
    costs = torch.tensor([[[0., 0.], [0., 0.]], [[1., 0.], [0., 1.]]])
    dones = torch.zeros(2, dtype=torch.long)
    with torch.inference_mode():
        for index, channel_cost in enumerate(costs):
            alg.act(obs)
            extras = {COST_KEY: channel_cost, SEVERITY_KEY: channel_cost * .1,
                      "cat_delta": torch.zeros(2), "cat_r_pos": torch.ones(2)}
            alg.process_env_step(obs, torch.ones(2), dones + index, extras)
        alg.compute_returns(obs)


def test_reward_min_and_separate_cost_max_clip_at_different_endpoints():
    ratios = torch.tensor([.5, 1., 1.5], requires_grad=True)
    reward_adv = torch.ones(3)
    cost_adv = torch.tensor([[1., -2.], [1., -2.], [1., -2.]])
    loss = np3o_surrogate(ratios, reward_adv, cost_adv, torch.tensor([0., 3.]), .2)
    loss.backward()
    # Reward selects [.5,1,1.2], positive cost selects [.8,1,1.5] and
    # negative cost selects [-1,-2,-2.4]. Both cost hinges are active.
    assert loss.item() == pytest.approx(-.9 + 1.1 + (3. - 1.8))
    torch.testing.assert_close(ratios.grad, torch.tensor([-1., -2 / 3, 1 / 3]))


def test_rollout_means_restore_offsets_before_independent_hinges():
    raw = torch.tensor([[[1., -5.]], [[3., -1.]]], dtype=torch.float64)
    adv, mean, scale = normalized_cost_advantages(raw)
    torch.testing.assert_close(mean, torch.tensor([2., -3.], dtype=raw.dtype))
    torch.testing.assert_close(scale, torch.tensor([2. ** .5, 8. ** .5], dtype=raw.dtype))
    offset = cost_violation_offset(torch.tensor([2., 5.], dtype=raw.dtype), mean, scale, .9)
    ratios = torch.ones(2, dtype=raw.dtype, requires_grad=True)
    loss = np3o_surrogate(ratios, torch.zeros_like(ratios), adv.reshape(2, 2), offset, .2)
    loss.backward()
    assert loss.item() == pytest.approx(2.2 / 2. ** .5)
    torch.testing.assert_close(ratios.grad, adv.reshape(2, 2)[:, 0] / 2)


def test_hinge_uses_mean_before_positive_part():
    ratios = torch.ones(2, requires_grad=True)
    costs = torch.tensor([[2., -4.], [-4., 2.]])
    loss = np3o_surrogate(ratios, torch.zeros(2), costs, torch.full((2,), .5), .2)
    loss.backward()
    assert loss.item() == 0.
    torch.testing.assert_close(ratios.grad, torch.zeros(2))


def test_two_cost_gae_stops_at_terminal_but_bootstraps_rollout_cut():
    costs = torch.tensor([[[1., 0.], [0., 1.]], [[0., 1.], [1., 0.]]])
    dones = torch.tensor([[[False], [False]], [[True], [False]]])
    next_values = torch.tensor([[99., 99.], [2., 4.]])
    targets, advantages = cost_gae(costs, dones, torch.zeros_like(costs), next_values, .9, .95)
    expected = torch.tensor([[[1., .855], [2.394, 4.078]], [[0., 1.], [2.8, 3.6]]])
    torch.testing.assert_close(targets, expected)
    torch.testing.assert_close(advantages, expected)


def test_u22_cost_hook_snapshots_both_physical_caps_and_has_zero_cat_delta():
    caps = torch.tensor([.369, .246, .738, .369, .246, .0164])
    peak = torch.full((4, 6), LIMIT)
    impulse = caps.expand(4, -1).clone()
    peak[[0, 2], 2] += .25
    impulse[[1, 2], 5] += .001
    hook = _ihook(imp_max_p=.5, imp_limit=caps, use_vel=True, vel_detection="substep")
    env = _env(torch.zeros_like(peak), torch.zeros(4, len(ACTIVE)), impulse=impulse)
    env.num_envs, env.device, env.physics_dt = 4, "cpu", .002
    env.scene["robot"].joint_names = [f"joint{i + 1}" for i in range(6)]
    env.metrics_manager = SimpleNamespace(cfg={"cat_soft": SimpleNamespace(func=hook)})
    setattr(env, _ENV_SUBSTEP_ATTR, SimpleNamespace(peak_qv_joint=peak, _joint_ids=list(range(6))))
    accumulator = getattr(env, _ENV_SUBSTEP_IMPULSE_ATTR)
    accumulator._window, accumulator._subtract_baseline = 25, True

    measurement = install_costs(env, "n-p3o")
    assert measurement["rolling_window_substeps"] == 25
    assert measurement["physics_dt_s"] == .002
    assert measurement["rolling_impulse_caps_nms"] == caps.tolist()
    hook(env)
    assert env.extras["cat_delta"].count_nonzero() == 0
    assert all(prob.count_nonzero() == 0 for prob in hook._cat.probs.values())
    torch.testing.assert_close(hook.constraint_telemetry()["lambda_per_joint"], impulse)
    peak.zero_()
    impulse.zero_()
    torch.testing.assert_close(env.extras[COST_KEY], torch.tensor([[1., 0.], [0., 1.], [1., 1.], [0., 0.]]))
    torch.testing.assert_close(env.extras[SEVERITY_KEY], torch.tensor([[.25, 0.], [0., .001], [.25, .001], [0., 0.]]))


def test_reset_bank_uses_transformed_width_preserves_raw_reset_and_uses_live_critics():
    alg, obs = _algorithm()
    with pytest.raises(ValueError, match="age-zero"):
        alg.capture_reset_bank(obs, torch.tensor([0, 1]))
    rng = torch.get_rng_state().clone()
    raw_reset = obs["critic"].clone()
    alg.capture_reset_bank(obs, torch.zeros(2, dtype=torch.long))
    assert torch.equal(rng, torch.get_rng_state())
    obs["critic"].fill_(37.)
    bank = alg.np3o_reset_bank
    assert not bank["observations"]["critic"].requires_grad
    torch.testing.assert_close(bank["observations"]["critic"], raw_reset)
    for critic in alg.cost_critics:
        assert critic.mlp[0].in_features == 56
        critic.update_normalization(obs)
    estimate, count = alg.reset_bank_estimate()
    assert count == 2 and not estimate.requires_grad
    torch.testing.assert_close(estimate, alg.values_cost(bank["observations"]).mean(0))


def test_bank_rejects_altered_per_group_width_even_if_total_and_digest_match():
    obs = TensorDict({"critic": torch.zeros(2, 55), "phase": torch.zeros(2, 1)}, [2])
    critic = MLPModel(obs, {"critic": ["critic", "phase"]}, "critic", 1, hidden_dims=[8])
    layout = {"critic": 55, "phase": 1}
    bank = seal_bank(obs, critic, 2, layout=layout)
    validate_bank(bank, critic, "cpu", layout=layout)
    bank["observations"] = {"critic": torch.zeros(2, 54), "phase": torch.zeros(2, 2)}
    bank["sha256"] = _digest(bank["observations"])
    with pytest.raises(ValueError, match="reset bank"):
        validate_bank(bank, critic, "cpu", layout=layout)


def test_checkpoint_prevalidates_bank_and_loads_across_world_counts():
    alg, obs = _algorithm()
    alg.capture_reset_bank(obs, torch.zeros(2, dtype=torch.long))
    _collect_two_steps(alg, obs)
    metrics = alg.update()
    assert metrics["cmdp_velocity_raw_count"] == metrics["cmdp_impulse_raw_count"] == 1.
    assert metrics["np3o_actor_skipped"] == 0.
    assert alg.optimizer.state and alg.cost_optimizer.state and not alg.dual.optimizer.state
    assert torch.equal(alg.multipliers, torch.ones(2))

    saved = deepcopy(alg.save())
    assert saved["hammer_cmdp"]["contract"]["cost_critic"]["groups"] == {"critic": 56}
    wrong_width, _ = _algorithm(critic_width=44)
    with pytest.raises(ValueError, match="contract differs"):
        wrong_width.load(saved, {"actor": True, "critic": True}, strict=True)
    evaluator, eval_obs = _algorithm(worlds=3)
    before = deepcopy(evaluator.actor.state_dict())
    corrupted = deepcopy(saved)
    corrupted["hammer_cmdp"]["reset_bank"]["sha256"] = "bad"
    with pytest.raises(ValueError, match="reset bank"):
        evaluator.load(corrupted, {"actor": True, "critic": True}, strict=True)
    for key, value in evaluator.actor.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)

    evaluator.load(saved, {"actor": True, "critic": True}, strict=True)
    assert evaluator.np3o_reset_bank["count"] == 2
    torch.testing.assert_close(evaluator.actor(eval_obs), alg.actor(eval_obs), rtol=0, atol=0)
    with pytest.raises(ValueError, match="actor-only"):
        evaluator.update()


def test_n_p3o_checkpoint_cannot_cross_other_method_contracts():
    alg, obs = _algorithm()
    alg.capture_reset_bank(obs, torch.zeros(2, dtype=torch.long))
    saved = alg.save()
    for method in ("cat", "ppo-lagrangian"):
        old, _ = _algorithm(method)
        assert old.contract()["schema"] == "hammer_two_cost_lee2023_v3"
        assert "reset_bank" not in old.save()["hammer_cmdp"]
        with pytest.raises(ValueError, match="contract differs"):
            old.load(saved, {"actor": True}, strict=True)
