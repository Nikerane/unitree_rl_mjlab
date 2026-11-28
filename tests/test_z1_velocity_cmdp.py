import torch

from src.tasks.hammer.rl.velocity_cmdp import discounted_cost_returns, velocity_cost


def test_within_step_peak_counts_once_and_limit_is_strict():
    peak = torch.tensor([[3.1415, 0., 0., 0., 0., 0.],
                         [0., 3.2, 3.4, 0., 0., 0.]])
    assert velocity_cost(peak).tolist() == [0., 1.]


def test_terminal_violation_counts_without_crossing_reset():
    costs = torch.tensor([[[0.]], [[1.]]])
    done = torch.tensor([[[False]], [[True]]])
    assert torch.allclose(discounted_cost_returns(costs, done, torch.tensor([[7.]]), .9),
                          torch.tensor([[[.9]], [[1.]]]))


import pytest
from dataclasses import asdict
from copy import deepcopy
from types import SimpleNamespace

from mjlab.tasks.registry import load_runner_cls
from scripts.z1_velocity_cmdp import build_config
from src.tasks.hammer.cat.hook import CatSoftHook
from src.tasks.hammer.rl.velocity_cmdp import COST_KEY, policy_loss


def test_np3o_hinge_preserves_centering_offset():
    ratio = torch.ones(2)
    adv = torch.tensor([-1., 1.])
    assert policy_loss("n-p3o", ratio, ratio, adv, adv, .25, 2.).item() == .5


@pytest.mark.parametrize("method", ["n-p3o", "ppo-lagrangian"])
def test_runner_collects_final_cost_and_updates_both_critics(method):
    from mjlab.envs import ManagerBasedRlEnv
    from src.tasks.hammer.rl.impact_speed_wrapper import (
        configure_impact_speed_controller, configure_impact_speed_experiment,
        install_impact_speed_controller, wrap_impact_speed_env,
    )

    _, task, cfg = build_config(method, 0)
    _, _, baseline = build_config("cat", 0)
    expected = asdict(baseline.agent)
    actual = asdict(cfg.agent)
    actual["algorithm"].pop("cmdp_method")
    actual["algorithm"]["class_name"] = expected["algorithm"]["class_name"]
    assert actual == expected
    cfg.env.scene.num_envs = 2
    cfg.agent.num_steps_per_env = 2
    cfg.agent.algorithm.num_learning_epochs = 1
    cfg.agent.algorithm.num_mini_batches = 1
    configure_impact_speed_experiment(cfg.env, bounds=cfg.speed_bounds, cost=cfg.speed_cost, mode=cfg.speed_mode)
    configure_impact_speed_controller(cfg.env, sampled_pd500=True, gain_mode="variable")
    env = ManagerBasedRlEnv(cfg.env, device="cpu")
    try:
        install_impact_speed_controller(env, sampled_pd500=True, gain_mode="variable")
        wrapped = wrap_impact_speed_env(env, clip_actions=cfg.agent.clip_actions)
        runner = load_runner_cls(task)(wrapped, asdict(cfg.agent), device="cpu")
        alg = runner.alg
        obs, _ = wrapped.reset()
        hook = env.metrics_manager.cfg["cat_soft"].func
        tracker = hook._substep_tracker(env)
        assert isinstance(hook, CatSoftHook)
        tracker._robot = SimpleNamespace(data=SimpleNamespace(joint_vel=torch.zeros(2, 6)))
        before = [deepcopy(model.state_dict()) for model in (alg.actor, alg.critic, alg.cost_critic)]
        for step in range(2):
            alg.act(obs)
            for substep in range(env.cfg.decimation):
                tracker._robot.data.joint_vel[0, 2] = 3.2 if step == 1 and substep == 1 else 0.
                tracker(env)
            hook(env)
            assert env.extras[COST_KEY].tolist() == ([0., 0.] if step == 0 else [1., 0.])
            assert "joint_velocity_excess" not in hook._cat.probs
            assert "joint_impulse_excess" in hook._cat.probs
            assert env.extras["cat_delta"].count_nonzero() == 0
            dones = torch.full((2,), step == 1)
            alg.process_env_step(obs, torch.tensor([1., -.1]), dones, env.extras)
        alg.compute_returns(obs)
        assert alg.cost_returns[:, 0, 0].tolist() == pytest.approx([alg.gamma, 1.])
        assert alg.cost_returns[:, 1, 0].count_nonzero() == 0
        metrics = alg.update()
        assert metrics["velocity_violation_count"] == 1
        assert metrics["estimated_cost_return"] == pytest.approx(alg.gamma / 2)
        if method == "ppo-lagrangian":
            assert metrics["lagrange_multiplier"] > 0
        for original, model in zip(before, (alg.actor, alg.critic, alg.cost_critic)):
            assert any(not torch.equal(original[k], v) for k, v in model.named_parameters())
    finally:
        env.close()
