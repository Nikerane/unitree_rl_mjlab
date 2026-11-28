"""Matched reset cohorts and selector-only evidence for the bounded ablation."""

from types import SimpleNamespace

import pytest
import torch

from scripts import evaluate_impact_speed as evaluator


def test_balanced_cohort_is_opt_in_and_rejects_incomplete_route_triplets(tmp_path):
    argv = ["--task", "task", "--checkpoint", "model.pt", "--speed-bounds", "1", "1.5",
            "--speed-cost", ".8", "--seed", "20261001", "--num-envs", "96",
            "--mode", "policy", "--output", str(tmp_path / "eval")]
    assert evaluator.parse_args(argv).balanced_routes is False
    assert evaluator.parse_args(argv + ["--balanced-routes"]).balanced_routes is True
    argv[argv.index("96")] = "95"
    with pytest.raises(SystemExit):
        evaluator.parse_args(argv + ["--balanced-routes"])


def test_physical_reset_identity_excludes_observations_but_detects_state_and_reference_changes():
    from src.tasks.hammer.mdp.references import SingleStrikeReference
    ref = SingleStrikeReference(2, "cpu", path_shape="quintic", overshoot=.02)
    ref._anchor(torch.ones(2, dtype=torch.bool),
                torch.tensor([[.48, 0., .2], [.52, 0., .2]]),
                torch.tensor([[.5, 0., .02], [.5, 0., .02]]))
    ref.set_route_signs(torch.tensor([-1, 1]))
    env = SimpleNamespace(num_envs=2, _strike_reference=ref,
        sim=SimpleNamespace(data=SimpleNamespace(qpos=torch.zeros(2, 7), qvel=torch.zeros(2, 7))),
        scene={name: SimpleNamespace(data=SimpleNamespace(site_pos_w=torch.zeros(2, 2, 3)))
               for name in ("robot", "nail_block")})
    obs = {key: torch.zeros(2, 42) for key in ("actor", "critic")}
    before = evaluator.reset_identity_evidence(env, obs)
    obs["actor"][0, 3] = 4.
    after = evaluator.reset_identity_evidence(env, obs)
    assert before["physical_reset_hashes"] == after["physical_reset_hashes"]
    assert before["observation_hashes"][0]["actor"] != after["observation_hashes"][0]["actor"]
    assert before["observation_hashes"][0]["critic"] == after["observation_hashes"][0]["critic"]
    assert before["sensor_noise_hashes"][0] != after["sensor_noise_hashes"][0]
    obs["actor"][0, 30:34] = obs["critic"][0, 30:34] = 7.
    assert evaluator.reset_identity_evidence(env, obs)["sensor_noise_hashes"] == after["sensor_noise_hashes"]
    for tensor in (env.sim.data.qpos, env.sim.data.qvel,
                   env.scene["nail_block"].data.site_pos_w, ref._nail):
        tensor[0].add_(.001)
        changed = evaluator.reset_identity_evidence(env, obs)
        assert changed["physical_reset_hashes"][0] != after["physical_reset_hashes"][0]
        assert changed["physical_reset_hashes"][1] == after["physical_reset_hashes"][1]
        after = changed
    ref.set_route_signs(torch.tensor([0, 1]))
    assert evaluator.reset_identity_evidence(env, obs)["physical_reset_hashes"][0] != after["physical_reset_hashes"][0]


def test_selector_clipping_ignores_motor_coordinates_and_inactive_outputs():
    from tests.test_impact_speed_evaluation import transition
    acc = evaluator.EpisodeAccumulator(3, gamma=.99, coefficient=.8)
    raw = torch.full((3, 13), 5.)
    raw[:, 12] = torch.tensor([.5, -1.5, 2.])
    outcome, physical = transition((False,) * 3, (False,) * 3)
    physical["route_sign"] = torch.tensor([-1, 0, 1])
    acc.update(outcome, physical, raw, torch.ones(3))
    raw[:, 12] = 100.
    acc.update(outcome, physical, raw, torch.zeros(3))
    rows = acc.finish()
    assert [row["selector_clipping_count"] for row in rows] == [0, 1, 1]
    assert all(row["clipping_count"] > row["selector_clipping_count"] for row in rows)
    report = evaluator.summarize_selector_clipping(rows, expected_episode_count=3)
    assert report["attempts"] == report["active_decisions"] == 3
    assert report["clipped_decisions"] == 2
    assert report["lower_clipped_decisions"] == report["upper_clipped_decisions"] == 1
    assert report["fraction_of_active_decisions"] == pytest.approx(2 / 3)
    assert report["by_route"]["R-"]["clipped_decisions"] == 0
    # Unfinished first attempts remain in the cohort; later episodes do not.
    assert evaluator.summarize_selector_clipping(rows + [dict(rows[0], episode=1)],
        expected_episode_count=3) == report
    with pytest.raises(ValueError, match="first"):
        evaluator.summarize_selector_clipping(rows[:-1], expected_episode_count=3)


def test_selector_boundary_values_are_not_clipped_and_inactive_attempts_have_no_fraction():
    from tests.test_impact_speed_evaluation import transition
    acc = evaluator.EpisodeAccumulator(2, gamma=.99, coefficient=.8)
    outcome, physical = transition()
    raw = torch.zeros(2, 13)
    raw[:, 12] = torch.tensor([-1., 1.])
    acc.update(outcome, physical, raw, torch.ones(2))
    report = evaluator.summarize_selector_clipping(acc.finish(), expected_episode_count=2)
    assert report["clipped_decisions"] == 0
    assert report["fraction_of_active_decisions"] == 0.
    acc = evaluator.EpisodeAccumulator(2, gamma=.99, coefficient=.8)
    raw[:, 12] = float("inf")
    acc.update(outcome, physical, raw, torch.zeros(2))
    report = evaluator.summarize_selector_clipping(acc.finish(), expected_episode_count=2)
    assert report["attempts"] == 2
    assert report["active_decisions"] == report["clipped_decisions"] == 0
    assert report["fraction_of_active_decisions"] is None


@pytest.mark.integration
def test_balanced_reset_uses_route_poses_preserves_rng_and_restores_sampler():
    from mjlab.envs import ManagerBasedRlEnv
    from src.tasks.hammer.config.z1 import _free_time_quintic_env_cfg
    cfg = _free_time_quintic_env_cfg(play=False, route_mode="three_starts")
    cfg.scene.num_envs = 6
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        sampler = env.event_manager.get_term_cfg("sample_strike_route_signs")
        original = sampler.func
        env.reset(seed=20261001)
        native_rng = torch.get_rng_state().clone()
        with evaluator.BalancedRouteReset(env):
            obs, _ = env.reset(seed=20261001)
        assert sampler.func is original
        assert torch.equal(torch.get_rng_state(), native_rng)
        signs = env._strike_reference.route_signs()
        assert signs.tolist() == [-1, 0, 1, -1, 0, 1]
        ids = env.action_manager.get_term("joint_position").target_ids
        expected = torch.tensor(cfg.events["reset_strike_route_joints"].params["route_joint_positions"])
        torch.testing.assert_close(env.scene["robot"].data.joint_pos[:, ids], expected[signs.long() + 1])
        robot = env.scene["robot"]
        sites, _ = robot.find_sites(("hammer_head_site",))
        torch.testing.assert_close(env._strike_reference._head0, robot.data.site_pos_w[:, sites].squeeze(1))
        first = evaluator.reset_identity_evidence(env, obs)
        with evaluator.BalancedRouteReset(env):
            obs, _ = env.reset(seed=20261001)
        assert evaluator.reset_identity_evidence(env, obs) == first
    finally:
        env.close()
