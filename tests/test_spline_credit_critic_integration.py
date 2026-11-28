"""Bounded real-manager development checks, not trained-policy evaluations.

Exactly two manually driven environment steps are executed across the two new
cells: one step in each two-world CPU environment (four world transitions,
320 world physics-substeps at the admitted 80-substep decimation). A third
legacy environment is constructed/reset for metadata only. Event state is
synthetically staged to exercise manager ordering, not physical strike quality.
"""
from dataclasses import asdict
import json
from pathlib import Path
import shutil

import pytest
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from src.tasks.hammer.cat.keys import CAT_DELTA_KEY, CAT_R_POS_KEY
from src.tasks.hammer.config.z1.spline_credit_critic_cfg import TASKS
from src.tasks.hammer.mdp.sampled_pd500 import configure_sampled_pd500, install_sampled_pd500
from src.tasks.hammer.rl.impact_speed_contract import build_impact_speed_metadata
from src.tasks.hammer.rl.impact_speed_wrapper import wrap_impact_speed_env
from src.tasks.hammer.rl.runner import HammerOnPolicyRunner
from src.tasks.hammer.rl.spline_credit_critic_contract import credit_critic_metadata


pytestmark = pytest.mark.integration


def guard_disk():
    assert shutil.disk_usage(Path(__file__).resolve().parent).free >= 600 * 1024**2


@pytest.fixture(scope="module")
def earlier_checkpoints():
    return {}


def credit_units(env):
    index = env.reward_manager.active_terms.index("accepted_spline_strike")
    return env.reward_manager._step_reward[:, index].clone() * env.step_dt


@pytest.mark.parametrize("deadline,mode", [(50, "event"), (200, "current")])
def test_real_managers_checkpoint_and_one_native_deadline_step(
    deadline, mode, tmp_path, monkeypatch, earlier_checkpoints,
):
    guard_disk()
    cfg = load_env_cfg(TASKS[(deadline, mode)], play=False)
    assert cfg.episode_length_s == 20.
    cfg.scene.num_envs = 2
    configure_sampled_pd500(cfg, gain_mode="variable")
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        install_sampled_pd500(env, gain_mode="variable")
        wrapped = wrap_impact_speed_env(env, 1.)
        with torch.inference_mode():
            wrapped.reset()
            tracker = env._hammer_first_strike
            owner = env.reward_manager.get_term_cfg("accepted_spline_strike").func
            assert owner is env._spline_deadline_credit
            assert not tracker.started.any()
            assert tracker._substep_count.eq(0).all()
            assert owner.unpaid_credit.eq(0).all()
            initial = env.observation_manager.compute()
            assert initial["actor"].shape == (2, 43)
            assert initial["critic"].shape == (2, 47 if mode == "event" else 43)
            if mode == "event":
                assert initial["critic"][:, -4:].eq(0).all()

            metadata = build_impact_speed_metadata(env, 1.)
            assert metadata["observation_widths"] == {
                "actor": 43, "critic": 47 if mode == "event" else 43,
            }
            assert metadata["credit_critic_experiment"]["credit_deadline_ms"] == deadline
            assert metadata["safety"]["cat_soft"]["use_vel"] is True
            assert metadata["safety"]["cat_soft"]["imp_max_p"] == .2
            json.dumps(metadata, allow_nan=False)
            rl = asdict(load_rl_cfg(TASKS[(deadline, mode)]))
            rl["actor"]["hidden_dims"] = rl["critic"]["hidden_dims"] = [16, 8]
            rl["upload_model"] = False
            rl["logger"] = "tensorboard"
            runner = HammerOnPolicyRunner(wrapped, rl)
            assert runner.alg.actor.obs_dim == 43
            assert runner.alg.critic.obs_dim == (47 if mode == "event" else 43)
            checkpoint = tmp_path / f"credit{deadline}-{mode}.pt"
            runner.save(str(checkpoint))
            runner.load(str(checkpoint))
            for prior in earlier_checkpoints.values():
                with pytest.raises(ValueError, match="metadata mismatch"):
                    runner.load(str(prior))
            earlier_checkpoints[(deadline, mode)] = checkpoint

            # Stage immutable onset snapshots in the actual tracker. World0
            # has finalized an earlier event but its contact-relative clock
            # continues; world1 is an unpaid event at contact time zero.
            dt, substeps = env.physics_dt, env.cfg.decimation
            assert dt == .00025 and substeps == 80
            threshold = round(deadline / 1000. / dt)
            due_boundary = ((threshold + substeps - 1) // substeps) * substeps
            tracker._state[:] = torch.tensor([3, 2])
            tracker._finalized[:] = torch.tensor([True, False])
            tracker._event_age[:] = torch.tensor([tracker._window, 0])
            tracker._onset_head_w.copy_(env._strike_reference._nail)
            tracker._v_precontact.fill_(1.)
            tracker._first_contact_time_s.zero_()
            tracker._substep_count[:] = torch.tensor([due_boundary - substeps, 0])
            env.reset_buf = env.termination_manager.compute()
            assert not env.reset_buf.any()
            env.reward_manager.compute(env.step_dt)
            torch.testing.assert_close(credit_units(env), torch.zeros(2))
            torch.testing.assert_close(owner.unpaid_credit, torch.ones(2))
            before = env.observation_manager.compute(update_history=True)
            if mode == "event":
                # At40ms, the50ms deadline pays at the60ms policy boundary.
                # The feature must report20ms remaining, not10ms nominally.
                full = round(.2 / dt)
                expected = torch.tensor([
                    [1., (due_boundary - substeps) / full, 1., substeps / full],
                    [1., 0., 1., due_boundary / full],
                ])
                torch.testing.assert_close(before["critic"][:, -4:], expected)

            original_substep = env.metrics_manager.compute_substep
            calls = 0

            def final_substep_velocity_peak():
                nonlocal calls
                original_substep()
                calls += 1
                if calls == substeps:
                    env._hammer_substep_peak_qv.peak_qv_joint[0, 1] = 5.

            monkeypatch.setattr(env.metrics_manager, "compute_substep", final_substep_velocity_peak)
            obs, rewards, done, extras = wrapped.step(torch.zeros(2, 13))
            assert calls == substeps
            torch.testing.assert_close(credit_units(env), torch.tensor([1., 0.]))
            torch.testing.assert_close(owner.unpaid_credit, torch.tensor([0., 1.]))
            assert extras[CAT_R_POS_KEY][0] >= 1. - 1e-6
            assert extras[CAT_DELTA_KEY][0] > 0.
            assert torch.isfinite(rewards).all()
            if deadline == 200:
                assert done.tolist() == [1, 0]
                assert env.reset_terminated.tolist() == [True, False]
                assert extras["time_outs"].tolist() == [False, False]
                assert not tracker.started[0]
                assert tracker._substep_count[0] == 0
                assert obs["actor"][0, 40] == 0.
            else:
                assert done.tolist() == [0, 0]
                assert tracker.started.tolist() == [True, True]
                assert tracker.finalized[0]
                assert tracker._event_age[0] == tracker._window
                torch.testing.assert_close(obs["critic"][0, -4:], torch.tensor([1., .3, 0., 0.]))
                assert obs["critic"][1, -2] == 1.

            # Re-reading through the actual reward manager at the same state
            # cannot duplicate the paid event, and advances no physics.
            env.reward_manager.compute(env.step_dt)
            torch.testing.assert_close(credit_units(env), torch.zeros(2))
            # An actual external per-world reset clears pending credit without
            # manufacturing a payment or retaining any critic event state.
            reset_obs, _ = env.reset(env_ids=torch.tensor([1]))
            assert owner.unpaid_credit.eq(0).all()
            assert not tracker.started[1]
            assert tracker._substep_count[1] == 0
            if mode == "event":
                assert reset_obs["critic"][1, -4:].eq(0).all()
                torch.testing.assert_close(reset_obs["critic"][0, -4:], torch.tensor([1., .3, 0., 0.]))
            print(json.dumps({"development_qualification": True, "deadline_ms": deadline,
                              "critic_mode": mode, "environment_steps": 1,
                              "world_transitions": 2, "trained_policy_rollouts": 0}))
    finally:
        env.close()


def test_real_legacy_non_spline_metadata_never_looks_up_spline_credit(monkeypatch):
    from tests.test_impact_speed_contract import _cfg

    guard_disk()
    env = ManagerBasedRlEnv(_cfg(), device="cpu")
    try:
        with torch.inference_mode():
            env.reset()
            assert "accepted_spline_strike" not in env.reward_manager.active_terms
            original = env.reward_manager.get_term_cfg
            observed = []

            def checked_lookup(name):
                observed.append(name)
                assert name != "accepted_spline_strike", "legacy task must not query a missing spline reward"
                return original(name)

            monkeypatch.setattr(env.reward_manager, "get_term_cfg", checked_lookup)
            assert credit_critic_metadata(env) is None
            metadata = build_impact_speed_metadata(env, 1.)
            assert metadata["observation_widths"] == {"actor": 42, "critic": 42}
            assert "credit_critic_experiment" not in metadata
            assert "accepted_spline_strike" not in observed
            print(json.dumps({"development_qualification": True, "legacy_non_spline": True,
                              "environment_steps": 0, "trained_policy_rollouts": 0}))
    finally:
        env.close()
