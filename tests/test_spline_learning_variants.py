"""Age-aware learning treatments retain speed semantics and reject cross-arm reloads."""

from copy import deepcopy
from dataclasses import asdict
import importlib
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from src.tasks.hammer.rl import impact_speed_policy as policy


def variants():
    name = "src.tasks.hammer.mdp.spline_learning_variants"
    assert importlib.util.find_spec(name) is not None, "learning treatment contracts are missing"
    return importlib.import_module(name)


def observations(width=43):
    values = torch.zeros(3, width)
    values[:, -1] = torch.tensor([1., 0., 1.])
    if width == 43:
        values[:, 40] = torch.tensor([0., .2, 1.])
    return TensorDict({"actor": values, "critic": values.clone()}, batch_size=[3])


def model(name, *, actor=True, width=43):
    assert hasattr(policy, name), "age-aware policy model is missing"
    return getattr(policy, name)(observations(width), {"actor": ["actor"], "critic": ["critic"]},
        "actor" if actor else "critic", 13 if actor else 1, hidden_dims=(16, 8),
        distribution_cfg={"class_name": "src.tasks.hammer.rl.impact_speed_policy:ImpactSpeedGaussian",
                          "init_std": 1., "std_type": "scalar"} if actor else None)


def test_age_model_keeps_age_goal_pending_raw_and_masks_only_last_feature():
    actor = model("ImpactSpeedAgeModel")
    obs = observations()
    actor.obs_normalizer.update(torch.ones(12, 43))
    torch.testing.assert_close(actor.obs_normalizer(obs["actor"])[:, 40:], obs["actor"][:, 40:])
    assert actor(obs, stochastic_output=True).shape == (3, 13)
    torch.testing.assert_close(actor.output_distribution_params[2][:, 12], torch.tensor([1., 0., 1.]))
    assert actor.output_distribution_params[2][:, :12].eq(1).all()
    actor(obs, stochastic_output=True)
    (-actor.get_output_log_prob(torch.zeros(3, 13)).sum()).backward()
    assert actor.distribution.std_param.grad is not None


def test_low_noise_changes_only_twelve_initial_standard_deviations_and_keeps_means():
    torch.manual_seed(730)
    age = model("ImpactSpeedAgeModel")
    torch.manual_seed(730)
    noise = model("ImpactSpeedLowNoiseModel")
    torch.testing.assert_close(noise(observations()), age(observations()))
    torch.testing.assert_close(noise.distribution.std_param, torch.tensor([.3] * 12 + [1.]))
    assert noise.distribution.std_param.requires_grad
    for name, value in age.state_dict().items():
        if name != "distribution.std_param":
            torch.testing.assert_close(noise.state_dict()[name], value)
    with torch.no_grad():
        noise.distribution.std_param[:12].fill_(.47)
    restored = model("ImpactSpeedLowNoiseModel")
    restored.load_state_dict(noise.state_dict())
    torch.testing.assert_close(restored.distribution.std_param, torch.tensor([.47] * 12 + [1.]))


def test_legacy_and_age_models_reject_each_others_observation_width():
    with pytest.raises(ValueError, match="42 observations"):
        model("ImpactSpeedModel", width=43)
    with pytest.raises(ValueError, match="43 observations"):
        model("ImpactSpeedAgeModel", width=42)
    assert model("ImpactSpeedModel", width=42).obs_dim == 42
    assert model("ImpactSpeedAgeModel", actor=False).obs_dim == 43


@pytest.mark.parametrize("init_std,std_type", [(0.7, "scalar"), (1., "log")])
def test_age_actor_rejects_initial_exploration_that_would_mislabel_a_or_r(init_std, std_type):
    with pytest.raises(ValueError, match="unit|scalar"):
        policy.ImpactSpeedAgeModel(observations(), {"actor": ["actor"]}, "actor", 13,
            hidden_dims=(8,), distribution_cfg={
                "class_name": "src.tasks.hammer.rl.impact_speed_policy:ImpactSpeedGaussian",
                "init_std": init_std, "std_type": std_type})


def test_age_reads_physical_reset_clock_and_not_randomized_episode_bookkeeping():
    module = variants()
    env = SimpleNamespace(num_envs=3, device="cpu", episode_length_buf=torch.tensor([999, 900, 500]),
                          _sampled_pd500=SimpleNamespace(startup_age=torch.tensor([0., .2, 1.])))
    for variant in ("A", "N", "R"):
        torch.testing.assert_close(module.startup_age(env, variant=variant), torch.tensor([[0.], [.2], [1.]]))
    env._sampled_pd500.startup_age[1] = 0.
    torch.testing.assert_close(module.startup_age(env, variant="A"), torch.tensor([[0.], [0.], [1.]]))
    del env._sampled_pd500
    assert module.startup_age(env, variant="A").eq(0).all()
    env.observation_manager = object()
    with pytest.raises(RuntimeError, match="controller"):
        module.startup_age(env, variant="A")


@pytest.mark.parametrize("play", [False, True])
def test_registered_config_adds_only_age_and_keeps_matching_actor_critic_tail(play):
    module = variants()
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from tests.test_spline_speed_variants import config_value
    baseline = load_env_cfg(module.TASKS["O-long"], play=play)
    baseline_rl = load_rl_cfg(module.TASKS["O-long"])
    for variant in ("A", "N", "R"):
        cfg = load_env_cfg(module.TASKS[variant], play=play)
        assert module.learning_variant(cfg) == variant
        for group in ("actor", "critic"):
            assert tuple(cfg.observations[group].terms)[-3:] == (
                "startup_age", "impact_speed_goal", "impact_speed_pending")
            cfg.observations[group].terms.pop("startup_age")
        assert config_value(cfg) == config_value(baseline)
        rl = load_rl_cfg(module.TASKS[variant])
        assert rl.actor.class_name.endswith("ImpactSpeedLowNoiseModel" if variant == "N" else "ImpactSpeedAgeModel")
        assert rl.critic.class_name.endswith("ImpactSpeedAgeModel")
        rl.actor.class_name = baseline_rl.actor.class_name
        rl.critic.class_name = baseline_rl.critic.class_name
        assert config_value(rl) == config_value(baseline_rl)


@pytest.mark.integration
def test_live_learning_contracts_save_reload_only_own_arm_and_reject_semantic_drift(tmp_path):
    module = variants()
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from src.tasks.hammer.mdp.sampled_pd500 import configure_sampled_pd500, install_sampled_pd500
    from src.tasks.hammer.rl.impact_speed_contract import build_impact_speed_metadata, validate_impact_speed_metadata
    from src.tasks.hammer.rl.impact_speed_wrapper import wrap_impact_speed_env
    from src.tasks.hammer.rl.runner import HammerOnPolicyRunner

    contracts, checkpoints = {}, {}
    for variant in ("O-long", "A", "N", "R"):
        cfg = load_env_cfg(module.TASKS[variant], play=True)
        cfg.scene.num_envs = 2
        configure_sampled_pd500(cfg, gain_mode="variable")
        env = ManagerBasedRlEnv(cfg, device="cpu")
        try:
            install_sampled_pd500(env, gain_mode="variable", startup_ramp_s=.1 if variant == "R" else 0.)
            contract = build_impact_speed_metadata(env, 1.)
            contracts[variant] = contract
            width = 42 if variant == "O-long" else 43
            assert contract["observation_widths"] == {"actor": width, "critic": width}
            assert ("spline_learning_variant" in contract) == (variant != "O-long")
            rl = asdict(load_rl_cfg(module.TASKS[variant]))
            rl["actor"]["hidden_dims"] = rl["critic"]["hidden_dims"] = [16, 8]
            rl["algorithm"]["num_learning_epochs"] = 1
            rl["algorithm"]["num_mini_batches"] = 1
            rl["upload_model"] = False
            wrapped = wrap_impact_speed_env(env, 1.)
            runner = HammerOnPolicyRunner(wrapped, deepcopy(rl))
            if variant == "N":
                runner.learn(num_learning_iterations=1)
            path = tmp_path / f"{variant}.pt"
            runner.save(str(path))
            checkpoints[variant] = path
            if variant == "N":
                runner = HammerOnPolicyRunner(wrapped, deepcopy(rl))
            runner.load(str(path))
            for other, other_path in checkpoints.items():
                if other != variant:
                    with pytest.raises(ValueError, match="metadata mismatch"):
                        runner.load(str(other_path))
            if variant != "O-long":
                with torch.inference_mode():
                    obs, _ = wrapped.reset()
                    assert obs["actor"][:, 40].eq(0).all()
                    env.episode_length_buf[0] = env.max_episode_length - 1
                    obs, _, done, _ = wrapped.step(torch.zeros(2, 13))
                    assert done.tolist() == [1, 0]
                    torch.testing.assert_close(obs["actor"][:, 40], torch.tensor([0., .2]))
                    torch.testing.assert_close(obs["critic"][:, 40], torch.tensor([0., .2]))
                runner.export_policy_to_jit(str(tmp_path), f"{variant}-policy.pt")
                exported = torch.jit.load(str(tmp_path / f"{variant}-policy.pt"))
                with torch.inference_mode():
                    torch.testing.assert_close(exported(obs["actor"]), runner.get_inference_policy()(obs))
                bad = deepcopy(rl)
                bad["actor"]["class_name"] = (
                    "src.tasks.hammer.rl.impact_speed_policy:ImpactSpeedAgeModel" if variant == "N" else
                    "src.tasks.hammer.rl.impact_speed_policy:ImpactSpeedLowNoiseModel")
                with pytest.raises(ValueError, match="model|treatment"):
                    HammerOnPolicyRunner(wrapped, bad)
                term = env.observation_manager.get_term_cfg("actor", "startup_age")
                term.scale = 2.
                with pytest.raises(ValueError, match="observation|age"):
                    build_impact_speed_metadata(env, 1.)
        finally:
            env.close()
    for left in contracts:
        for right in contracts:
            if left != right:
                with pytest.raises(ValueError, match="metadata mismatch"):
                    validate_impact_speed_metadata(contracts[left], contracts[right])
