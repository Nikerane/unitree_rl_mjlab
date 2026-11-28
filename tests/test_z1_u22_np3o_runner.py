"""Timed N-P3O honors adapted observations and validates checkpoint scope."""

from types import SimpleNamespace

import pytest
import torch
from mjlab.rl.runner import MjlabOnPolicyRunner
from tensordict import TensorDict

from scripts.z1_u22_np3o_runner import TimedNP3ORunner
from scripts.z1_u22_timed_pair import select_timed_method


def test_timed_method_keeps_historical_default_and_checks_new_checkpoint_identity():
    old = {"infos": {"optimized_objective": {}}}
    new = {
        "infos": {"optimized_objective": {"constraint_method": "n-p3o"}},
        "hammer_cmdp": {},
    }
    assert select_timed_method(None) == select_timed_method(None, old) == "ppo"
    assert select_timed_method("n-p3o") == select_timed_method(None, new) == "n-p3o"
    with pytest.raises(ValueError, match="match"):
        select_timed_method("n-p3o", old)
    with pytest.raises(ValueError, match="learner state differ"):
        select_timed_method(None, dict(old, hammer_cmdp={}))
    with pytest.raises(ValueError, match="learner state differ"):
        select_timed_method(None, {"infos": new["infos"]})


def test_learner_uses_the_actual_adapted_age_zero_batch_once(monkeypatch):
    runner = TimedNP3ORunner.__new__(TimedNP3ORunner)
    runner.cfg = {"num_steps_per_env": 24}
    adapted = TensorDict({"actor": torch.ones(2, 56), "critic": torch.ones(2, 56)}, [2])
    ages = torch.zeros(2, dtype=torch.long)
    reads = []

    def get_observations():
        reads.append(adapted)
        return adapted

    runner.env = SimpleNamespace(
        unwrapped=SimpleNamespace(common_step_counter=0, obs_buf={"critic": torch.zeros(2, 47)}),
        episode_length_buf=ages, get_observations=get_observations,
    )
    runner.alg = SimpleNamespace(
        np3o_reset_bank=None, _inference_only=False, storage=SimpleNamespace(step=0),
    )
    captured = []

    def capture(obs, episode_ages):
        captured.append((obs, episode_ages))
        runner.alg.np3o_reset_bank = {"count": 2}

    runner.alg.capture_reset_bank = capture

    def base_learn(self, n):
        assert n == 1
        assert self.env.get_observations() is adapted
        assert self.current_learning_iteration == 0

    monkeypatch.setattr(MjlabOnPolicyRunner, "learn", base_learn)
    runner.learn(1)
    assert len(reads) == len(captured) == 1
    assert captured[0][0] is adapted and captured[0][1] is ages
    assert runner.env.get_observations is get_observations


@pytest.mark.parametrize("full_load", [False, True])
def test_timed_runner_rejects_task_mismatch_before_load_and_restores_only_resume_clock(
    tmp_path, full_load,
):
    runner = TimedNP3ORunner.__new__(TimedNP3ORunner)
    runner.device = "cpu"
    runner.cfg = {"num_steps_per_env": 24}
    runner.current_learning_iteration = 0
    calls = []
    runner.env = SimpleNamespace(
        unwrapped=SimpleNamespace(common_step_counter=0), reset=lambda: calls.append("reset"),
    )

    def load(_, config, strict):
        assert strict and config["actor"] and config["critic"]
        assert config["optimizer"] is full_load and config["iteration"] is full_load
        runner.alg._inference_only = not full_load
        calls.append("load")

    runner.alg = SimpleNamespace(
        storage=SimpleNamespace(step=0), load=load,
        reset_cost_collection=lambda: calls.append("clear_cost_prefixes"),
    )
    objective = {"constraint_method": "n-p3o", "critic_width": 56}
    timing = {"physics_dt_s": .002}
    runner.bind_checkpoint_metadata(objective, timing)
    path = tmp_path / "timed.pt"
    infos = dict(optimized_objective=objective, execution_timing=timing,
                 env_state={"common_step_counter": 48})
    cfg = None if full_load else {"actor": True, "critic": True}
    torch.save({"iter": 1, "infos": {**infos, "execution_timing": {"physics_dt_s": .00025}}}, path)
    with pytest.raises(ValueError, match="execution_timing differs"):
        runner.load(path, cfg)
    assert calls == [] and runner.env.unwrapped.common_step_counter == 0
    torch.save({"iter": 0, "infos": infos}, path)
    with pytest.raises(ValueError, match="checkpoint label"):
        runner.load(path, cfg)
    assert calls == []

    torch.save({"iter": 1, "infos": infos}, path)
    assert runner.load(path, cfg) == infos
    if full_load:
        assert calls == ["load", "reset", "clear_cost_prefixes"]
        assert runner.current_learning_iteration == 2
        assert runner.env.unwrapped.common_step_counter == 48
    else:
        assert calls == ["load"]
        assert runner.current_learning_iteration == runner.env.unwrapped.common_step_counter == 0
        with pytest.raises(ValueError, match="Inference checkpoint"):
            runner.learn(1)
