"""Bounded technical qualification on the production reward037 recipe.
One actor/reward/cost optimizer step per method; no full training campaign or
scientific evaluation. CPU/GPU execution must be explicitly requested.
"""
import argparse
from copy import deepcopy
from dataclasses import asdict
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path

WORLDS, STEPS = 32, 24
CONTACT_ACTOR_SHA = "8a3a51ad66edbd0dee718bfb486b1e99172d8b1c368c2949257bc897a2633ce8"
def _write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")

def _same(left, right):
    import torch
    if torch.is_tensor(left):
        assert torch.is_tensor(right) and left.dtype == right.dtype
        assert torch.equal(left.detach().cpu(), right.detach().cpu())
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _same(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert type(left) is type(right) and len(left) == len(right)
        for a, b in zip(left, right):
            _same(a, b)
    else:
        assert left == right

def _steps(optimizer):
    return [int(state["step"].item()) for state in optimizer.state.values() if "step" in state]

def _contact_replay(runner, env, wrapped, actor_path, bank_dir):
    import torch
    from scripts.z1_event_critic036_eval import BANK, BANK_ADAPTER_SHA, BANK_SHA, EVALUATION_SEED
    from scripts.z1_thirty_evaluation023.qualified import load_pinned
    from src.tasks.hammer.rl.cmdp import COST_KEY, SEVERITY_KEY, validate_model_state

    assert hashlib.sha256(actor_path.read_bytes()).hexdigest() == CONTACT_ACTOR_SHA
    payload = torch.load(actor_path, weights_only=False, map_location=env.device)
    assert payload["iter"] == 99 and payload["infos"]["env_state"]["common_step_counter"] == 2400
    alg = runner.alg
    actor_state = payload["actor_state_dict"]
    validate_model_state(alg._raw_actor, actor_state, True)
    alg._raw_actor.load_state_dict(actor_state, strict=True)
    alg.eval_mode()
    bank = load_pinned(bank_dir / "reset_bank.py", BANK_ADAPTER_SHA, "cmdp_contact_reset_bank")
    bank_path = bank_dir / BANK.name
    hook = env.metrics_manager.cfg["cat_soft"].func
    tracker, accumulator = hook._substep_tracker(env), env._hammer_substep_impulse
    caps = hook._imp_limit.flatten()
    collect = hook._cmdp_collect
    frames = []

    def checked_collect():
        speed, load = tracker.peak_qv_joint, accumulator.impulse
        expected = torch.stack(((speed > 3.1415).any(1), (load > caps).any(1)), -1)
        severity = torch.stack(((speed - 3.1415).clamp_min(0).amax(1),
                                (load - caps).clamp_min(0).amax(1)), -1)
        collect()
        assert torch.equal(env.extras[COST_KEY].bool(), expected)
        torch.testing.assert_close(env.extras[SEVERITY_KEY], severity)
        frames.append(dict(costs=expected.cpu(), excess=severity.cpu(), impulse=load.cpu().clone(),
                           done=(env.reset_terminated | env.reset_time_outs).cpu().clone(),
                           native_contact_done=(env.termination_manager.get_term("nail_driven")
                                                & env.reset_terminated & ~env.reset_time_outs).cpu().clone()))

    # Feed actual runner storage and return calculation with deterministic
    # actions. These transitions are deliberately never used for a PPO update.
    distribution = alg._raw_actor.distribution
    sample = distribution.sample
    distribution.sample = lambda: distribution.mean
    hook._cmdp_collect = checked_collect
    try:
        with torch.inference_mode():
            env.seed(EVALUATION_SEED)
            with bank.create_context(env, bank_path, BANK_SHA):
                obs, _ = wrapped.reset()
                reset = bank.verify_reset(env, obs, bank_path, BANK_SHA)
            for _ in range(2 * STEPS):
                obs, reward, done, extras = wrapped.step(alg.act(obs))
                alg.process_env_step(obs, reward, done, extras)
            alg.compute_returns(obs)
    finally:
        distribution.sample = sample
        hook._cmdp_collect = collect

    prefix = torch.zeros(WORLDS, 2, dtype=torch.float64)
    age = torch.zeros(WORLDS, dtype=torch.int64)
    completed = []
    first = torch.ones(WORLDS, dtype=torch.bool)
    positive_contact_completions = 0
    assert torch.equal(alg.costs.bool().cpu(), torch.stack([row["costs"] for row in frames]))
    torch.testing.assert_close(alg.severities.cpu(), torch.stack([row["excess"] for row in frames]))
    for row in frames:
        prefix += (alg.gamma ** age.double())[:, None] * row["costs"]
        done = row["done"]
        positive_contact_completions += int((first & done & row["native_contact_done"] & (prefix[:, 1] > 0)).sum())
        first &= ~done
        completed.extend(prefix[done].clone())
        prefix[done] = 0
        age += 1
        age[done] = 0
    if completed:
        torch.testing.assert_close(alg.completed_costs.cpu(), torch.stack(completed).float())
    else:
        assert not alg.completed_costs.numel()
    before = alg.multipliers.clone()
    alg.dual.update(alg.completed_costs)
    if completed:
        positive = alg.completed_costs.sum(0) > 0
        assert torch.equal(alg.multipliers > before, positive)
        assert torch.equal(alg.multipliers[~positive], before[~positive])
    assert not alg.optimizer.state and not alg.cost_optimizer.state
    return dict(actor_sha256=CONTACT_ACTOR_SHA, reset_bank=reset, caps=caps.cpu().tolist(),
                cost_counts=torch.stack([row["costs"] for row in frames]).sum((0, 1)).tolist(),
                native_contact_completions_with_positive_impulse=positive_contact_completions,
                completed_costs=alg.completed_costs.tolist(), multipliers_before=before.tolist(),
                multipliers_after=alg.multipliers.tolist(), dual_optimizer_steps=_steps(alg.dual.optimizer),
                frames=[{k: v.tolist() for k, v in row.items()} for row in frames],
                steps=len(frames), ppo_updates=0)


def _method(method, device, directory, *, timeout_probe=False, contact_fixture=None):
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_runner_cls
    from mjlab.utils.torch import configure_torch_backends
    from scripts.z1_cmdp import build_config
    from scripts.z1_credit_critic_training import tensor_state_digest
    from scripts.z1_reward_training037 import _pilot, cell_for_index
    from src.tasks.hammer.rl.cmdp import COST_KEY, DualMultipliers, binary_costs
    from src.tasks.hammer.rl.impact_speed_wrapper import (
        configure_impact_speed_controller, configure_impact_speed_experiment,
        install_impact_speed_controller, wrap_impact_speed_env,
    )
    index, task, cfg = build_config(method, 0)
    cfg.env.scene.num_envs = WORLDS
    cfg.agent.algorithm.num_learning_epochs = cfg.agent.algorithm.num_mini_batches = 1
    iterations = 2 if timeout_probe else 1
    total_steps = iterations * STEPS
    cfg.agent.max_iterations = iterations
    if cfg.enable_nan_guard: cfg.env.sim.nan_guard.enabled = True
    assert cfg.agent.num_steps_per_env == STEPS
    if contact_fixture:
        cfg.agent.num_steps_per_env = 2 * STEPS
    configure_torch_backends()
    configure_impact_speed_experiment(cfg.env, bounds=cfg.speed_bounds, cost=cfg.speed_cost, mode=cfg.speed_mode)
    configure_impact_speed_controller(cfg.env, sampled_pd500=cfg.sampled_pd500, gain_mode=cfg.sampled_pd500_gain_mode)
    env = ManagerBasedRlEnv(cfg.env, device=device)
    try:
        install_impact_speed_controller(env, sampled_pd500=cfg.sampled_pd500, gain_mode=cfg.sampled_pd500_gain_mode)
        wrapped = wrap_impact_speed_env(env, clip_actions=cfg.agent.clip_actions)
        runner = load_runner_cls(task)(wrapped, asdict(cfg.agent), log_dir=None, device=device)
        if contact_fixture:
            result = _contact_replay(runner, env, wrapped, *contact_fixture)
            _write(directory / "contact-replay.json", result)
            assert result["native_contact_completions_with_positive_impulse"] > 0, "fixture did not exercise native impulse-positive completion"
            assert result["multipliers_after"][1] > result["multipliers_before"][1]
            assert result["dual_optimizer_steps"] == [1]
            return
        alg = runner.alg
        initialization, initial_std = _pilot._initialize(runner, cell_for_index(index))
        models = {"actor": alg._raw_actor, "reward_critic": alg._raw_critic,
                  "cost_velocity": alg.cost_critics[0], "cost_impulse": alg.cost_critics[1]}
        hashes = lambda: {name: tensor_state_digest(dict(model.named_parameters())) for name, model in models.items()}
        before = hashes()
        assert not alg.optimizer.state and not alg.cost_optimizer.state and not alg.dual.optimizer.state
        hook = env.metrics_manager.cfg["cat_soft"].func
        tracker, accumulator = hook._substep_tracker(env), env._hammer_substep_impulse
        caps = hook._imp_limit.flatten()
        # Arithmetic fixture on the requested device; it never writes physical state.
        peak, impulse = torch.zeros(4, 6, device=device), torch.zeros(4, 6, device=device)
        peak[[0, 2], 0], impulse[[1, 2], 0] = 3.2415, caps[0] * 1.1
        peak[3], impulse[3] = 3.1415, caps
        assert binary_costs(peak, impulse, caps)[0].tolist() == [[1., 0.], [0., 1.], [1., 1.], [0., 0.]]
        # Native short rollouts may complete no episodes. Exercise each Adam
        # coordinate on-device without changing the live learner or physics.
        for channel in (0, 1):
            probe = DualMultipliers(device)
            initial = probe.multipliers.clone()
            costs = torch.zeros(1, 2, device=device)
            costs[0, channel] = 1
            probe.update(costs)
            assert probe.multipliers[channel] > initial[channel]
            assert probe.multipliers[1 - channel] == initial[1 - channel]
        frames, metrics = [], []
        episode_frames = []
        collect, update = hook._cmdp_collect, alg.update
        def checked_collect():
            assert len(frames) < total_steps and env.common_step_counter <= total_steps
            speed, load = tracker.peak_qv_joint, accumulator.impulse
            expected = torch.stack(((speed > 3.1415).any(1), (load > caps).any(1)), -1)
            collect()
            assert torch.equal(env.extras[COST_KEY].bool(), expected)
            if timeout_probe:
                done = env.reset_terminated | env.reset_time_outs
                episode_frames.append((expected.cpu().clone(), done.cpu().clone()))
            frames.append({"counts": expected.sum(0).cpu().tolist(), "peak": speed.amax(0).cpu().tolist(),
                           "impulse": load.amax(0).cpu().tolist(),
                           "native_terminated": int(env.reset_terminated.sum().item()),
                           "native_timeouts": int(env.reset_time_outs.sum().item())})
        def checked_update():
            assert len(metrics) < iterations and len(frames) == (len(metrics) + 1) * STEPS
            dual_before = alg.multipliers.clone()
            if timeout_probe:
                if not metrics:
                    assert not alg.completed_costs.numel() and not alg.dual.optimizer.state
                    assert alg.episodes.prefix[:, 0].sum() > 0
                else:
                    history, done = zip(*episode_frames)
                    assert not torch.stack(done[:-1]).any() and done[-1].all()
                    weights = alg.gamma ** torch.arange(total_steps, dtype=torch.float64)
                    expected = (torch.stack(history) * weights[:, None, None]).sum(0)
                    torch.testing.assert_close(alg.completed_costs.cpu(), expected.float())
                    assert expected[:, 0].sum() > 0
                    assert frames[-1]["native_timeouts"] == WORLDS
            result = update()
            if timeout_probe:
                if not metrics:
                    assert torch.equal(alg.multipliers, dual_before)
                else:
                    increased = expected.sum(0).to(device=device) > 0
                    assert torch.equal(alg.multipliers > dual_before, increased)
                    assert torch.equal(alg.multipliers[~increased], dual_before[~increased])
            metrics.append(result)
            return result
        physical_step = wrapped.step
        def bounded_step(actions):
            assert len(frames) < total_steps  # Reject excess work before any integration.
            if timeout_probe and len(frames) == total_steps - 1:
                # Only advance the timeout clock; use the native final transition,
                # termination manager, cost snapshot and autoreset.
                env.episode_length_buf.fill_(env.max_episode_length - 1)
            return physical_step(actions)
        wrapped.step = bounded_step
        hook._cmdp_collect, alg.update = checked_collect, checked_update
        runner.learn(iterations, init_at_random_ep_len=not timeout_probe)
        assert len(frames) == total_steps and len(metrics) == iterations and env.common_step_counter == total_steps
        assert runner.current_learning_iteration == iterations - 1 and alg.storage.step == 0
        json.dumps(metrics, allow_nan=False)
        after = hashes()
        assert all(before[name] != after[name] for name in models)
        optimizer_steps = {"actor_reward": _steps(alg.optimizer), "cost": _steps(alg.cost_optimizer),
                           "dual": _steps(alg.dual.optimizer)}
        assert optimizer_steps["actor_reward"] and set(optimizer_steps["actor_reward"]) == {iterations}
        assert optimizer_steps["cost"] and set(optimizer_steps["cost"]) == {iterations}
        dual_expected = int(method == "ppo-lagrangian" and metrics[-1]["cmdp_completed_episodes"] > 0)
        assert optimizer_steps["dual"] == ([1] if dual_expected else [])
        checkpoint = directory / f"model_{iterations - 1}.pt"
        runner.save(str(checkpoint))
        payload = torch.load(checkpoint, weights_only=False, map_location=device)
        saved = deepcopy({key: payload[key] for key in alg.save()})
        with torch.inference_mode():
            for model in models.values():
                for parameter in model.parameters():
                    parameter.zero_()
            alg.dual.raw.zero_()
            hook._imp_cmax.zero_()
            hook._imp_seeded.zero_()
            for value in hook._cat.running_maxes.values():
                value.zero_()
        for optimizer in (alg.optimizer, alg.cost_optimizer, alg.dual.optimizer):
            optimizer.state.clear()
        runner.load(str(checkpoint), strict=True, map_location=device)
        _same(saved, alg.save())
        assert runner.current_learning_iteration == iterations and env.common_step_counter == total_steps
        assert alg.storage.step == 0 and alg.transition.observations is None
        assert env.episode_length_buf.count_nonzero() == tracker.peak_qv_joint.count_nonzero() == accumulator.impulse.count_nonzero() == 0
        assert alg.episodes.prefix.count_nonzero() == 0 and torch.all(alg.episodes.discount == 1)
        from scripts.z1_event_critic036_eval import _selected_configuration
        record = dict(training_cell={"index": index}, schema="technical_configuration_only", task=task,
                      impact_speed_contract=payload["infos"]["impact_speed_contract"])
        _, selected_agent = _selected_configuration(record, study="reward037")(task)
        assert selected_agent.algorithm.cmdp_method == method
        runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=device)
        try:
            runner.learn(1)
        except ValueError as error:
            assert "actor-only" in str(error)
        else:
            raise AssertionError("actor-only learning was not blocked")
        assert len(frames) == total_steps and env.common_step_counter == total_steps
        hook._cmdp_collect, alg.update = collect, update
        summary = {"frames": frames, "cost_totals": [sum(row["counts"][i] for row in frames) for i in range(2)],
                   "world_steps": WORLDS * total_steps, "measurement": "pre_autoreset_authoritative_signals"}
        _write(directory / "physical-summary.json", summary)
        return dict(method=method, status="PASS", task=task, initialization=initialization, initial_std=initial_std,
                    before_trainable_sha256=before, after_trainable_sha256=after, optimizer_steps=optimizer_steps,
                    metrics=metrics[-1], rollout_metrics=metrics, native_timeout_clock_probe=timeout_probe,
                    discounted_prefix_oracle=timeout_probe, contract=payload["hammer_cmdp"]["contract"], checkpoint=str(checkpoint),
                    checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                    strict_reload=True, fresh_native_reset=True, evaluator_configuration_only=True,
                    actor_only_learning_blocked=True, binary_fixture=True, independent_device_dual_fixtures=True,
                    paired_scientific_identity_claim=False)
    finally:
        env.close()

def qualify(device, output, *, timeout_probe=False):
    versions = {name: importlib.metadata.version(name) for name in
                ("rsl-rl-lib", "mjlab", "mujoco", "mujoco-warp", "torch", "tensordict")}
    if versions["rsl-rl-lib"] != "5.2.0":
        raise RuntimeError("qualification requires pinned RSL-RL 5.2.0")
    import torch
    if device == "cuda:0" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    output = Path(output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    dependencies = dict(versions=versions, device=device, cuda_runtime=torch.version.cuda,
                        gpu=torch.cuda.get_device_name(0) if device == "cuda:0" else None)
    _write(output / "dependency-info.json", dependencies)
    iterations = 2 if timeout_probe else 1
    receipt = dict(schema="z1_cmdp_technical_qualification_v1", status="RUNNING", device=device, methods=[],
                   worlds=WORLDS, real_policy_steps_per_method=iterations * STEPS, learning_iterations_per_method=iterations,
                   learning_epochs=1, minibatches=1, scientific_evaluation=False, full_policy_training=False)
    try:
        for method in (("ppo-lagrangian",) if timeout_probe else ("cat", "ppo-lagrangian")):
            directory = output / method
            directory.mkdir()
            receipt["methods"].append(_method(method, device, directory, timeout_probe=timeout_probe))
            gc.collect()
        receipt["status"] = "PASS"
    except Exception as error:
        receipt.update(status="FAIL", error=repr(error))
        raise
    finally:
        _write(output / "result.json", receipt)
    return receipt
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native-timeout-probe", action="store_true",
                        help="PPO-Lag only, two rollouts; advance the clock before the final native step")
    parser.add_argument("--contact-actor", type=Path)
    parser.add_argument("--bank-dir", type=Path)
    args = parser.parse_args(argv)
    if args.contact_actor or args.bank_dir:
        if not (args.contact_actor and args.bank_dir) or args.native_timeout_probe:
            parser.error("contact replay requires both fixture paths and a separate invocation")
        args.output.mkdir(parents=True, exist_ok=False)
        _method("ppo-lagrangian", args.device, args.output, contact_fixture=(args.contact_actor, args.bank_dir))
        return
    qualify(args.device, args.output, timeout_probe=args.native_timeout_probe)

if __name__ == "__main__":
    main()
