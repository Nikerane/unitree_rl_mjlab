"""Contract/boundary tests for the standalone frozen-policy diagnostic."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def module():
    path = Path(__file__).parents[1] / "scripts/z1_followthrough_diagnostic.py"
    assert path.exists(), "the frozen-policy diagnostic runner is not implemented"
    spec = importlib.util.spec_from_file_location("followthrough_diagnostic", path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def objective_env():
    hook = SimpleNamespace(
        _cat=SimpleNamespace(
            raw_constraints={"joint_velocity_excess": torch.zeros(2, 6),
                             "joint_impulse_excess": torch.zeros(2, 6)},
            probs={"joint_velocity_excess": torch.zeros(2, 6),
                   "joint_impulse_excess": torch.zeros(2, 6)},
            running_maxes={"joint_velocity_excess": torch.ones(1, 6)},
        ),
        _imp_cmax=torch.ones(1, 6), _imp_seeded=torch.zeros(1, 6, dtype=torch.bool),
    )
    return SimpleNamespace(
        num_envs=2, device="cpu", step_dt=.02,
        extras={"cat_delta": torch.tensor([.5, .25]), "cat_r_pos": torch.tensor([0., 2.])},
        reward_manager=SimpleNamespace(
            _reward_buf=torch.tensor([-.3, 1.8]),
            _step_reward=torch.tensor([[0., -15.], [100., -10.]]),
            active_terms=["positive", "penalty"],
        ),
        metrics_manager=SimpleNamespace(active_terms=["cat_soft"],
                                        _term_cfgs=[SimpleNamespace(func=hook)]),
        reset_buf=torch.tensor([True, False]), reset_time_outs=torch.tensor([False, False]),
        reset_terminated=torch.tensor([True, False]), episode_length_buf=torch.tensor([8, 8]),
        _hammer_first_strike=SimpleNamespace(started=torch.tensor([True, True])),
    )


def test_terminal_dose_and_timeout_bootstrap_exposure_are_distinct():
    trace = module().PolicyObjectiveTrace(objective_env(), gamma=.99)
    trace.record()
    values = trace.tensors()
    assert values["cat_shaped_reward"][0].tolist() == pytest.approx([-.3, 1.3])
    assert values["continuation"][0].tolist() == pytest.approx([0., .75])
    assert values["discounted_continuation"][0].tolist() == pytest.approx([0., .7425])
    assert values["positive_reward_removed"][0].tolist() == pytest.approx([0., .5])
    assert values["timeout_bootstrap_coefficient"][0].tolist() == [0., 0.]
    trace.env.reset_buf[:] = True
    trace.env.reset_time_outs[:] = True
    trace.env.reset_terminated[:] = False
    trace.record()
    values = trace.tensors()
    assert values["timeout_bootstrap_coefficient"][1].tolist() == pytest.approx([0., .7425])
    assert values["continuation"][1].tolist() == [0., 0.]


def test_first_episode_mask_keeps_terminal_sample_and_excludes_reset_stream():
    trace = module().PolicyObjectiveTrace(objective_env(), gamma=.99)
    trace.record()
    trace.env.reward_manager._reward_buf.fill_(900.)
    trace.env.reset_buf[:] = False
    trace.record()
    values = trace.tensors()
    assert values["valid"].tolist() == [[True, True], [False, True]]
    assert values["environment_reward"][0].tolist() == pytest.approx([-.3, 1.8])
    assert values["environment_reward"][1].tolist() == [0., 900.]
    assert values["done"].tolist() == [[True, False], [False, False]]


def test_objective_observer_reads_without_advancing_or_aliasing_ema():
    env = objective_env()
    trace = module().PolicyObjectiveTrace(env, gamma=.99)
    rng = torch.get_rng_state().clone()
    trace.record()
    hook = env.metrics_manager._term_cfgs[0].func
    assert torch.equal(torch.get_rng_state(), rng)
    assert hook._cat.running_maxes["joint_velocity_excess"].tolist() == [[1.] * 6]
    hook._cat.running_maxes["joint_velocity_excess"].fill_(99.)
    assert trace.tensors()["velocity_ema"][0].tolist() == [1.] * 6


def test_objective_rejects_missing_ema_and_nonfinite_reward():
    env = objective_env()
    trace = module().PolicyObjectiveTrace(env, gamma=.99)
    env.reward_manager._reward_buf[0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        trace.record()
    env.reward_manager._reward_buf[0] = 0.
    env.metrics_manager._term_cfgs[0].func._cat.running_maxes.clear()
    with pytest.raises(ValueError, match="velocity.*EMA"):
        trace.record()


def test_diagnostic_deadline_cannot_outlive_either_shared_allocation_budget():
    diagnostic = module()
    record = {"diagnostic_first_allocation_epoch": 2000., "prelaunch_first_allocation_epoch": 1000.}
    assert diagnostic.deadline_from_record(record, now=2100.) == 5600.
    record["prelaunch_first_allocation_epoch"] = -2000.
    assert diagnostic.deadline_from_record(record, now=2100.) == 5200.
    with pytest.raises(TimeoutError):
        diagnostic.deadline_from_record(record, now=5200.)
    with pytest.raises(ValueError, match="future"):
        diagnostic.deadline_from_record(record, now=100.)


def test_inventory_rejects_modified_frozen_source_and_asset_bytes(tmp_path):
    diagnostic = module()
    root = tmp_path / "source"
    (root / "scripts").mkdir(parents=True)
    asset = tmp_path / "safe_impact_manipulation/hammer_z1_env/assets/hammer.xml"
    asset.parent.mkdir(parents=True)
    asset.write_text("asset")
    source = root / "scripts/evaluate_impact_speed.py"
    source.write_text("original")
    files = {"scripts/evaluate_impact_speed.py": diagnostic.file_sha(source),
             "../safe_impact_manipulation/hammer_z1_env/assets/hammer.xml": diagnostic.file_sha(asset)}
    identity = {"files": files, "sha256": diagnostic.json_sha(files)}
    diagnostic.verify_inventory(root, identity)
    asset.write_text("changed")
    with pytest.raises(ValueError, match="hammer.xml"):
        diagnostic.verify_inventory(root, identity)


def test_inventory_rejects_unbound_executable_source(tmp_path):
    diagnostic = module()
    root = tmp_path / "source"
    (root / "scripts").mkdir(parents=True)
    source = root / "scripts/evaluate_impact_speed.py"
    source.write_text("original")
    files = {"scripts/evaluate_impact_speed.py": diagnostic.file_sha(source)}
    (root / "scripts/extra.py").write_text("unbound")
    with pytest.raises(ValueError, match="unbound"):
        diagnostic.verify_inventory(root, {"files": files, "sha256": diagnostic.json_sha(files)})


def test_original_cohort_drift_is_not_dismissed_as_execution_variation():
    diagnostic = module()
    original = {"conditions": [{"contract": {"safety": 1}, "reset_hashes": ["a", "b"],
        "first_episode_route_signs": [-1, 1], "first_action_hash": "action",
        "torch_post_reset_rng_hash": "rng", "cuda_post_reset_rng_hash": "cuda",
        "observation_physical_prefix_hash": "obs", "reset_identity": {"physical_reset_hashes": ["a", "b"]}}]}
    fresh = json.loads(json.dumps(original))
    diagnostic.validate_replay_identity(original, fresh)
    fresh["conditions"][0]["reset_hashes"][0] = "different"
    with pytest.raises(ValueError, match="reset_hashes"):
        diagnostic.validate_replay_identity(original, fresh)


def test_compact_comparison_retains_near_limit_flips_and_ignores_reset_rows():
    diagnostic = module()
    def row(world, speed, episode=0):
        return dict(world=world, episode=episode, complete=True, reset_hash=str(world),
            route_sign=0, hit=True, measured_mps=1., measurement={"time_to_contact_s": .1},
            contact_safety_timing={"joint_velocity": {"peak_abs_rad_s": [0., speed, 0., 0., 0., 0.]},
                                   "joint_load": {"peak_nms": [0.] * 6}},
            joint_impulse_peak_nms=[0.] * 6)
    result = diagnostic.compare_first_attempts(
        [row(0, 3.14), row(1, 4.), row(0, 99., episode=1)],
        [row(0, 3.15), row(1, 4.1)], velocity_limit=3.1415, worlds=2)
    assert result["velocity_classification_flip_worlds"] == [0]
    assert result["left_velocity_failure_worlds"] == [1]
    assert result["right_velocity_failure_worlds"] == [0, 1]
    assert result["max_abs_joint_peak_difference_rad_s"] == pytest.approx(.1)
    assert result["interpretation"] == "execution_variation_requires_review"
    with pytest.raises(ValueError, match="complete"):
        diagnostic.compare_first_attempts([row(0, 3.)], [row(0, 3.)],
                                         velocity_limit=3.1415, worlds=2)


def test_neutrality_gate_uses_joint_specific_load_envelope_and_keeps_flips():
    diagnostic = module()
    report = dict(attempts=384, identity_matches=True, max_contact_time_difference_s=.00025,
                  max_contact_speed_difference_mps=.01,
                  max_abs_joint_peak_difference_rad_s=.031415,
                  max_joint_load_differences_nms=[0., 0., 0., 0., 0., .00017],
                  contact_outcome_flip_worlds=[], velocity_classification_flip_worlds=[55])
    result = diagnostic.neutrality_gate(report)
    assert not result["passed"]
    assert result["failed_checks"] == ["joint_load_envelope"]
    report["max_joint_load_differences_nms"][-1] = .00016
    assert diagnostic.neutrality_gate(report)["passed"]
    assert diagnostic.neutrality_gate(report)["velocity_classification_flip_worlds"] == [55]


def test_observer_context_records_after_metrics_before_reset_and_restores_on_error(tmp_path):
    from scripts import evaluate_impact_speed as evaluator, contact_trace
    diagnostic = module()
    env = objective_env()
    def compute():
        env.reward_manager._reward_buf[0] = -1.
        return "original metrics returned"
    env.metrics_manager.compute = compute
    original_snapshot = evaluator.PreResetSnapshot
    original_safety = contact_trace.ContactSafetySummary
    with pytest.raises(RuntimeError, match="after step"):
        with diagnostic.diagnostic_observers(evaluator, contact_trace, tmp_path,
                                             gamma=.99) as captures:
            with evaluator.PreResetSnapshot(env, reader=lambda env: {}) as capture:
                assert env.metrics_manager.compute() == "original metrics returned"
                env.reward_manager._reward_buf.zero_()
                assert captures["objective"].tensors()["environment_reward"][0, 0] == -1.
                raise RuntimeError("after step")
    assert evaluator.PreResetSnapshot is original_snapshot
    assert contact_trace.ContactSafetySummary is original_safety
    assert env.metrics_manager.compute is compute
    assert (tmp_path / "policy-objective.pt").exists()


def test_original_final_summary_builds_exact_evaluator_flags(tmp_path):
    diagnostic = module()
    reference = dict(task="original-N", seed=20261012, conditions=[dict(
        balanced_routes=True, measurement={"protocol": "common-window"},
        contract={"speed_bounds_mps": [1., 1.5], "speed_cost": {"coefficient": .8493676}})])
    args = SimpleNamespace(checkpoint=tmp_path / "model.pt", device="cuda:0")
    command = diagnostic.evaluator_arguments(args, reference, tmp_path / "off")
    assert command[command.index("--num-envs") + 1] == "384"
    assert command[command.index("--seed") + 1] == "20261012"
    assert "--balanced-routes" in command
    assert "--contact-safety-summary" in command
    assert "--trace-contact" not in command
    assert "--post-terminal-shadow" not in command


def test_bounded_process_preserves_partial_output_and_stops_at_deadline(tmp_path):
    import sys
    import time
    diagnostic = module()
    target = tmp_path / "partial.txt"
    code = "from pathlib import Path; import time; Path(%r).write_text('partial'); time.sleep(3)" % str(target)
    start = time.time()
    with pytest.raises(TimeoutError):
        diagnostic.run_bounded([sys.executable, "-c", code], deadline=start + .3,
                               log_path=tmp_path / "child.log")
    assert target.read_text() == "partial"
    assert time.time() - start < 2.


def test_fixed_historical_reference_rejects_wrong_checkpoint_and_cohort(tmp_path):
    diagnostic = module()
    copied = tmp_path / "runs/N-seed31"
    (copied / "eval-1000").mkdir(parents=True)
    manifest = {"variant": "N", "seed": 31, "iterations": 1000, "source_identity": {
        "sha256": "5ea0af2a495ba35e02d38d76be1fe901a64f86f6094855444c7882ff7e468d35"}}
    reference = {"checkpoint_sha256": "d5e8032a0a45df6cdbe9707015c865c54d2ad5aa6b3f756fd051128080ee95aa",
        "seed": 20261012, "mode": "policy", "conditions": [{
            "reset_hashes": [str(i) for i in range(384)], "balanced_routes": True,
            "first_episode_route_signs": [-1, 0, 1] * 128,
            "contract": {"safety": {"cat_soft": {"limit": 3.1415,
                "imp_limit": [.369, .246, .738, .369, .246, .0164], "max_p": .5, "imp_max_p": .2}}}}]}
    (copied / "manifest.json").write_text(json.dumps(manifest))
    (copied / "eval-1000/summary.json").write_text(json.dumps(reference))
    args = SimpleNamespace(reference_root=tmp_path, policy_seed=31)
    reference, identity = diagnostic.reference_contract(args)
    assert identity["sha256"] == "5ea0af2a495ba35e02d38d76be1fe901a64f86f6094855444c7882ff7e468d35"
    assert len(reference["conditions"][0]["reset_hashes"]) == 384
    reference["seed"] = 123
    (copied / "eval-1000/summary.json").write_text(json.dumps(reference))
    with pytest.raises(ValueError, match="original.*cohort"):
        diagnostic.reference_contract(args)


def test_broad_separation_cannot_pass_with_precontact_failures():
    diagnostic = module()
    rows = []
    for world in range(384):
        rows.append(dict(world=world, episode=0, complete=True, contact_safety_timing={
            "joint_velocity": {"peak_abs_rad_s": [0., 0., 0., 4., 0., 0.],
                               "relative_to_accepted_contact_s": [None, None, None, -.001, None, None]}}))
    assert not diagnostic.broad_separation_gate(rows, policy_seed=30)["passed"]
    for row in rows:
        row["contact_safety_timing"]["joint_velocity"]["relative_to_accepted_contact_s"][3] = .02
    assert diagnostic.broad_separation_gate(rows, policy_seed=30)["passed"]
    assert not diagnostic.broad_separation_gate(rows, policy_seed=31)["passed"]


def test_telemetry_requires_inclusive_terminal_transition_and_physics_alignment():
    diagnostic = module()
    policy = {"valid": torch.tensor([[True, True], [False, True]]),
              "done": torch.tensor([[True, False], [False, True]]),
              "cat_delta": torch.tensor([[.5, 0.], [0., .5]]),
              "r_pos": torch.tensor([[0., 1.], [0., 0.]]),
              "terminated": torch.tensor([[True, False], [False, True]])}
    physics = {"valid": torch.tensor([[True, True]] * 80 + [[False, True]] * 80)}
    rows = [dict(world=0, episode=0, complete=True, steps=1),
            dict(world=1, episode=0, complete=True, steps=2)]
    report = diagnostic.validate_telemetry(policy, physics, rows, worlds=2)
    assert report["terminal_delta_active_zero_positive_worlds"] == [0, 1]
    physics["valid"][79, 0] = False
    with pytest.raises(ValueError, match="physics"):
        diagnostic.validate_telemetry(policy, physics, rows, worlds=2)


def bound_input_fixture(tmp_path):
    import hashlib
    args = SimpleNamespace(reference_root=tmp_path / "reference", policy_seed=31,
                           runtime_lock=tmp_path / "runtime.json", budget_record=tmp_path / "budget.json")
    base = args.reference_root / "runs/N-seed31"
    (base / "eval-1000").mkdir(parents=True)
    runtime = {"packages": {"torch": "original"}}
    clock = {"diagnostic_first_allocation_epoch": 100., "prelaunch_first_allocation_epoch": 100.}
    summary = {"original": "summary"}
    inputs = {"runtime_lock": (args.runtime_lock, runtime),
              "budget_record": (args.budget_record, clock),
              "reference_manifest": (base / "manifest.json", {"source_identity": {"sha256": "original-source"}}),
              "reference_summary": (base / "eval-1000/summary.json", summary),
              "reference_episodes": (base / "eval-1000/episodes.jsonl", {"original": "episode"})}
    for path, value in inputs.values():
        path.write_text(json.dumps(value))
    manifest = {"runtime_lock": runtime, "budget_record": clock, "source_identity_sha256": "original-source",
                "original_summary_sha256": hashlib.sha256(json.dumps(summary, sort_keys=True,
                    separators=(",", ":")).encode()).hexdigest(),
                "input_sha256": {key: hashlib.sha256(path.read_bytes()).hexdigest()
                                 for key, (path, _) in inputs.items()}}
    manifest["runtime_lock_sha256"] = manifest["input_sha256"]["runtime_lock"]
    return args, manifest, inputs


@pytest.mark.parametrize("changed", ["runtime_lock", "budget_record", "reference_manifest",
                                     "reference_summary", "reference_episodes"])
def test_worker_rejects_each_input_changed_since_manifest_freeze(tmp_path, changed):
    diagnostic = module()
    args, manifest, inputs = bound_input_fixture(tmp_path)
    diagnostic.verify_bound_inputs(args, manifest)
    inputs[changed][0].write_text(json.dumps({"changed": True}))
    with pytest.raises(ValueError, match=changed):
        diagnostic.verify_bound_inputs(args, manifest)


def test_worker_rejects_lock_content_disagreeing_with_frozen_manifest_even_with_matching_hash(tmp_path):
    diagnostic = module()
    args, manifest, _ = bound_input_fixture(tmp_path)
    manifest["runtime_lock"] = {"packages": {"torch": "replacement"}}
    with pytest.raises(ValueError, match="runtime.*content"):
        diagnostic.verify_bound_inputs(args, manifest)


@pytest.mark.parametrize("changed", ["runtime_lock", "budget_record"])
def test_worker_entry_rejects_tampering_before_environment_import(tmp_path, changed):
    diagnostic = module()
    args, manifest, inputs = bound_input_fixture(tmp_path)
    args.output = tmp_path / "output"
    args.output.mkdir()
    diagnostic.write_json(args.output / "manifest.json", manifest)
    args.manifest_sha256 = diagnostic.file_sha(args.output / "manifest.json")
    inputs[changed][0].write_text(json.dumps({"changed": True}))
    with pytest.raises(ValueError, match=changed):
        diagnostic.worker(args)


def test_worker_entry_rejects_replaced_manifest_even_if_its_inputs_are_self_consistent(tmp_path):
    diagnostic = module()
    args, manifest, _ = bound_input_fixture(tmp_path)
    args.output = tmp_path / "output"
    args.output.mkdir()
    diagnostic.write_json(args.output / "manifest.json", manifest)
    args.manifest_sha256 = "previous-parent-manifest"
    with pytest.raises(ValueError, match="parent.*frozen"):
        diagnostic.worker(args)


def test_final_comparison_rejects_runtime_change_between_execution_contracts(tmp_path):
    diagnostic = module()
    _, manifest, _ = bound_input_fixture(tmp_path)
    manifest.update(checkpoint_sha256="checkpoint", diagnostic_source_sha256="observer",
                    deadline_epoch=3700., device="cuda:0")
    def contract(mode):
        return {"mode": mode, "runtime": manifest["runtime_lock"], "manifest_sha256": "manifest",
                **{key: manifest[key] for key in ("source_identity_sha256", "checkpoint_sha256",
                   "diagnostic_source_sha256", "runtime_lock_sha256", "input_sha256", "deadline_epoch", "device")},
                "learning_updates": 0, "critic_loaded": False, "original_cohort_verified": True,
                "contract_and_source_verified_before_after": True, "gamma": .99}
    baseline, observed = contract("baseline"), contract("observed")
    diagnostic.validate_execution_contracts(manifest, baseline, observed, manifest_sha="manifest")
    observed["runtime"] = {"packages": {"torch": "replacement"}}
    with pytest.raises(ValueError, match="observed.*runtime"):
        diagnostic.validate_execution_contracts(manifest, baseline, observed, manifest_sha="manifest")


def process_running(pid):
    import subprocess
    state = subprocess.run(["ps", "-p", str(pid), "-o", "stat="], capture_output=True, text=True).stdout.strip()
    return bool(state and not state.startswith("Z"))


def wait_for_file(path, *, timeout=10.):
    import time
    end = time.time() + timeout
    while time.time() < end:
        if path.exists():
            return
        time.sleep(.02)
    raise AssertionError(f"process did not create {path}")


def descendant_program(tmp_path, *, exit_leader):
    import sys
    ready = tmp_path / "descendant.pid"
    group = tmp_path / "group.pid"
    descendant = "from pathlib import Path; import os,time; Path(%r).write_text(str(os.getpid())); time.sleep(30)" % str(ready)
    leader = ("from pathlib import Path; import os,subprocess,time; Path(%r).write_text(str(os.getpid())); "
              "subprocess.Popen(%r);\nwhile not Path(%r).exists(): time.sleep(.01)\n%s" %
              (str(group), [sys.executable, "-c", descendant], str(ready),
               "" if exit_leader else "time.sleep(30)"))
    return [sys.executable, "-c", leader], ready, group


def clean_test_group(group):
    import os
    import signal
    if group.exists():
        try:
            os.killpg(int(group.read_text()), signal.SIGKILL)
        except ProcessLookupError:
            pass


def assert_process_stopped(pid):
    import time
    deadline = time.time() + 2.
    while process_running(pid) and time.time() < deadline:
        time.sleep(.02)
    assert not process_running(pid), "descendant escaped the diagnostic watchdog"


def test_watchdog_cleans_descendant_when_group_leader_already_exited(tmp_path):
    import signal
    import time
    command, ready, group = descendant_program(tmp_path, exit_leader=True)
    original_handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        module().run_bounded(command, deadline=time.time() + 5., log_path=tmp_path / "leader.log")
        wait_for_file(ready)
        assert_process_stopped(int(ready.read_text()))
        assert {sig: signal.getsignal(sig) for sig in original_handlers} == original_handlers
    finally:
        clean_test_group(group)


@pytest.mark.parametrize("signum", [15, 2])
def test_watchdog_parent_signal_cleans_separate_session_worker_and_descendant(tmp_path, signum):
    import os
    import subprocess
    import sys
    command, ready, group = descendant_program(tmp_path, exit_leader=False)
    script = Path(__file__).parents[1] / "scripts/z1_followthrough_diagnostic.py"
    parent_code = ("import importlib.util,time; spec=importlib.util.spec_from_file_location('diagnostic',%r); "
                   "module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module); "
                   "module.run_bounded(%r,deadline=time.time()+30,log_path=%r)" %
                   (str(script), command, str(tmp_path / "worker.log")))
    parent = subprocess.Popen([sys.executable, "-c", parent_code], stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        wait_for_file(ready)
        os.kill(parent.pid, signum)
        parent.wait(timeout=5.)
        assert_process_stopped(int(group.read_text()))
        assert_process_stopped(int(ready.read_text()))
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait()
        clean_test_group(group)
