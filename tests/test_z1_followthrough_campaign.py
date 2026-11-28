"""Fail-closed launch and bounded-execution contracts for the followthrough screen."""

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import threading
import time

import pytest


def campaign_module():
    path = Path(__file__).parents[1] / "scripts/z1_followthrough_campaign.py"
    assert path.is_file(), "the versioned followthrough campaign runner is missing"
    spec = importlib.util.spec_from_file_location("followthrough_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_record(root, relative, value):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) if not isinstance(value, str) else value)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_matrix_is_twelve_matched_fresh_policies_and_rejects_extra_cells():
    m = campaign_module()
    rows = [m.run_spec(index) for index in range(12)]
    assert [(r["variant"], r["seed"]) for r in rows] == [
        (arm, seed) for seed in (40, 41, 42) for arm in ("C", "W", "S", "D")]
    assert all(r["iterations"] == 500 and r["worlds"] == 1024 and
               r["fresh_initialization"] and not r["reward_state_observed"] for r in rows)
    assert m.checkpoint_indices(500) == (0, 99, 249, 499)
    for index in (-1, 12, True):
        with pytest.raises(ValueError):
            m.run_spec(index)
    with pytest.raises(ValueError):
        m.run_spec(0, iterations=501)


def test_same_development_cohort_at_all_checkpoints_and_two_reserved_repeats():
    m = campaign_module()
    spec = {"task": "unique-arm-task"}
    for update in (100, 250, 500):
        command = m.evaluation_command(spec, "weights.pt", "out", update)
        assert command[command.index("--num-envs") + 1] == "96"
        assert command[command.index("--seed") + 1] == "20261011"
        assert command[command.index("--task") + 1] == "unique-arm-task"
    commands = [m.evaluation_command(spec, "weights.pt", "out", 500, final_repeat=i)
                for i in (1, 2)]
    assert commands[0] == commands[1]
    assert commands[0][commands[0].index("--num-envs") + 1] == "384"
    assert commands[0][commands[0].index("--seed") + 1] == "20261012"
    with pytest.raises(ValueError):
        m.evaluation_command(spec, "weights.pt", "out", 250, final_repeat=1)


def test_qualification_evaluation_passes_real_parser_as_full_balanced_policy_cohort(tmp_path):
    from scripts.evaluate_impact_speed import parse_args
    m = campaign_module()
    command = m.evaluation_command({"task": "qualification-task"}, tmp_path / "model_1.pt",
                                   tmp_path / "evaluation", 2, smoke=True)
    args = parse_args(command[2:])
    assert args.mode == "policy"
    assert args.num_envs == 24
    assert args.balanced_routes and args.contact_safety_summary
    assert args.measurement_protocol == "common-window"
    assert args.seed == 20261010
    training = m._cell_spec(0, "smoke")
    assert training["worlds"] == 32 and training["iterations"] == 2


def test_budget_accounts_for_every_evaluation_reload_skew_and_backup():
    m = campaign_module()
    budget = m.budget_estimate([10, 11, 12, 13], initialization_s_per_cell=100,
        reload_s_per_checkpoint=20, evaluation_96_s_per_cell=100,
        evaluation_384_repeat_seconds=(400, 420), backup_s=600)
    assert budget["training_seconds"] == 8125
    assert budget["evaluation_seconds"] == 1400
    assert budget["training_deadline_projection_seconds"] == 10950
    assert budget["wall_seconds"] == 13325
    assert budget["backup_seconds"] == 900
    assert budget["prior_wave_evaluation_seconds"] == 0
    assert budget["feasible"] is True
    slow = m.budget_estimate([20] * 4, initialization_s_per_cell=100,
        reload_s_per_checkpoint=20, evaluation_96_s_per_cell=100,
        evaluation_384_repeat_seconds=(400, 420), backup_s=900)
    assert slow["training_deadline_projection_seconds"] > 14400
    assert slow["feasible"] is False
    with pytest.raises(ValueError):
        m.budget_estimate([10] * 4, initialization_s_per_cell=0,
            reload_s_per_checkpoint=1, evaluation_96_s_per_cell=1,
            evaluation_384_repeat_seconds=(1,), backup_s=900)


@pytest.fixture
def qualified(tmp_path):
    m = campaign_module()
    root, backup = tmp_path / "campaign", tmp_path / "independent"
    root.mkdir()
    files = {"src/fixture.py": "source", "../safe_impact_manipulation/hammer_z1_env/assets/z1.xml": "asset"}
    source_files = {}
    for path, content in files.items():
        target = root / "source" / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
        source_files[path] = hashlib.sha256(target.read_bytes()).hexdigest()
    identity = {"sha256": "a" * 64, "files": source_files}
    common = {"source_identity": identity, "gate": "PASS"}
    records = {
        "PRETRAINING_GATES_PASS.json": {**common, "reward_phases": list("ABCDEFGHIJKLM"),
            "contact_sensor_passed": True, "reward_setup_passed": True, "scoped_tests_passed": True,
            "validator_profile_applicability": "frozen sampled PD500, N observations, four arm rewards",
            "logs": ["pretraining.log"]},
        "pretraining.log": "A-M, sensor, reward setup, scoped tests: passed",
        "startup/manifest.json": {**common, "reset_pose_hold_passed": True,
            "route_reset_identity_passed": True, "observer_neutrality_passed": True},
        "qualification-tests.xml": '<testsuite><testcase name="own_and_wrong_arm_reload"/></testsuite>',
        "runtime.json": {**common, "packages": {"torch": "2.11", "mjlab": "1.4"}},
        "seed-catalogue.json": {**common, "seeds": [40, 41, 42], "unused": True},
        "observation-review.json": {**common, "observation_contract_review_passed": True,
            "reward_state_observed": False, "partial_observability_limitation": "Escrow is absent from unchanged N observations."},
        "prelaunch-completion.json": {**common, "allocated_wall_seconds": 7000,
            "max_concurrent_gpus": 4, "clock_origin": "first_prelaunch_Slurm_allocation"},
    }
    for arm in ("C", "W", "S", "D"):
        checkpoint = f"smoke/{arm}/train/model_1.pt"
        records[checkpoint] = "smoke checkpoint"
        records[f"smoke/{arm}/completion.json"] = {
            **common, "variant": arm, "status": "smoke_pass", "worlds": 32, "iterations": 2,
            "checkpoints": [{"path": checkpoint, "checkpoint_sha256": hashlib.sha256(b"smoke checkpoint").hexdigest(),
                "strict_reload": {"strict_reload": "passed"}}], "wrong_arm_reload_rejected": True,
            "task": f"task-{arm}"}
        records[f"benchmark/{arm}/completion.json"] = {
            **common, "variant": arm, "status": "benchmark_pass", "worlds": 1024,
            "iterations": 5, "training_only_timings": [{"total_s": 10}] * 5,
            "initialization_and_save_seconds": 100, "reload_seconds": 20}
        for label, attempts, repeat, seconds in (("evaluation96", 96, None, 100),
                ("evaluation384-1", 384, 1, 400), ("evaluation384-2", 384, 2, 420)):
            records[f"{label}/{arm}/timing.json"] = {
                **common, "variant": arm, "attempts": attempts, "repeat": repeat,
                "seconds": seconds, "completed": True,
                "seed": 20261011 if attempts == 96 else 20261012,
                "normalizer_protocol": "fresh_process_strict_checkpoint_reload"}
        for label, attempts, seed in (("smoke", 24, 20261010), ("evaluation96", 96, 20261011),
                ("evaluation384-1", 384, 20261012), ("evaluation384-2", 384, 20261012)):
            directory = f"{label}/{arm}/evaluation"
            hashes = [f"{i:064x}" for i in range(attempts)]
            routes = [i % 3 - 1 for i in range(attempts)]
            summary = {"task": f"task-{arm}", "seed": seed,
                "checkpoint_sha256": hashlib.sha256(b"smoke checkpoint").hexdigest(),
                "conditions": [{"reset_identity": {"physical_reset_hashes": hashes},
                    "first_episode_route_signs": routes, "balanced_routes": True,
                    "checkpoint_transfer": {"exact_impact_speed_contract_validated": True}}]}
            rows = "\n".join(json.dumps({"world": i, "episode": 0,
                "physical_reset_hash": hashes[i], "route_sign": routes[i]}) for i in range(attempts))
            records[f"{directory}/summary.json"] = summary
            records[f"{directory}/episodes.jsonl"] = rows
            raw = {f"{directory}/summary.json": write_record(root, f"{directory}/summary.json", summary),
                   f"{directory}/episodes.jsonl": write_record(root, f"{directory}/episodes.jsonl", rows)}
            target = records[f"smoke/{arm}/completion.json" if label == "smoke" else f"{label}/{arm}/timing.json"]
            target.update(task=f"task-{arm}", checkpoint_sha256=summary["checkpoint_sha256"],
                          evaluation_directory=directory, evidence_sha256=raw)
    evidence = {relative: write_record(root, relative, value) for relative, value in records.items()}
    inventory = dict(evidence)
    for path, digest in source_files.items():
        inventory[str((root / "source" / path).resolve().relative_to(root.resolve()))] = digest
    for path in inventory:
        target = backup / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((root / path).read_bytes())
    write_record(root, "BACKUP_PASS.json", {**common, "destination": str(backup), "sha256": inventory})
    write_record(root, "STARTUP_PASS.json", common)
    write_record(root, "QUALIFICATION_PASS.json", {**common, "variants": ["C", "W", "S", "D"],
        "seeds": [40, 41, 42], "max_concurrent_gpus": 12, "external_seal": True,
        "evidence_sha256": evidence, "budget_estimate": m.budget_from_records(records)})
    return m, root, identity, backup


def test_accepts_only_source_matched_external_seal_and_independent_backup(qualified):
    m, root, identity, _ = qualified
    assert m.require_gates(root, identity)["feasible"] is True


@pytest.mark.parametrize("relative", ["PRETRAINING_GATES_PASS.json", "evaluation384-2/D/timing.json",
    "observation-review.json", "seed-catalogue.json", "runtime.json"])
def test_missing_evidence_cannot_be_hidden_by_pass_flag(qualified, relative):
    m, root, identity, _ = qualified
    seal = json.loads((root / "QUALIFICATION_PASS.json").read_text())
    del seal["evidence_sha256"][relative]
    write_record(root, "QUALIFICATION_PASS.json", seal)
    with pytest.raises(ValueError, match="incomplete"):
        m.require_gates(root, identity)


@pytest.mark.parametrize("relative,field,value", [
    ("evaluation384-2/S/timing.json", "completed", False),
    ("evaluation384-1/D/timing.json", "attempts", 96),
    ("evaluation96/C/timing.json", "source_identity", {}),
    ("benchmark/W/completion.json", "worlds", 512),
    ("smoke/S/completion.json", "wrong_arm_reload_rejected", False),
    ("PRETRAINING_GATES_PASS.json", "reward_phases", ["A"]),
    ("startup/manifest.json", "reset_pose_hold_passed", False),
    ("observation-review.json", "observation_contract_review_passed", False),
    ("seed-catalogue.json", "unused", False),
    ("prelaunch-completion.json", "allocated_wall_seconds", 7201),
])
def test_invalid_hash_bound_evidence_is_rejected(qualified, relative, field, value):
    m, root, identity, backup = qualified
    record = json.loads((root / relative).read_text())
    record[field] = value
    digest = write_record(root, relative, record)
    (backup / relative).write_bytes((root / relative).read_bytes())
    for name, key in (("QUALIFICATION_PASS.json", "evidence_sha256"), ("BACKUP_PASS.json", "sha256")):
        record = json.loads((root / name).read_text())
        record[key][relative] = digest
        write_record(root, name, record)
    with pytest.raises(ValueError):
        m.require_gates(root, identity)


def test_budget_cannot_be_forged_or_backup_become_stale(qualified):
    m, root, identity, backup = qualified
    seal = json.loads((root / "QUALIFICATION_PASS.json").read_text())
    seal["budget_estimate"]["wall_seconds"] = 1
    write_record(root, "QUALIFICATION_PASS.json", seal)
    with pytest.raises(ValueError, match="budget"):
        m.require_gates(root, identity)
    seal["budget_estimate"] = m.budget_from_records({path: json.loads((root / path).read_text())
        for path in seal["evidence_sha256"] if path.endswith(".json")})
    write_record(root, "QUALIFICATION_PASS.json", seal)
    (backup / "source/src/fixture.py").write_text("corrupt")
    with pytest.raises(ValueError, match="backup"):
        m.require_gates(root, identity)


def test_timing_cannot_pass_without_raw_reset_and_strict_reload_evidence(qualified):
    m, root, identity, backup = qualified
    relative = "evaluation384-2/D/evaluation/summary.json"
    summary = json.loads((root / relative).read_text())
    summary["conditions"][0]["reset_identity"]["physical_reset_hashes"][0] = "f" * 64
    digest = write_record(root, relative, summary)
    (backup / relative).write_bytes((root / relative).read_bytes())
    for name, key in (("QUALIFICATION_PASS.json", "evidence_sha256"), ("BACKUP_PASS.json", "sha256")):
        record = json.loads((root / name).read_text())
        record[key][relative] = digest
        write_record(root, name, record)
    with pytest.raises(ValueError, match="evidence|reset"):
        m.require_gates(root, identity)


def test_clocks_keep_first_allocation_and_refuse_payload_clock_creation(tmp_path):
    m = campaign_module()
    with pytest.raises(FileNotFoundError):
        m.campaign_start(tmp_path)
    m.record_allocation(tmp_path, 100, "main", now=100)
    m.record_allocation(tmp_path, 200, "main", now=200)
    assert m.campaign_start(tmp_path) == 100
    main = json.loads((tmp_path / "campaign-start.json").read_text())
    assert main["training_deadline_epoch"] == 14500
    assert main["campaign_deadline_epoch"] == 21700
    m.record_allocation(tmp_path, 50, "prelaunch", now=50)
    assert m.prelaunch_start(tmp_path) == 50
    with pytest.raises(ValueError, match="earlier"):
        m.record_allocation(tmp_path, 99, "main", now=200)


def test_late_cell_must_fit_its_entire_measured_remaining_work():
    m = campaign_module()
    budget = {"training_cell_seconds": 100, "campaign_cell_seconds": 200}
    assert m.cell_fits_budget(100, budget, now=14200)
    assert not m.cell_fits_budget(100, budget, now=14401)


def test_stop_preserves_first_failure_and_running_child_is_reaped(tmp_path):
    m = campaign_module()
    marker = tmp_path / "started"
    command = [sys.executable, "-c", "from pathlib import Path; import time; "
               f"Path({str(marker)!r}).write_text('started'); time.sleep(30)"]
    def stop():
        deadline = time.monotonic() + 5
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(.01)
        m.stop_campaign(tmp_path, ValueError("first"))
        m.stop_campaign(tmp_path, ValueError("second"))
    thread = threading.Thread(target=stop)
    thread.start()
    with pytest.raises(m.CampaignStopped):
        m.run_evaluation(command, campaign=tmp_path, deadline=time.time() + 10)
    thread.join()
    assert json.loads((tmp_path / "STOP.json").read_text())["error"] == "first"


def test_deadline_is_partial_result_not_integrity_stop(tmp_path):
    m = campaign_module()
    began = time.time()
    with pytest.raises(subprocess.TimeoutExpired):
        m.run_evaluation([sys.executable, "-c", "import time; time.sleep(30)"],
                         campaign=tmp_path, deadline=began + .1)
    assert time.time() - began < 3
    assert not (tmp_path / "STOP.json").exists()


def test_training_worker_command_preserves_cell_identity_without_clock_reset(tmp_path):
    m = campaign_module()
    command = m.training_worker_command(tmp_path, 7, "train")
    assert command[command.index("--index") + 1] == "7"
    assert command[command.index("--training-phase") + 1] == "train"
    assert command[command.index("--phase") + 1] == "training-only"
    assert command[command.index("--campaign") + 1] == str(tmp_path)
    with pytest.raises(ValueError):
        m.training_worker_command(tmp_path, 0, "submit")


def test_submission_ack_is_idempotent_and_uncertain_submission_never_retried(qualified, monkeypatch):
    m, root, identity, _ = qualified
    job_script = root / "source/scripts/slurm/vega_z1_followthrough.sbatch"
    job_script.parent.mkdir(parents=True)
    job_script.write_text("#!/bin/bash\n")
    calls = []
    def submit(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, "12345;vega\n", "")
    monkeypatch.setattr(m.subprocess, "run", submit)
    first = m.submit_once(root, identity)
    second = m.submit_once(root, identity)
    assert first == second and first["job_id"] == "12345"
    assert len(calls) == 1
    assert "--array=0-11%12" in calls[0]
    assert f"--output={root}/logs/train-%A_%a.out" in calls[0]
    assert (root / "logs").is_dir()
    (root / "SUBMISSION_ACK.json").unlink()
    with pytest.raises(RuntimeError, match="uncertain|already attempted"):
        m.submit_once(root, identity)
    assert len(calls) == 1


def test_sbatch_wrapper_enforces_remaining_deadline_and_stops_only_its_own_array(tmp_path):
    script = Path(__file__).parents[1] / "scripts/slurm/vega_z1_followthrough.sbatch"
    assert script.exists(), "allocation/deadline wrapper is missing"
    root, binaries = tmp_path / "campaign", tmp_path / "bin"
    (root / "source").mkdir(parents=True)
    binaries.mkdir()
    log = tmp_path / "commands"
    python = binaries / "python"
    python.write_text("#!/bin/sh\nif [ \"$1\" = - ]; then cat >/dev/null; echo 30; exit 0; fi\n"
                      f"echo payload >> '{log}'\nexit 0\n")
    timeout = binaries / "timeout"
    timeout.write_text(f"#!/bin/sh\necho \"$*\" >> '{log}'\nshift 3\nexec \"$@\"\n")
    cancel = binaries / "scancel"
    cancel.write_text(f"#!/bin/sh\necho \"cancel $*\" >> '{log}'\n")
    for executable in (python, timeout, cancel):
        executable.chmod(0o755)
    import os
    env = dict(os.environ, PATH=f"{binaries}:{os.environ['PATH']}", Z1_PYTHON=str(python),
               SLURM_JOB_ID="12345_0", SLURM_ARRAY_JOB_ID="12345", SLURM_ARRAY_TASK_ID="0")
    result = subprocess.run(["bash", str(script), str(root), "train"], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "--signal=TERM --kill-after=5s 30" in log.read_text()
    assert "payload" in log.read_text()
    (root / "STOP.json").write_text("{}")
    result = subprocess.run(["bash", str(script), str(root), "train"], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "cancel --state=PENDING 12345" in log.read_text()


@pytest.mark.parametrize("exit_code", [137, 81])
def test_sbatch_unexpected_failure_publishes_stop_and_preserves_exit_code(tmp_path, exit_code):
    import os
    import shutil
    m = campaign_module()
    source = Path(__file__).parents[1]
    root, binaries = tmp_path / "campaign", tmp_path / "bin"
    (root / "source/scripts").mkdir(parents=True)
    binaries.mkdir()
    shutil.copyfile(source / "scripts/z1_followthrough_campaign.py",
                    root / "source/scripts/z1_followthrough_campaign.py")
    m.record_allocation(root, time.time() - 5, "main")
    timeout = binaries / "timeout"
    timeout.write_text(f"#!/bin/sh\nexit {exit_code}\n")
    timeout.chmod(0o755)
    cancel = binaries / "scancel"
    cancel.write_text(f"#!/bin/sh\necho \"$*\" >> '{tmp_path / 'cancellations'}'\n")
    cancel.chmod(0o755)
    env = dict(os.environ, PATH=f"{binaries}:{os.environ['PATH']}", Z1_PYTHON=sys.executable,
               SLURM_JOB_ID="12345_0", SLURM_ARRAY_JOB_ID="12345", SLURM_ARRAY_TASK_ID="0")
    result = subprocess.run(["bash", str(source / "scripts/slurm/vega_z1_followthrough.sbatch"),
                             str(root), "train"], env=env, capture_output=True, text=True)
    assert result.returncode == exit_code, result.stderr
    assert json.loads((root / "STOP.json").read_text())["exit_code"] == exit_code
    assert not (root / "train-0-allocation-deadline.json").exists()
    assert "--state=PENDING 12345" in (tmp_path / "cancellations").read_text()


@pytest.mark.parametrize("failure", ["squeue", "import", "clock"])
def test_sbatch_bootstrap_failure_stops_siblings_before_payload(tmp_path, failure):
    import os
    import shutil
    source = Path(__file__).parents[1]
    root, binaries = tmp_path / "campaign", tmp_path / "bin"
    (root / "source/scripts").mkdir(parents=True)
    binaries.mkdir()
    module = root / "source/scripts/z1_followthrough_campaign.py"
    if failure == "import":
        module.write_text("raise RuntimeError('source import unavailable')\n")
    else:
        shutil.copyfile(source / "scripts/z1_followthrough_campaign.py", module)
    if failure == "clock":
        (root / "campaign-start.json").write_text('{"epoch": 1}')
    queue = binaries / "squeue"
    queue.write_text("#!/bin/sh\nexit 83\n")
    cancel = binaries / "scancel"
    cancel.write_text(f"#!/bin/sh\necho \"$*\" >> '{tmp_path / 'cancellations'}'\n")
    timeout = binaries / "timeout"
    timeout.write_text(f"#!/bin/sh\ntouch '{tmp_path / 'payload-started'}'\nexit 0\n")
    for executable in (queue, cancel, timeout):
        executable.chmod(0o755)
    env = dict(os.environ, PATH=f"{binaries}:{os.environ['PATH']}", Z1_PYTHON=sys.executable,
               SLURM_JOB_ID="12345_0", SLURM_ARRAY_JOB_ID="12345", SLURM_ARRAY_TASK_ID="0")
    result = subprocess.run(["bash", str(source / "scripts/slurm/vega_z1_followthrough.sbatch"),
                             str(root), "train"], env=env, capture_output=True, text=True)
    assert result.returncode == 1, result.stderr
    stop = (root / "STOP.json").read_bytes()
    assert json.loads(stop)["exit_code"] == 1
    assert "--state=PENDING 12345" in (tmp_path / "cancellations").read_text()
    assert not (tmp_path / "payload-started").exists()
    # A later bootstrap failure cannot replace the first preserved failure.
    subprocess.run(["bash", str(source / "scripts/slurm/vega_z1_followthrough.sbatch"),
                    str(root), "train"], env=env, capture_output=True, text=True)
    assert (root / "STOP.json").read_bytes() == stop
