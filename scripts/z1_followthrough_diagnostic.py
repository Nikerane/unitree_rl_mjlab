"""Versioned, zero-learning N30/31/32 replay against the immutable discovery source.

Run this file OUTSIDE the historical release. Each policy runs the original
384-world evaluator twice, in fresh subprocesses: compact observer off, then
full physics/objective observer on. A shared allocation-clock JSON is required;
the parent watchdog includes imports, simulator setup and saving in the cap.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack, nullcontext
import hashlib
import importlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import torch


SCHEMA = "z1_frozen_n_followthrough_v1"
FROZEN_SOURCE_SHA = "5ea0af2a495ba35e02d38d76be1fe901a64f86f6094855444c7882ff7e468d35"
CHECKPOINT_SHAS = {
    30: "c6ac8614ed87fda6aa9bfb893e0ea0e80f689a6bb97be43a4a7b4bc8a091607d",
    31: "d5e8032a0a45df6cdbe9707015c865c54d2ad5aa6b3f756fd051128080ee95aa",
    32: "b015b1a9b3f6fca8d43ef29c3e8f1848ebcf1ea8332fc5162b28f5f7821b5fa5",
}
IMPULSE_CAPS = (.369, .246, .738, .369, .246, .0164)
NEUTRALITY_ENVELOPE = {
    "velocity_peak_abs_difference_rad_s": .031415,
    "load_peak_abs_difference_nms": [cap * .01 for cap in IMPULSE_CAPS],
    "contact_onset_abs_difference_s": .00025,
    "achieved_speed_abs_difference_mps": .01,
    "complete_hit_route_reset_counts": "identical",
    "broad_separation": {"N30_N32_postcontact_failure_fraction_gt": .9,
                         "N31_velocity_failure_fraction_lt": .1},
    "interpretation": "engineering observer-neutrality check; no physical safety guarantee; no threshold loosening",
}


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def deadline_from_record(record, *, now=None):
    now = time.time() if now is None else now
    starts = [record[key] for key in
              ("diagnostic_first_allocation_epoch", "prelaunch_first_allocation_epoch")]
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in starts):
        raise ValueError("allocation starts must be finite epochs")
    if starts[0] < starts[1] or any(value > now for value in starts):
        raise ValueError("allocation clock is in the future or diagnostic precedes prelaunch")
    deadline = min(starts[0] + 3600., starts[1] + 7200.)
    if now >= deadline:
        raise TimeoutError("shared diagnostic/prelaunch allocation deadline reached")
    return deadline


def verify_inventory(root, identity):
    """Verify historical dirty-source bytes and adjacent assets without rewriting."""
    root = Path(root).resolve()
    files = identity["files"]
    if not files or json_sha(files) != identity["sha256"]:
        raise ValueError("source inventory digest mismatch")
    for name, expected in files.items():
        if (Path(name).is_absolute() or
                (".." in Path(name).parts and not name.startswith(
                    "../safe_impact_manipulation/hammer_z1_env/assets/"))):
            raise ValueError(f"unexpected historical inventory path: {name}")
        path = root / name
        if not path.is_file() or file_sha(path) != expected:
            raise ValueError(f"frozen source/assets drift: {name}")
    for folder in ("src", "scripts", "tests", "evaluation"):
        for path in (root / folder).rglob("*.py"):
            if str(path.relative_to(root)) not in files:
                raise ValueError(f"unbound executable source: {path.relative_to(root)}")


class PolicyObjectiveTrace:
    """Clone post-metrics, pre-autoreset evidence; never call a reward or CaT hook."""

    def __init__(self, env, *, gamma):
        if not 0 < gamma <= 1:
            raise ValueError("gamma must be in (0,1]")
        self.env, self.gamma = env, gamma
        self.active = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        self.rows = {}
        self.reward_names = list(env.reward_manager.active_terms)
        self.hook = next(cfg.func for name, cfg in zip(
            env.metrics_manager.active_terms, env.metrics_manager._term_cfgs) if name == "cat_soft")

    def record(self):
        from src.tasks.hammer.rl.cat_ppo import CatPPO

        env, hook = self.env, self.hook
        velocity_ema = hook._cat.running_maxes.get("joint_velocity_excess")
        if velocity_ema is None or velocity_ema.shape != (1, 6):
            raise ValueError("velocity post-update EMA is missing or misordered")
        done = env.reset_buf.bool()
        delta, r_pos = env.extras["cat_delta"], env.extras["cat_r_pos"]
        reward = env.reward_manager._reward_buf
        if delta.shape != (env.num_envs,) or r_pos.shape != delta.shape or done.shape != delta.shape:
            raise ValueError("objective channels require one value per world")
        if bool(((delta < 0) | (delta > 1)).any()):
            raise ValueError("CaT dose outside [0,1]")
        continuation = (1. - delta) * (~done).to(delta.dtype)
        values = {
            "valid": self.active, "episode_step": env.episode_length_buf,
            "environment_reward": reward, "weighted_reward_terms": env.reward_manager._step_reward * env.step_dt,
            "r_pos": r_pos, "cat_delta": delta, "positive_reward_removed": delta * r_pos,
            "cat_shaped_reward": CatPPO._cat_scale_reward(reward, delta, r_pos),
            "done": done, "terminated": env.reset_terminated, "timeout": env.reset_time_outs,
            "continuation": continuation, "discounted_continuation": self.gamma * continuation,
            "timeout_bootstrap_coefficient": self.gamma * (1. - delta) * env.reset_time_outs,
            "accepted_contact_started": env._hammer_first_strike.started,
            "velocity_margin": hook._cat.raw_constraints["joint_velocity_excess"],
            "impulse_margin": hook._cat.raw_constraints["joint_impulse_excess"],
            "delta_velocity_per_joint": hook._cat.probs["joint_velocity_excess"],
            "delta_impulse_per_joint": hook._cat.probs["joint_impulse_excess"],
        }
        shared = {"velocity_ema": velocity_ema[0], "impulse_ema": hook._imp_cmax[0],
                  "impulse_ema_seeded": hook._imp_seeded[0]}
        for name, value in {**values, **shared}.items():
            if not bool(torch.isfinite(value).all()):
                raise ValueError(f"objective trace requires finite {name}")
            if name not in shared:
                if value.shape[0] != env.num_envs:
                    raise ValueError(f"objective trace world dimension mismatch: {name}")
                mask = self.active.reshape((-1,) + (1,) * (value.ndim - 1))
                value = torch.where(mask, value, torch.zeros_like(value))
            self.rows.setdefault(name, []).append(value.detach().clone())
        # Terminal data above remain valid. Only subsequent reset-stream samples disappear.
        self.active &= ~done

    def tensors(self):
        return {name: torch.stack(rows).cpu() for name, rows in self.rows.items()}

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "policy-objective.pt").open("xb") as stream:
            torch.save(self.tensors(), stream)
        write_json(directory / "policy-objective.json", {
            "schema_version": SCHEMA, "weighted_reward_terms": self.reward_names,
            "reward_units": "dt-scaled per policy transition", "gamma": self.gamma,
            "timing": "after original metrics/CaT and final physics sample, before native autoreset",
            "normalizers": "fresh evaluator EMA; shared population vectors include the native 384-world reset stream",
            "first_episode_complete": not bool(self.active.any()),
            "shaped_reward_semantics": "CatPPO reward minus delta times r_pos; before timeout value injection",
            "timeout_semantics": "timeout_bootstrap_coefficient multiplies V(s_t); no critic loaded or value/gradient claim",
            "continuation_semantics": "(1-delta)*(1-done); gamma recorded separately and multiplied explicitly",
        })


def validate_replay_identity(original, replay):
    if len(original["conditions"]) != 1 or len(replay["conditions"]) != 1:
        raise ValueError("one autonomous condition required")
    left, right = original["conditions"][0], replay["conditions"][0]
    for key in ("contract", "reset_hashes", "first_episode_route_signs", "first_action_hash",
                "torch_post_reset_rng_hash", "cuda_post_reset_rng_hash",
                "observation_physical_prefix_hash", "reset_identity"):
        if key not in left or left[key] != right.get(key):
            raise ValueError(f"frozen replay identity mismatch: {key}")


def first_attempts(rows, worlds):
    first = sorted((row for row in rows if row.get("episode") == 0), key=lambda row: row["world"])
    if ([row["world"] for row in first] != list(range(worlds))
            or any(row.get("complete") is not True for row in first)):
        raise ValueError("every original world must have one complete first episode")
    return first


def compare_first_attempts(left, right, *, velocity_limit, worlds=384):
    left, right = first_attempts(left, worlds), first_attempts(right, worlds)
    flips, left_bad, right_bad, changed = [], [], [], []
    max_difference = max_contact_time_difference = max_contact_speed_difference = 0.
    load_differences = [0.] * 6
    contact_flips = []
    for a, b in zip(left, right):
        for key in ("world", "reset_hash", "route_sign"):
            if a[key] != b[key]:
                raise ValueError(f"paired first-attempt identity mismatch: {key}")
        def peaks(row):
            result = row["contact_safety_timing"]["joint_velocity"]["peak_abs_rad_s"]
            if len(result) != 6 or any(not math.isfinite(x) for x in result):
                raise ValueError("six finite joint velocity peaks required")
            return result
        a_peaks, b_peaks = peaks(a), peaks(b)
        a_bad, b_bad = max(a_peaks) > velocity_limit, max(b_peaks) > velocity_limit
        if a_bad:
            left_bad.append(a["world"])
        if b_bad:
            right_bad.append(b["world"])
        if a_bad != b_bad:
            flips.append(a["world"])
        max_difference = max(max_difference, *(abs(x-y) for x, y in zip(a_peaks, b_peaks)))
        if a["hit"] != b["hit"]:
            contact_flips.append(a["world"])
        if a["hit"] and b["hit"]:
            max_contact_time_difference = max(max_contact_time_difference, abs(
                a["measurement"]["time_to_contact_s"] - b["measurement"]["time_to_contact_s"]))
            max_contact_speed_difference = max(max_contact_speed_difference,
                                               abs(a["measured_mps"] - b["measured_mps"]))
        a_load = a["contact_safety_timing"]["joint_load"]["peak_nms"]
        b_load = b["contact_safety_timing"]["joint_load"]["peak_nms"]
        if len(a_load) != 6 or len(b_load) != 6:
            raise ValueError("six finite physics-rate joint load peaks required")
        for joint, (x, y) in enumerate(zip(a_load, b_load)):
            if not math.isfinite(x) or not math.isfinite(y):
                raise ValueError("finite per-joint load peaks required")
            load_differences[joint] = max(load_differences[joint], abs(x-y))
        if a != b:
            changed.append(a["world"])
    return {"attempts": worlds, "velocity_limit_rad_s": velocity_limit,
            "identity_matches": True, "contact_outcome_flip_worlds": contact_flips,
            "max_contact_time_difference_s": max_contact_time_difference,
            "max_contact_speed_difference_mps": max_contact_speed_difference,
            "max_joint_load_differences_nms": load_differences,
            "left_velocity_failure_worlds": left_bad, "right_velocity_failure_worlds": right_bad,
            "velocity_classification_flip_worlds": flips, "changed_first_attempt_worlds": changed,
            "max_abs_joint_peak_difference_rad_s": max_difference,
            "interpretation": "execution_variation_requires_review" if changed else "compact_outcomes_identical",
            "threshold_semantics": "strict original limit; classification flips remain failures in each execution"}


def neutrality_gate(report):
    checks = {
        "complete_cohort_and_identity": report["attempts"] == 384 and report["identity_matches"],
        "contact_outcomes": not report["contact_outcome_flip_worlds"],
        "onset_timing_envelope": report["max_contact_time_difference_s"] <= .00025 + 1e-12,
        "achieved_speed_envelope": report["max_contact_speed_difference_mps"] <= .01,
        "joint_velocity_envelope": report["max_abs_joint_peak_difference_rad_s"] <= .031415,
        "joint_load_envelope": len(report["max_joint_load_differences_nms"]) == 6 and all(
            value <= cap * .01 for value, cap in zip(report["max_joint_load_differences_nms"], IMPULSE_CAPS)),
    }
    return {"passed": all(checks.values()), "failed_checks": [k for k, v in checks.items() if not v],
            "velocity_classification_flip_worlds": report["velocity_classification_flip_worlds"],
            "envelope": NEUTRALITY_ENVELOPE}


@contextmanager
def diagnostic_observers(evaluator, trace_module, directory, *, gamma):
    """Temporarily compose original observers; the frozen files stay untouched."""
    original_snapshot = evaluator.PreResetSnapshot
    original_safety = trace_module.ContactSafetySummary
    captures = {}

    class ObjectiveSnapshot(original_snapshot):
        def __init__(self, env, reader):
            objective = PolicyObjectiveTrace(env, gamma=gamma)
            captures["objective"] = objective

            def read(source):
                result = reader(source)
                objective.record()
                return result

            super().__init__(env, reader=read)
            captures["snapshot"] = self

    class ClockedContactTrace(trace_module.ContactTrace):
        def _sample(self):
            super()._sample()
            index = self.controller.count - 1
            for name, value in (("pd_torque_update", index % 8 == 0),
                                ("policy_action_boundary", index % self.env.cfg.decimation == 0)):
                self._append(name, torch.full_like(self.active, value))

    class CompositeSafety(original_safety):
        def __init__(self, env):
            super().__init__(env)
            self.physics = ClockedContactTrace(env)
            captures["physics"] = self.physics

        def __enter__(self):
            self.contexts = ExitStack()
            try:
                # Explicit calls avoid recursively entering this subclass.
                original_safety.__enter__(self)
                self.contexts.callback(original_safety.__exit__, self, None, None, None)
                self.contexts.enter_context(self.physics)
            except BaseException:
                self.contexts.close()
                raise
            return self

        def __exit__(self, *exc):
            return self.contexts.__exit__(*exc)

        def finish_step(self, done):
            result = super().finish_step(done)
            self.physics.finish_step(done, captures["snapshot"].latest_evaluation)
            return result

    evaluator.PreResetSnapshot, trace_module.ContactSafetySummary = ObjectiveSnapshot, CompositeSafety
    try:
        yield captures
    finally:
        evaluator.PreResetSnapshot, trace_module.ContactSafetySummary = original_snapshot, original_safety
        if "objective" in captures:
            captures["objective"].save(directory)
        if "physics" in captures:
            captures["physics"].save(directory)


def evaluator_arguments(args, reference, output):
    condition = reference["conditions"][0]
    contract = condition["contract"]
    command = ["--task", reference["task"], "--checkpoint", str(args.checkpoint),
               "--speed-bounds", *map(str, contract["speed_bounds_mps"]),
               "--speed-cost", str(contract["speed_cost"]["coefficient"]),
               "--seed", str(reference["seed"]), "--num-envs", "384", "--mode", "policy",
               "--output", str(output), "--device", args.device, "--sampled-pd500",
               "--sampled-pd500-gain-mode", "variable", "--measurement-protocol",
               condition["measurement"]["protocol"], "--contact-safety-summary"]
    if condition["balanced_routes"]:
        command.append("--balanced-routes")
    return command


def reference_contract(args):
    base = args.reference_root / "runs" / f"N-seed{args.policy_seed}"
    manifest = json.loads((base / "manifest.json").read_text())
    reference = json.loads((base / "eval-1000/summary.json").read_text())
    if (manifest["variant"] != "N" or manifest["seed"] != args.policy_seed
            or manifest["iterations"] != 1000 or manifest["source_identity"]["sha256"] != FROZEN_SOURCE_SHA
            or reference["checkpoint_sha256"] != CHECKPOINT_SHAS[args.policy_seed]):
        raise ValueError("original N checkpoint/source identity is required")
    condition = reference["conditions"][0]
    if (reference["seed"] != 20261012 or reference["mode"] != "policy"
            or len(reference["conditions"]) != 1 or len(condition["reset_hashes"]) != 384
            or not condition["balanced_routes"]
            or any(condition["first_episode_route_signs"].count(sign) != 128 for sign in (-1, 0, 1))):
        raise ValueError("original balanced 384-start cohort is required")
    safety = condition["contract"]["safety"]["cat_soft"]
    if (safety["limit"] != 3.1415 or safety["imp_limit"] != list(IMPULSE_CAPS)
            or safety["max_p"] != .5 or safety["imp_max_p"] != .2):
        raise ValueError("original N safety contract is required")
    return reference, manifest["source_identity"]


def bound_input_paths(args):
    base = args.reference_root / "runs" / f"N-seed{args.policy_seed}"
    return {"runtime_lock": args.runtime_lock, "budget_record": args.budget_record,
            "reference_manifest": base / "manifest.json",
            "reference_summary": base / "eval-1000/summary.json",
            "reference_episodes": base / "eval-1000/episodes.jsonl"}


def verify_bound_inputs(args, manifest):
    """Each worker and the aggregator use the manifest's immutable input bytes."""
    payloads = {name: path.read_bytes() for name, path in bound_input_paths(args).items()}
    expected = manifest["input_sha256"]
    if expected.keys() != payloads.keys():
        raise ValueError("frozen input inventory differs")
    for name, content in payloads.items():
        if hashlib.sha256(content).hexdigest() != expected[name]:
            raise ValueError(f"manifest-bound input changed: {name}")
    if (expected["runtime_lock"] != manifest["runtime_lock_sha256"]
            or json.loads(payloads["runtime_lock"]) != manifest["runtime_lock"]):
        raise ValueError("runtime lock content differs from frozen manifest")
    if json.loads(payloads["budget_record"]) != manifest["budget_record"]:
        raise ValueError("budget record content differs from frozen manifest")
    if json_sha(json.loads(payloads["reference_summary"])) != manifest["original_summary_sha256"]:
        raise ValueError("reference summary content differs from frozen manifest")
    source = json.loads(payloads["reference_manifest"])["source_identity"]
    if source["sha256"] != manifest["source_identity_sha256"]:
        raise ValueError("reference source identity differs from frozen manifest")


def validate_execution_contracts(manifest, baseline, observed, *, manifest_sha):
    for mode, record in (("baseline", baseline), ("observed", observed)):
        if record.get("mode") != mode or record.get("manifest_sha256") != manifest_sha:
            raise ValueError(f"{mode} execution is not bound to the frozen manifest")
        if record.get("runtime") != manifest["runtime_lock"]:
            raise ValueError(f"{mode} runtime differs from frozen manifest")
        for key in ("source_identity_sha256", "checkpoint_sha256", "diagnostic_source_sha256",
                    "runtime_lock_sha256", "input_sha256", "deadline_epoch", "device"):
            if record.get(key) != manifest[key]:
                raise ValueError(f"{mode} execution contract mismatch: {key}")
        for key in ("original_cohort_verified", "contract_and_source_verified_before_after"):
            if record.get(key) is not True:
                raise ValueError(f"{mode} execution lacks {key}")
        if record.get("learning_updates") != 0 or record.get("critic_loaded") is not False:
            raise ValueError(f"{mode} execution changed the inference-only protocol")
    if baseline.get("gamma") != observed.get("gamma"):
        raise ValueError("execution gamma differs between baseline and observed")


def broad_separation_gate(rows, *, policy_seed):
    rows = first_attempts(rows, 384)
    failures, postcontact = [], []
    for row in rows:
        velocity = row["contact_safety_timing"]["joint_velocity"]
        if max(velocity["peak_abs_rad_s"]) > 3.1415:
            failures.append(row["world"])
            relative = [x for x in velocity["relative_to_accepted_contact_s"] if x is not None]
            if relative and min(relative) >= 0:
                postcontact.append(row["world"])
    passed = len(failures) / 384 < .1 if policy_seed == 31 else len(postcontact) / 384 > .9
    return {"passed": passed, "policy_seed": policy_seed, "attempts": 384,
            "velocity_failure_worlds": failures, "postcontact_velocity_failure_worlds": postcontact,
            "semantics": "broad historical separation; every observed threshold crossing remains a failure"}


def run_bounded(command, *, deadline, log_path, stop_path=None):
    """A monitoring timeout never restarts work; preserve output and kill at cap."""
    remaining = deadline - time.time()
    if remaining <= 0:
        raise TimeoutError("shared diagnostic deadline reached before launch")
    watched_signals = (signal.SIGTERM, signal.SIGINT)
    previous_handlers = {sig: signal.getsignal(sig) for sig in watched_signals}
    process, pending_signal = None, None

    def interrupted(signum, _frame):
        nonlocal pending_signal
        if process is None:
            # Defer a signal during Popen until its process-group handle is assigned.
            pending_signal = signum
            return
        # Raising through the parent's run() preserves failure/completion evidence.
        raise InterruptedError(f"diagnostic watchdog received signal {signum}")

    for sig in watched_signals:
        signal.signal(sig, interrupted)
    try:
        with Path(log_path).open("x") as stream:
            try:
                if pending_signal is not None:
                    raise InterruptedError(f"diagnostic watchdog received signal {pending_signal}")
                process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                           start_new_session=True)
                if pending_signal is not None:
                    raise InterruptedError(f"diagnostic watchdog received signal {pending_signal}")
                while process.poll() is None:
                    remaining = deadline - time.time()
                    if remaining <= 0:
                        raise TimeoutError("shared diagnostic allocation deadline reached")
                    if stop_path is not None and Path(stop_path).exists():
                        raise RuntimeError("shared prelaunch STOP requested")
                    try:
                        process.wait(timeout=min(.25, remaining))
                    except subprocess.TimeoutExpired:
                        continue
                if process.returncode:
                    raise RuntimeError(f"diagnostic subprocess failed ({process.returncode}); see {log_path}")
            finally:
                if process is not None:
                    previous_mask = signal.pthread_sigmask(signal.SIG_BLOCK, watched_signals)
                    try:
                        # Descendants may remain even if the leader has already exited.
                        # Cleanup is immediate; no shutdown grace extends the allocation.
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        process.wait()
                    finally:
                        signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)
    finally:
        for sig, previous in previous_handlers.items():
            signal.signal(sig, previous)


def validate_telemetry(policy, physics, rows, *, worlds=384):
    first = first_attempts(rows, worlds)
    counts = torch.tensor([row["steps"] for row in first])
    valid, done = policy["valid"], policy["done"]
    if valid.ndim != 2 or valid.shape[1] != worlds or done.shape != valid.shape:
        raise ValueError("policy telemetry world/time dimensions disagree")
    if (not torch.equal(valid.sum(0), counts) or not torch.all((done & valid).sum(0) == 1)
            or bool((done & ~valid).any())):
        raise ValueError("policy telemetry must include each complete terminal transition exactly once")
    indices = torch.arange(valid.shape[0])[:, None]
    if not torch.equal(valid, indices < counts[None, :]):
        raise ValueError("policy telemetry first-episode reset isolation failed")
    if not torch.equal(done, valid & (indices == counts[None, :] - 1)):
        raise ValueError("terminal policy telemetry boundary mismatch")
    physics_valid = physics["valid"]
    if (physics_valid.ndim != 2 or physics_valid.shape[1] != worlds
            or not torch.equal(physics_valid.sum(0), counts * 80)
            or not torch.equal(physics_valid, torch.arange(physics_valid.shape[0])[:, None] < counts[None, :] * 80)):
        raise ValueError("physics telemetry must include all 80 substeps of each terminal transition")
    for channels in (policy, physics):
        if any(not bool(torch.isfinite(value).all()) for value in channels.values()):
            raise ValueError("finite telemetry required")
    exposed = (valid & policy["terminated"].bool() & (policy["cat_delta"] > 0)
               & (policy["r_pos"].abs() <= 1e-7)).any(dim=0)
    return {"passed": True, "worlds": worlds,
            "terminal_delta_active_zero_positive_worlds": torch.nonzero(exposed).flatten().tolist(),
            "positive_zero_tolerance": 1e-7,
            "interpretation": "executed positive-credit exposure only; no historical gradient or critic claim"}


def runtime_identity():
    """Independent lock for the installed simulator/learner, in addition to repo bytes."""
    modules = {}
    for name in ("mjlab.envs.manager_based_rl_env", "mjlab.managers.reward_manager",
                 "rsl_rl.algorithms.ppo", "mujoco_warp"):
        module = importlib.import_module(name)
        modules[name] = file_sha(module.__file__)
    return {"python": sys.version, "packages": {name: version(name) for name in
            ("torch", "mjlab", "mujoco", "mujoco-warp", "warp-lang", "rsl-rl-lib")},
            "module_sha256": modules, "torch_cuda_version": torch.version.cuda}


def worker(args):
    """Fresh process: resolve every production import from the verified release."""
    manifest_path = args.output / "manifest.json"
    if file_sha(manifest_path) != args.manifest_sha256:
        raise ValueError("worker manifest differs from the parent's frozen bytes")
    declared = json.loads(manifest_path.read_text())
    verify_bound_inputs(args, declared)
    reference, identity = reference_contract(args)
    deadline = deadline_from_record(declared["budget_record"])
    if deadline != declared["deadline_epoch"] or args.policy_seed != declared["policy_seed"]:
        raise ValueError("worker deadline/policy differs from frozen manifest")
    if file_sha(__file__) != declared["diagnostic_source_sha256"]:
        raise ValueError("diagnostic observer source changed after manifest was frozen")
    verify_inventory(args.frozen_root, identity)
    if file_sha(args.checkpoint) != CHECKPOINT_SHAS[args.policy_seed]:
        raise ValueError("original checkpoint bytes differ")
    root = args.frozen_root.resolve()
    os.chdir(root)
    script_root = Path(__file__).resolve().parents[1]
    sys.path = [str(root), *[entry for entry in sys.path if entry and Path(entry).resolve() not in
                            (script_root, script_root / "scripts", root)]]
    evaluator = importlib.import_module("scripts.evaluate_impact_speed")
    trace_module = importlib.import_module("scripts.contact_trace")
    if Path(evaluator.__file__).resolve() != root / "scripts/evaluate_impact_speed.py":
        raise ValueError("evaluator imported outside the frozen source root")
    runtime = runtime_identity()
    if runtime != declared["runtime_lock"]:
        raise ValueError("installed dependency/runtime lock mismatch")
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import load_rl_cfg
    gamma = load_rl_cfg(reference["task"]).algorithm.gamma
    destination = args.output / args.worker
    command = evaluator_arguments(args, reference, destination)
    parsed = evaluator.parse_args(command)
    context = (diagnostic_observers(evaluator, trace_module, destination / "diagnostic", gamma=gamma)
               if args.worker == "observed" else nullcontext())
    with context:
        summary = evaluator.run(parsed)
    validate_replay_identity(reference, summary)
    verify_inventory(root, identity)
    if runtime_identity() != runtime or file_sha(args.checkpoint) != CHECKPOINT_SHAS[args.policy_seed]:
        raise ValueError("dependency/checkpoint drift during evaluation")
    verify_bound_inputs(args, declared)
    if file_sha(manifest_path) != args.manifest_sha256:
        raise ValueError("worker manifest changed during execution")
    deadline_from_record(declared["budget_record"])
    write_json(destination / "execution-contract.json", {
        "schema_version": SCHEMA, "source_identity_sha256": identity["sha256"],
        "checkpoint_sha256": CHECKPOINT_SHAS[args.policy_seed], "runtime": runtime,
        "diagnostic_source_sha256": file_sha(__file__), "mode": args.worker,
        "manifest_sha256": args.manifest_sha256,
        "runtime_lock_sha256": declared["runtime_lock_sha256"],
        "input_sha256": declared["input_sha256"], "deadline_epoch": deadline,
        "learning_updates": 0, "critic_loaded": False, "original_cohort_verified": True,
        "contract_and_source_verified_before_after": True,
        "gamma": gamma, "device": args.device,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    })


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def run(args):
    reference, identity = reference_contract(args)
    clock = json.loads(args.budget_record.read_text())
    deadline = deadline_from_record(clock)
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {"schema_version": SCHEMA, "policy_seed": args.policy_seed,
                "source_identity_sha256": identity["sha256"],
                "checkpoint_sha256": CHECKPOINT_SHAS[args.policy_seed],
                "runtime_lock": json.loads(args.runtime_lock.read_text()),
                "runtime_lock_sha256": file_sha(args.runtime_lock),
                "input_sha256": {name: file_sha(path) for name, path in bound_input_paths(args).items()},
                "original_summary_sha256": json_sha(reference),
                "diagnostic_source_sha256": file_sha(__file__), "budget_record": clock,
                "deadline_epoch": deadline, "learning_updates": 0, "device": args.device,
                "executions": ["baseline", "observed"], "worlds_per_execution": 384,
                "evaluation_seed": 20261012, "max_concurrent_policy_cells": 3,
                "observer_neutrality_envelope": NEUTRALITY_ENVELOPE,
                "normalizer_lifecycle": "original fresh evaluator per execution; actor-only strict reload; no critic"}
    write_json(args.output / "manifest.json", manifest)
    manifest_sha = file_sha(args.output / "manifest.json")
    status, error, comparisons = "incomplete", None, {}
    try:
        verify_bound_inputs(args, manifest)
        for mode in ("baseline", "observed"):
            command = [sys.executable, str(Path(__file__).resolve()),
                       "--frozen-root", str(args.frozen_root), "--reference-root", str(args.reference_root),
                       "--policy-seed", str(args.policy_seed), "--checkpoint", str(args.checkpoint),
                       "--budget-record", str(args.budget_record), "--runtime-lock", str(args.runtime_lock),
                       "--output", str(args.output), "--device", args.device, "--worker", mode,
                       "--manifest-sha256", manifest_sha]
            run_bounded(command, deadline=deadline, log_path=args.output / f"{mode}.log",
                        stop_path=args.stop_file)
            verify_bound_inputs(args, manifest)
            if file_sha(args.output / "manifest.json") != manifest_sha:
                raise ValueError("parent manifest changed during execution")
        validate_execution_contracts(manifest,
            json.loads((args.output / "baseline/execution-contract.json").read_text()),
            json.loads((args.output / "observed/execution-contract.json").read_text()), manifest_sha=manifest_sha)
        baseline = json.loads((args.output / "baseline/summary.json").read_text())
        observed = json.loads((args.output / "observed/summary.json").read_text())
        validate_replay_identity(baseline, observed)
        original_rows = read_rows(args.reference_root / "runs" / f"N-seed{args.policy_seed}" / "eval-1000/episodes.jsonl")
        baseline_rows = read_rows(args.output / "baseline/episodes.jsonl")
        observed_rows = read_rows(args.output / "observed/episodes.jsonl")
        comparisons = {
            "original_vs_baseline": compare_first_attempts(original_rows, baseline_rows, velocity_limit=3.1415),
            "baseline_vs_observed": compare_first_attempts(baseline_rows, observed_rows, velocity_limit=3.1415),
            "broad_separation_baseline": broad_separation_gate(baseline_rows, policy_seed=args.policy_seed),
            "broad_separation_observed": broad_separation_gate(observed_rows, policy_seed=args.policy_seed),
        }
        comparisons["observer_neutrality"] = neutrality_gate(comparisons["baseline_vs_observed"])
        trace_root = args.output / "observed/diagnostic"
        comparisons["telemetry_boundary_validation"] = validate_telemetry(
            torch.load(trace_root / "policy-objective.pt", map_location="cpu", weights_only=True),
            torch.load(trace_root / "contact-trace.pt", map_location="cpu", weights_only=True), observed_rows)
        verify_bound_inputs(args, manifest)
        if file_sha(args.output / "manifest.json") != manifest_sha:
            raise ValueError("parent manifest changed during comparison")
        passed = all(comparisons[key]["passed"] for key in (
            "observer_neutrality", "broad_separation_baseline", "broad_separation_observed", "telemetry_boundary_validation"))
        status = "diagnostic_pass" if passed else "interpretation_stopped"
    except (Exception, KeyboardInterrupt) as exc:
        error = f"{type(exc).__name__}: {exc}"
        status = "budget_incomplete" if isinstance(exc, TimeoutError) else "contract_or_execution_failed"
    evidence = {str(path.relative_to(args.output)): file_sha(path)
                for path in sorted(args.output.rglob("*")) if path.is_file()}
    completion = {**manifest, "manifest_sha256": manifest_sha, "status": status, "error": error, **comparisons,
                  "completed_epoch": time.time(), "evidence_sha256": evidence,
                  "gate": "PASS" if status == "diagnostic_pass" else "STOP"}
    write_json(args.output / "completion.json", completion)
    return completion


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-inventory", action="store_true",
                        help="print a dependency lock; run under the original release interpreter")
    for name in ("frozen-root", "reference-root", "checkpoint", "budget-record", "runtime-lock", "output"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--policy-seed", type=int, choices=(30, 31, 32))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--stop-file", type=Path)
    parser.add_argument("--worker", choices=("baseline", "observed"), help=argparse.SUPPRESS)
    parser.add_argument("--manifest-sha256", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.runtime_inventory:
        print(json.dumps(runtime_identity(), indent=2))
        return 0
    for name in ("frozen_root", "reference_root", "checkpoint", "budget_record", "runtime_lock", "output", "policy_seed"):
        if getattr(args, name) is None:
            parser.error("--" + name.replace("_", "-") + " is required")
        if isinstance(getattr(args, name), Path):
            setattr(args, name, getattr(args, name).resolve())
    if args.worker:
        if not args.manifest_sha256:
            parser.error("internal worker requires --manifest-sha256")
        worker(args)
        return 0
    return 0 if run(args)["status"] == "diagnostic_pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
