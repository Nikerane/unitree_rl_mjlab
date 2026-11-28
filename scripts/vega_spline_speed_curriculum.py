"""Isolated bounded spline/speed curriculum pilot; fresh external/policy pair."""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
from pathlib import Path
import subprocess
import sys

from src.tasks.hammer.mdp.spline_curriculum import TASK, DISABLED_REWARDS
from scripts.vega_three_route_impact_campaign import _selector_preflight, _rollout_evidence

SPEED_BOUNDS = (1., 1.5)
SPEED_COST = .8493676
EXTERNAL_GOALS = (1., 1.25, 1.5)
EVALUATION_SEED = 20260930
EVALUATION_WORLDS = 384


def run_spec(index, *, iterations=100, worlds=1024):
    if isinstance(index, bool) or not isinstance(index, int) or index not in (0, 1):
        raise ValueError("array index must be 0 or 1")
    if (isinstance(iterations, bool) or not isinstance(iterations, int) or not 2 <= iterations <= 500
            or isinstance(worlds, bool) or not isinstance(worlds, int) or worlds < 1):
        raise ValueError("require 2..500 updates and positive worlds")
    return dict(speed_mode=("external", "policy")[index], seed=20, gain_mode="variable",
                iterations=iterations, worlds=worlds)


def training_config(spec):
    import mjlab.tasks  # noqa: F401
    import src.tasks  # noqa: F401
    from scripts.train import TrainConfig
    cfg = replace(TrainConfig.from_task(TASK), sampled_pd500=True,
                  sampled_pd500_gain_mode="variable", speed_bounds=SPEED_BOUNDS,
                  speed_cost=SPEED_COST, speed_mode=spec["speed_mode"], qualification_checkpoint=None)
    cfg.env.scene.num_envs = spec["worlds"]
    cfg.agent.seed, cfg.agent.max_iterations = spec["seed"], spec["iterations"]
    cfg.agent.resume = False
    cfg.agent.save_interval = max(1, min(25, spec["iterations"] - 1))
    cfg.agent.logger = "tensorboard"
    return cfg


def evaluation_command(checkpoint, output, speed_mode, *, smoke=False):
    if speed_mode not in ("external", "policy"):
        raise ValueError("evaluation mode must be external or policy")
    command = [sys.executable, "scripts/evaluate_impact_speed.py", "--task", TASK,
               "--checkpoint", str(checkpoint), "--speed-bounds", "1.0", "1.5",
               "--speed-cost", str(SPEED_COST), "--seed", str(EVALUATION_SEED),
               "--num-envs", "8" if smoke else str(EVALUATION_WORLDS),
               "--mode", "smoke" if smoke else speed_mode, "--output", str(output),
               "--device", "cuda:0", "--sampled-pd500", "--sampled-pd500-gain-mode", "variable",
               "--measurement-protocol", "common-window"]
    if not smoke:
        command.append("--contact-safety-summary")
    if not smoke and speed_mode == "external":
        command.extend(["--goals", *(str(value) for value in EXTERNAL_GOALS)])
    return command


def source_identity(root=None):
    """Hash actual source bytes, including dirty/new files; independent of Git."""
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    def payload_file(path):
        return (path.is_file() and not {"__pycache__", ".pytest_cache"}.intersection(path.parts)
                and path.suffix not in (".pyc", ".pyo", ".log", ".tmp", ".temp", ".swp", ".swo")
                and path.name != ".DS_Store" and not path.name.endswith("~"))
    files = sorted(path for folder in ("src", "scripts", "tests", "evaluation") for path in (root / folder).rglob("*")
                   if payload_file(path))
    files.extend(path for name in ("pyproject.toml", "pytest.ini") if (path := root / name).is_file())
    hashes = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(files)}
    assets = root.parent / "safe_impact_manipulation" / "hammer_z1_env" / "assets"
    hashes.update({"../safe_impact_manipulation/hammer_z1_env/assets/" + str(path.relative_to(assets)):
                   hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in sorted(assets.rglob("*")) if payload_file(path)})
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"sha256": digest, "files": hashes}


def require_smoke_pass(directory, identity):
    path = Path(directory) / "PASS"
    if not path.is_file():
        raise ValueError("both-mode smoke PASS is required before training")
    passed = json.loads(path.read_text())
    if (passed.get("task") != TASK or passed.get("modes") != ["external", "policy"]
            or passed.get("iterations") != 2 or passed.get("worlds") != 32):
        raise ValueError("smoke PASS does not identify the required two-mode 2-update/32-world smoke")
    if passed.get("source_identity") != identity:
        raise ValueError("source differs from the successful smoke")


def experiment_manifest(spec, identity, *, smoke=False):
    cfg = training_config(spec)
    packages = {}
    for name in ("torch", "mjlab", "mujoco", "warp-lang", "rsl-rl-lib"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = "not installed under this distribution name"
    return {
        "schema_version": "spline_speed_curriculum_pilot_v1", "task": TASK, **spec,
        "source_identity": identity, "python": sys.version, "packages": packages,
        "fresh_initialization": True, "checkpoint_transfer": "none",
        "reward_coefficients_status": "proposed experimental coefficients; not calibrated",
        "reward_coefficients": {name: term.weight for name, term in cfg.env.rewards.items()},
        "disabled_rewards": list(DISABLED_REWARDS),
        "path_cost": {"width_m": .01, "clamp_cost": 4., "coefficient": -.2,
                      "units": "per_second_before_reward_manager_dt", "zero_on_path": True},
        "progress": {"coefficient": 1., "maximum_episode_total": 1., "gate_width_m": .01},
        "accepted_first_strike": {"coefficient": 1., "maximum_episode_total": 1.,
                                  "requires_downward_speed": True, "endpoint_tolerance_m": .01},
        "speed_cost": {"coefficient": SPEED_COST, "bounds_mps": list(SPEED_BOUNDS),
                       "normalization": "min(((measured-goal)/0.5)^2,1); misses cost 1",
                       "unsaturated_cost_per_squared_mps_error": SPEED_COST / .5**2,
                       "dose_note": "narrower range changes absolute-error scaling despite same coefficient"},
        "termination_success_semantics": "accepted_contact_50ms_window_complete_not_nail_depth",
        "postcontact_training_window_s": .05,
        "reference": {"path_shape": "quintic", "overshoot_m": .02, "timing": "free_spatial",
                      "route_joint_positions_rad": cfg.env.events["reset_strike_route_joints"].params["route_joint_positions"]},
        "actions": {"dimensions": [6, 6, 1], "controller": "sampled_pd500_variable", "coupled_damping_C": 1.25},
        "safety": {name: {key: value for key, value in cfg.env.metrics[name].params.items() if key != "robot_cfg"}
                   for name in ("cat_soft", "substep_impulse")},
        "evaluation": {"task": TASK, "seed": EVALUATION_SEED, "worlds": 8 if smoke else EVALUATION_WORLDS,
                       "external_goals_mps": list(EXTERNAL_GOALS), "measurement_protocol": "common-window",
                       "physics_rate_all_six_joint_safety": not smoke, "reward_profile": "same_registered_task",
                       "assessment": ("short smoke: incomplete instrumentation/plumbing check; not a safety assessment"
                                      if smoke else "complete common-window speed/path and six-joint safety assessment")},
    }


def stratify_results(rows):
    """Pure spline × selected-goal bands, retaining misses and censored attempts."""
    edges = (1., 7/6, 4/3, 1.5)
    groups = {f"{route}/{band}": [] for route in ("R-", "R0", "R+") for band in ("low", "mid", "high")}
    for row in rows:
        if row.get("episode") != 0:
            continue
        route = {-1: "R-", 0: "R0", 1: "R+"}.get(row.get("route_sign"))
        goal = row.get("goal_mps")
        if route is None or not isinstance(goal, (int, float)) or not math.isfinite(goal) or not 1. <= goal <= 1.5:
            raise ValueError("first-episode strata require route and selected goal within pilot bounds")
        band = "low" if goal < edges[1] else "mid" if goal < edges[2] else "high"
        groups[f"{route}/{band}"].append(row)

    def finite(value):
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

    def safety_flags(timing):
        if not isinstance(timing, dict) or timing.get("schema_version") != "contact_safety_timing_v1":
            return None
        count, onset, dt = (timing.get(name) for name in ("sample_count", "accepted_contact_sample", "physics_dt_s"))
        if (type(count) is not int or type(onset) is not int or onset < 1
                or not finite(dt) or dt <= 0 or not math.isfinite(.05 / dt)
                or count < onset + math.ceil(.05 / dt) - 1):
            return None
        velocity, load = timing.get("joint_velocity"), timing.get("joint_load")
        if not isinstance(velocity, dict) or not isinstance(load, dict):
            return None
        names = velocity.get("joint_names")
        if (not isinstance(names, list) or len(names) != 6
                or not all(isinstance(name, str) and name for name in names)
                or len(set(names)) != 6 or names != load.get("joint_names")):
            return None
        limit, caps = velocity.get("limit_rad_s"), load.get("caps_nms")
        if (not finite(limit) or limit <= 0 or not isinstance(caps, list)
                or len(caps) != 6 or not all(finite(cap) and cap > 0 for cap in caps)):
            return None
        flags = []
        for channel, peak_key, thresholds in ((velocity, "peak_abs_rad_s", [limit] * 6),
                                              (load, "peak_nms", caps)):
            peaks, crossings = channel.get(peak_key), channel.get("first_crossing_sample")
            if (not isinstance(peaks, list) or len(peaks) != 6
                    or not all(finite(peak) and peak >= 0 for peak in peaks)
                    or not isinstance(crossings, list) or len(crossings) != 6):
                return None
            for peak, cap, crossing in zip(peaks, thresholds, crossings):
                if crossing is not None and (type(crossing) is not int or not 1 <= crossing <= count):
                    return None
                if (crossing is not None) != (peak > cap):
                    return None
                flags.append(crossing is not None)
        return flags

    strata = {}
    for key, attempts in groups.items():
        successes = unknown = 0
        speeds, errors = [], []
        crossings = {"joint_velocity": [0]*6, "joint_load": [0]*6}
        observed = 0
        for row in attempts:
            measured = row.get("measured_mps")
            speed_ok = bool(row.get("hit")) and finite(measured)
            if speed_ok:
                speeds.append(measured)
                errors.append(abs(measured - row["goal_mps"]))
            measurement = row.get("measurement", {})
            path = measurement.get("precontact_path", {})
            window_complete = measurement.get("common_window", {}).get("window_complete") is True
            timing = row.get("contact_safety_timing")
            flags = safety_flags(timing)
            if flags is not None:
                for offset, channel in enumerate(crossings):
                    crossings[channel] = [n + int(crossed) for n, crossed in zip(crossings[channel], flags[offset*6:(offset+1)*6])]
                observed += 1
            safety_known = flags is not None and row.get("complete") is True and window_complete
            unknown += int(not safety_known)
            rms, maximum, coverage = path.get("observed_bin_rms_m"), path.get("observed_bin_max_m"), path.get("coverage")
            path_ok = finite(rms) and finite(maximum) and coverage == 1. and rms <= .005 and maximum <= .01
            successes += int(safety_known and not any(flags) and speed_ok and abs(measured-row["goal_mps"]) <= .1 and path_ok)
        n = len(attempts)
        hits = sum(bool(row.get("hit")) for row in attempts)
        strata[key] = {"attempts": n, "hits": hits, "misses": n-hits,
            "censored_attempts": sum(row.get("complete") is not True or row.get("measurement", {}).get("common_window", {}).get("window_complete") is not True for row in attempts),
            "joint_safety_unknown": unknown, "physics_safety_observed_attempts": observed,
            "per_joint_crossing_attempts": crossings, "speed_observed_attempts": len(speeds),
            "selected_goal_mean_mps": sum(row["goal_mps"] for row in attempts)/n if n else None,
            "achieved_speed_mean_mps": sum(speeds)/len(speeds) if speeds else None,
            "absolute_speed_error_mean_mps": sum(errors)/len(errors) if errors else None,
            "composite_successes": successes, "composite_success_rate": successes/n if n else None}
    return {"speed_band_edges_mps": list(edges), "band_semantics": "selected episode goal; left-inclusive, final upper edge inclusive",
            "thresholds": {"path_bin_rms_m": .005, "path_max_m": .01, "coverage": 1., "absolute_speed_error_mps": .1},
            "status": "provisional diagnostic, not calibrated certification",
            "denominator_semantics": "all first-episode attempts; misses/censored retained; safety unknown without complete window and all-six physics evidence",
            "strata": strata}


def train_and_evaluate(spec, output, *, smoke=False):
    import torch
    from scripts.train import run_train
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    identity = source_identity()
    manifest = experiment_manifest(spec, identity, smoke=smoke)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    train_dir = output / "train"
    run_train(TASK, training_config(spec), train_dir)
    checkpoint = train_dir / f"model_{spec['iterations']-1}.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"missing expected checkpoint {checkpoint}")
    selector = _selector_preflight(checkpoint, spec, task=TASK, speed_bounds=SPEED_BOUNDS,
        speed_cost=SPEED_COST, config_builder=training_config)
    rollout = _rollout_evidence(checkpoint, spec, train_dir / "model_0.pt", speed_bounds=SPEED_BOUNDS)
    eval_dir = output / "eval-common-window"
    subprocess.run(evaluation_command(checkpoint, eval_dir, spec["speed_mode"], smoke=smoke), check=True)
    rows = [json.loads(line) for line in (eval_dir / "episodes.jsonl").read_text().splitlines()]
    strata = stratify_results(rows)
    (output / "strata.json").write_text(json.dumps(strata, indent=2, allow_nan=False) + "\n")
    if source_identity() != identity:
        raise ValueError("source changed during run")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    contract = (payload.get("infos") or {}).get("impact_speed_contract")
    if not isinstance(contract, dict) or contract.get("reward_profile", {}).get("name") != "bounded_spline_speed_v1":
        raise ValueError("saved checkpoint lacks exact curriculum runtime identity")
    manifest["runtime_contract"] = contract
    manifest["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    result = {**spec, "task": TASK, "smoke": smoke, "fresh_initialization": True,
              "checkpoint_sha256": manifest["checkpoint_sha256"], "iteration": payload.get("iter"),
              "strict_reload": selector, "training_selector_telemetry": rollout,
              "evaluation": "incomplete_plumbing_smoke_safety_unassessed" if smoke else "completed"}
    (output / "completion.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("SPLINE_CURRICULUM_RUN_COMPLETED", json.dumps(result), flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("smoke", "train"), required=True)
    parser.add_argument("--index", type=int)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--smoke-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    identity = source_identity()
    if args.phase == "smoke":
        args.output.mkdir(parents=True, exist_ok=False)
        for index in (0, 1):
            spec = run_spec(index, iterations=2, worlds=32)
            train_and_evaluate(spec, args.output / spec["speed_mode"], smoke=True)
        if source_identity() != identity:
            raise ValueError("source changed during smoke")
        passed = dict(task=TASK, modes=["external", "policy"], iterations=2, worlds=32, source_identity=identity)
        (args.output / "PASS").write_text(json.dumps(passed, indent=2) + "\n")
    else:
        if args.index is None or args.smoke_dir is None:
            parser.error("train requires --index and --smoke-dir")
        require_smoke_pass(args.smoke_dir, identity)
        train_and_evaluate(run_spec(args.index, iterations=args.iterations), args.output)


if __name__ == "__main__":
    main()
