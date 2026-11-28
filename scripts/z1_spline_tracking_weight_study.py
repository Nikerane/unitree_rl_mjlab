"""Bounded, matched screen of the Z1 spline-path reward coefficient."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from scripts.vega_spline_overnight import training_timings, write_json
from scripts.vega_spline_speed_curriculum import source_identity
from src.tasks.hammer.config.z1.spline_path_weight_cfg import TASKS, WEIGHTS

VARIANTS = ("1x", "5x", "20x")
SEEDS = (33, 34, 35)
BOUNDS = (1.0, 1.5)
SPEED_COST = 0.8493676
MAX_UPDATES = 250
CAMPAIGN_BUDGET_SECONDS = 3 * 3600
TRAINING_RESERVE_SECONDS = 2 * 3600
MAX_CONCURRENT_CELLS = 9
QUEUE_WAIT_RESERVE_SECONDS = 1800


def run_spec(index: int, *, iterations: int = MAX_UPDATES, worlds: int = 1024) -> dict:
    if type(index) is not int or index not in range(len(VARIANTS) * len(SEEDS)):
        raise ValueError("cell index must be 0..8")
    if type(iterations) is not int or not 2 <= iterations <= MAX_UPDATES:
        raise ValueError("require 2..250 updates")
    if type(worlds) is not int or worlds < 1:
        raise ValueError("worlds must be positive")
    variant = VARIANTS[index % len(VARIANTS)]
    seed = SEEDS[index // len(VARIANTS)]
    return dict(variant=variant, task=TASKS[variant], seed=seed, worlds=worlds,
                iterations=iterations, spline_path_weight=WEIGHTS[variant],
                speed_mode="policy", gain_mode="variable", fresh_initialization=True)


def training_config(spec: dict):
    import src.tasks  # noqa: F401
    from scripts.train import TrainConfig

    cfg = replace(TrainConfig.from_task(spec["task"]), sampled_pd500=True,
                  sampled_pd500_gain_mode="variable", speed_bounds=BOUNDS,
                  speed_cost=SPEED_COST, speed_mode="policy",
                  qualification_checkpoint=None, enable_nan_guard=True)
    if cfg.env.rewards["spline_path_cost"].weight != spec["spline_path_weight"]:
        raise ValueError("registered task path-weight contract differs from the cell")
    cfg.env.scene.num_envs = spec["worlds"]
    cfg.agent.seed = spec["seed"]
    cfg.agent.max_iterations = spec["iterations"]
    cfg.agent.resume = False
    cfg.agent.save_interval = 1
    cfg.agent.logger = "tensorboard"
    return cfg


def checkpoint_indices(updates: int) -> tuple[int, ...]:
    if type(updates) is not int or not 2 <= updates <= MAX_UPDATES:
        raise ValueError("require 2..250 updates")
    return tuple(sorted({0, updates - 1, *[n - 1 for n in (100, 250) if n <= updates]}))


def budget_estimate(update_seconds, *, initialization_s_per_cell: float,
                    evaluation_96_s_per_cell: float, evaluation_384_s_per_cell: float,
                    backup_s: float, concurrent_cells: int = MAX_CONCURRENT_CELLS) -> dict:
    values = [*update_seconds, initialization_s_per_cell,
              evaluation_96_s_per_cell, evaluation_384_s_per_cell, backup_s]
    if (len(update_seconds) != len(VARIANTS)
            or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in values)
            or min(update_seconds) <= 0 or min(evaluation_96_s_per_cell, evaluation_384_s_per_cell) <= 0):
        raise ValueError("three positive arm timings, positive cohort timings and finite overheads required")
    if type(concurrent_cells) is not int or not 1 <= concurrent_cells <= MAX_CONCURRENT_CELLS:
        raise ValueError("concurrency must stay within the approved GPU cap")
    waves = math.ceil(len(VARIANTS) * len(SEEDS) / concurrent_cells)
    training = max(update_seconds) * 1.25 * MAX_UPDATES * waves
    initialization = 2 * initialization_s_per_cell * waves
    evaluation = (evaluation_96_s_per_cell + evaluation_384_s_per_cell) * waves * 1.25
    total = training + initialization + evaluation + backup_s + QUEUE_WAIT_RESERVE_SECONDS
    # Monolithic cells retain their GPU through evaluation; later training
    # waves wait for all prior waves to release a slot.
    prior_wave_evaluation = evaluation * (waves - 1) / waves
    last_training_completion = training + initialization + prior_wave_evaluation
    training_deadline_projection = last_training_completion + QUEUE_WAIT_RESERVE_SECONDS
    return dict(cells=len(VARIANTS) * len(SEEDS), waves=waves,
                max_concurrent_gpus=concurrent_cells, max_updates=MAX_UPDATES,
                training_seconds=training, initialization_seconds=initialization,
                evaluation_seconds=evaluation, backup_seconds=backup_s,
                queue_wait_reserve_seconds=QUEUE_WAIT_RESERVE_SECONDS,
                wall_seconds=total, wall_budget_seconds=CAMPAIGN_BUDGET_SECONDS,
                training_reserve_seconds=TRAINING_RESERVE_SECONDS,
                prior_wave_evaluation_seconds=prior_wave_evaluation,
                last_training_completion_seconds=last_training_completion,
                training_deadline_projection_seconds=training_deadline_projection,
                throughput_margin=1.25,
                feasible=(training_deadline_projection <= TRAINING_RESERVE_SECONDS
                          and total <= CAMPAIGN_BUDGET_SECONDS))


def evaluation_command(spec: dict, checkpoint, output, updates: int, *, smoke: bool = False) -> list[str]:
    if smoke:
        worlds, seed, mode = 8, 20261010, "smoke"
    elif updates == 100:
        worlds, seed, mode = 96, 20261011, "policy"
    elif updates == 250:
        worlds, seed, mode = 384, 20261012, "policy"
    else:
        raise ValueError("evaluation is defined only at 100 and 250 updates")
    command = [sys.executable, "scripts/evaluate_impact_speed.py", "--task", spec["task"],
               "--checkpoint", str(checkpoint), "--speed-bounds", str(BOUNDS[0]), str(BOUNDS[1]),
               "--speed-cost", str(SPEED_COST), "--seed", str(seed), "--num-envs", str(worlds),
               "--mode", mode, "--output", str(output), "--device", "cuda:0",
               "--sampled-pd500", "--sampled-pd500-gain-mode", "variable",
               "--measurement-protocol", "common-window"]
    if not smoke:
        command.append("--contact-safety-summary")
        command.append("--balanced-routes")
    return command


def require_gates(root: Path, identity: dict) -> None:
    if (root / "STOP.json").exists():
        raise RuntimeError("campaign stopped after an integrity or numerical failure")
    startup = json.loads((root / "STARTUP_PASS.json").read_text())
    qualification = json.loads((root / "QUALIFICATION_PASS.json").read_text())
    if startup.get("gate") != "PASS" or startup.get("source_identity") != identity:
        raise ValueError("source-matched startup diagnostic pass required")
    if (qualification.get("gate") != "PASS" or qualification.get("source_identity") != identity
            or qualification.get("variants") != list(VARIANTS)
            or qualification.get("budget_estimate", {}).get("feasible") is not True
            or qualification.get("max_concurrent_gpus") != MAX_CONCURRENT_CELLS):
        raise ValueError("source-matched weight qualification and feasible budget required")
    budget = qualification["budget_estimate"]
    expected_budget = {
        "cells": len(VARIANTS) * len(SEEDS), "max_updates": MAX_UPDATES,
        "max_concurrent_gpus": MAX_CONCURRENT_CELLS,
        "wall_budget_seconds": CAMPAIGN_BUDGET_SECONDS,
        "training_reserve_seconds": TRAINING_RESERVE_SECONDS,
    }
    if any(budget.get(key) != value for key, value in expected_budget.items()):
        raise ValueError("qualification budget contract differs")
    for key, limit in (("training_deadline_projection_seconds", TRAINING_RESERVE_SECONDS),
                       ("wall_seconds", CAMPAIGN_BUDGET_SECONDS)):
        seconds = budget.get(key)
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or not 0 < seconds <= limit:
            raise ValueError("qualification budget exceeds its fixed deadline")
    evidence = qualification.get("evidence_sha256", {})
    required = {f"smoke/{arm}/completion.json" for arm in VARIANTS}
    required |= {f"benchmark/{arm}/completion.json" for arm in VARIANTS}
    required |= {f"evaluation-benchmark/{arm}/timing.json" for arm in VARIANTS}
    required |= {f"evaluation384-benchmark/{arm}/timing.json" for arm in VARIANTS}
    required |= {"PRETRAINING_GATES_PASS.json", "startup/manifest.json",
                 "qualification-tests.xml", "fixed-trajectory-audit.json"}
    if not required.issubset(evidence):
        raise ValueError("qualification evidence manifest is incomplete")
    contents = {}
    for relative, expected in evidence.items():
        path = root / relative
        if root.resolve() not in path.resolve().parents:
            raise ValueError(f"qualification evidence changed or escapes campaign: {relative}")
        contents[relative] = path.read_bytes()
        if hashlib.sha256(contents[relative]).hexdigest() != expected:
            raise ValueError(f"qualification evidence changed or escapes campaign: {relative}")
    pretraining = json.loads(contents["PRETRAINING_GATES_PASS.json"])
    if pretraining.get("gate") != "PASS" or pretraining.get("source_identity") != identity["sha256"]:
        raise ValueError("source-matched pretraining pass required")
    for arm in VARIANTS:
        for phase, attempts in (("evaluation-benchmark", 96), ("evaluation384-benchmark", 384)):
            timing = json.loads(contents[f"{phase}/{arm}/timing.json"])
            seconds = timing.get("seconds")
            if (timing.get("variant") != arm or timing.get("attempts") != attempts
                    or timing.get("source_identity") != identity
                    or type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0):
                raise ValueError(f"{arm}: source-matched {attempts}-attempt cohort timing required")


def campaign_start(root: Path) -> float:
    record = json.loads((root / "campaign-start.json").read_text())
    if (record.get("budget_seconds") != CAMPAIGN_BUDGET_SECONDS
            or record.get("training_reserve_seconds") != TRAINING_RESERVE_SECONDS
            or record.get("clock_origin") != "first_training_Slurm_allocation"):
        raise ValueError("weight-study campaign clock contract drift")
    epoch = record.get("epoch")
    if type(epoch) not in (int, float) or not math.isfinite(epoch) or not 0 < epoch <= time.time():
        raise ValueError("campaign clock epoch must be finite, positive and no later than now")
    return float(epoch)


class TrainingBudgetReached(RuntimeError):
    pass


class CampaignStopped(RuntimeError):
    pass


def require_campaign_running(campaign):
    if campaign is not None and (campaign / "STOP.json").exists():
        raise CampaignStopped("campaign stopped; preserve evidence")


def run_evaluation(command, *, campaign=None, start=None):
    def remaining_time():
        require_campaign_running(campaign)
        remaining = None if start is None else CAMPAIGN_BUDGET_SECONDS - (time.time() - start)
        if remaining is not None and remaining <= 0:
            raise subprocess.TimeoutExpired(command, CAMPAIGN_BUDGET_SECONDS)
        return remaining

    remaining_time()
    process = subprocess.Popen(command)
    try:
        while True:
            remaining = remaining_time()
            try:
                code = process.wait(timeout=1.0 if remaining is None else min(1.0, remaining))
            except subprocess.TimeoutExpired:
                continue
            remaining_time()
            if code:
                raise subprocess.CalledProcessError(code, command)
            return
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


@contextmanager
def bounded_checkpoint_saves(indices, start=None, campaign=None):
    from src.tasks.hammer.rl.runner import HammerOnPolicyRunner

    original = HammerOnPolicyRunner.save

    def save(runner, path, infos=None):
        require_campaign_running(campaign)
        match = re.fullmatch(r"model_(\d+)\.pt", Path(path).name)
        if match is None:
            raise ValueError("unexpected checkpoint filename")
        if int(match.group(1)) in indices:
            original(runner, path, infos)
        if start is not None and time.time() - start >= TRAINING_RESERVE_SECONDS:
            raise TrainingBudgetReached("weight-study training reserve reached")

    HammerOnPolicyRunner.save = save
    try:
        yield
    finally:
        HammerOnPolicyRunner.save = original


def run_cell(spec: dict, output: Path, *, smoke: bool = False, benchmark: bool = False,
             campaign: Path | None = None) -> None:
    import torch
    from scripts.train import run_train
    from scripts.vega_three_route_impact_campaign import _selector_preflight

    output.mkdir(parents=True, exist_ok=False)
    identity = source_identity()
    start = None if smoke or benchmark else campaign_start(campaign)
    write_json(output / "manifest.json", {**spec, "source_identity": identity,
        "speed_bounds_mps": BOUNDS, "speed_cost": SPEED_COST,
        "checkpoint_updates": [2] if smoke else [] if benchmark else [100, 250],
        "evaluation_cohorts": {"intermediate": {"seed": 20261011, "attempts": 96},
                               "final": {"seed": 20261012, "attempts": 384}},
        "campaign_start_epoch": start, "campaign_budget_seconds": CAMPAIGN_BUDGET_SECONDS})
    if start is not None and (time.time() - start >= TRAINING_RESERVE_SECONDS
                              or time.time() - start >= CAMPAIGN_BUDGET_SECONDS):
        write_json(output / "completion.json", {**spec, "status": "budget_not_started",
            "source_identity": identity, "training_seconds": 0, "training_only_timings": [],
            "checkpoints": []})
        return
    began = time.time()
    train_dir = output / "train"
    budget_hit = False
    try:
        with bounded_checkpoint_saves(checkpoint_indices(spec["iterations"]), start, campaign):
            run_train(spec["task"], training_config(spec), train_dir)
    except TrainingBudgetReached:
        budget_hit = True
    training_seconds = time.time() - began
    timings = training_timings(train_dir)
    checkpoints = []
    eval_updates = [] if benchmark else [spec["iterations"]] if smoke else [100, 250]
    for updates in eval_updates:
        require_campaign_running(campaign)
        checkpoint = train_dir / f"model_{updates - 1}.pt"
        if not checkpoint.is_file():
            continue
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if payload.get("iter") != updates - 1:
            raise ValueError("checkpoint completed-update identity differs")
        contract = (payload.get("infos") or {}).get("impact_speed_contract")
        if not isinstance(contract, dict):
            raise ValueError("impact-speed checkpoint contract missing")
        reload = _selector_preflight(checkpoint, spec, task=spec["task"],
            speed_bounds=BOUNDS, speed_cost=SPEED_COST, config_builder=training_config)
        remaining = None if start is None else CAMPAIGN_BUDGET_SECONDS - (time.time() - start)
        if remaining is not None and remaining <= 0:
            break
        eval_began = time.time()
        try:
            run_evaluation(evaluation_command(spec, checkpoint, output / f"eval-{updates}", updates,
                                               smoke=smoke), campaign=campaign, start=start)
        except subprocess.TimeoutExpired:
            write_json(output / f"eval-{updates}-budget-incomplete.json",
                       dict(completed_updates=updates, reason="campaign wall budget", censored=True,
                            partial_evaluation_directory=str(output / f"eval-{updates}")))
            break
        except CampaignStopped:
            write_json(output / f"eval-{updates}-stopped-incomplete.json",
                       dict(completed_updates=updates, reason="shared campaign STOP", censored=True,
                            partial_evaluation_directory=str(output / f"eval-{updates}")))
            raise
        checkpoints.append(dict(completed_updates=updates,
            checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            runtime_contract=contract, strict_reload=reload,
            evaluation_seconds=time.time() - eval_began))
    if source_identity() != identity:
        raise ValueError("source/assets changed during weight-study cell")
    if smoke and len(checkpoints) != 1:
        raise ValueError("weight arm smoke failed checkpoint reload or evaluation")
    if benchmark and len(timings) != spec["iterations"]:
        raise ValueError("weight arm benchmark timing incomplete")
    status = "smoke_pass" if smoke else "benchmark_pass" if benchmark else (
        "completed" if len(checkpoints) == 2 else "budget_incomplete")
    write_json(output / "completion.json", {**spec, "status": status, "source_identity": identity,
        "training_seconds": training_seconds, "training_only_timings": timings,
        "initialization_and_save_seconds": training_seconds - sum(item["total_s"] for item in timings),
        "training_budget_hit": budget_hit, "checkpoints": checkpoints})


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("smoke", "benchmark", "train"), required=True)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--campaign", type=Path, required=True)
    args = parser.parse_args(argv)
    root = args.campaign
    smoke, benchmark = args.phase == "smoke", args.phase == "benchmark"
    spec = None
    try:
        if benchmark:
            arm = VARIANTS[args.index] if args.index in range(len(VARIANTS)) else None
            if arm is None:
                raise ValueError("benchmark index must be 0..2")
            spec = run_spec(VARIANTS.index(arm), iterations=5, worlds=1024)
        else:
            spec = run_spec(args.index, iterations=2 if smoke else MAX_UPDATES,
                            worlds=32 if smoke else 1024)
        if args.phase == "train":
            require_gates(root, source_identity())
        output = root / ("smoke" if smoke else "benchmark" if benchmark else "runs") / (
            spec["variant"] if smoke or benchmark else f"{spec['variant']}-seed{spec['seed']}")
        run_cell(spec, output, smoke=smoke, benchmark=benchmark, campaign=root)
    except Exception as exc:
        try:
            fd = os.open(root / "STOP.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            pass
        else:
            with os.fdopen(fd, "w") as stream:
                json.dump({"epoch": time.time(), "variant": spec["variant"] if spec else None,
                           "seed": spec["seed"] if spec else None, "index": args.index, "phase": args.phase,
                           "error_type": type(exc).__name__, "error": str(exc)}, stream)
        raise


if __name__ == "__main__":
    main()
