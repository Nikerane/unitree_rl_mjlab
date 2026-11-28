"""Fresh, isolated Z1 startup-learning matrix; previous campaigns stay immutable."""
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

VARIANTS = ('O-long', 'A', 'N', 'R')
BOUNDS = (1., 1.5)
COST = .8493676
BUDGET_SECONDS = 12 * 3600
TRAINING_SECONDS = 10 * 3600


def run_spec(index, *, iterations=1000, worlds=1024):
    if type(index) is not int or index not in range(12):
        raise ValueError('cell index must be 0..11')
    if type(iterations) is not int or not 2 <= iterations <= 1000:
        raise ValueError('require 2..1000 updates')
    if type(worlds) is not int or worlds < 1:
        raise ValueError('worlds must be positive')
    return dict(variant=VARIANTS[index % 4], seed=30 + index // 4,
                worlds=worlds, iterations=iterations, speed_mode='policy',
                gain_mode='variable', fresh_initialization=True)


def tasks():
    import src.tasks  # noqa: F401
    from src.tasks.hammer.mdp.spline_learning_variants import TASKS
    return TASKS


def training_config(spec):
    from scripts.train import TrainConfig
    cfg = replace(TrainConfig.from_task(tasks()[spec['variant']]),
                  sampled_pd500=True, sampled_pd500_gain_mode='variable',
                  speed_bounds=BOUNDS, speed_cost=COST, speed_mode='policy',
                  qualification_checkpoint=None, enable_nan_guard=True)
    cfg.env.scene.num_envs = spec['worlds']
    cfg.agent.seed = spec['seed']
    cfg.agent.max_iterations = spec['iterations']
    cfg.agent.resume = False
    cfg.agent.save_interval = 1
    cfg.agent.logger = 'tensorboard'
    return cfg


def checkpoint_indices(updates):
    if type(updates) is not int or not 2 <= updates <= 1000:
        raise ValueError('require 2..1000 updates')
    return tuple(sorted({0, updates - 1, *[n - 1 for n in (100, 250, 500, 1000) if n <= updates]}))


def budget_estimate(update_seconds, *, initialization_s, evaluation_s_per_cell, backup_s,
                    cell_count=11, concurrent_cells=11):
    values = [*update_seconds, initialization_s, evaluation_s_per_cell, backup_s]
    if len(update_seconds) != 4 or any(not isinstance(v, (int, float))
            or not math.isfinite(v) or v < 0 for v in values) or min(update_seconds) <= 0:
        raise ValueError('four positive arm timings and finite nonnegative overheads required')
    if type(cell_count) is not int or cell_count < 1 or type(concurrent_cells) is not int or concurrent_cells < 1:
        raise ValueError('cell and concurrency counts must be positive integers')
    waves = math.ceil(cell_count / concurrent_cells)
    training = max(update_seconds) * 1.25 * 1000 * waves
    wall = training + 2 * initialization_s * waves + evaluation_s_per_cell * waves + backup_s
    return dict(training_seconds=training, wall_seconds=wall,
                feasible=wall <= BUDGET_SECONDS and training + 2 * initialization_s * waves <= TRAINING_SECONDS,
                throughput_margin=1.25, concurrent_cells=concurrent_cells, waves=waves,
                initialization_s=initialization_s, evaluation_s_per_cell=evaluation_s_per_cell,
                backup_s=backup_s, queue_wait_margin_s=max(0., BUDGET_SECONDS-wall))


class TrainingBudgetReached(RuntimeError):
    pass


def campaign_start(root):
    path = root / 'campaign-start.json'
    if not path.exists():
        raise RuntimeError('Slurm allocation clock required before main payload setup')
    for _ in range(100):
        try:
            record = json.loads(path.read_text())
            if (record['budget_seconds'] != BUDGET_SECONDS or
                    record.get('clock_origin') != 'first_training_Slurm_allocation' or
                    record.get('training_reserve_seconds') != TRAINING_SECONDS):
                raise RuntimeError('campaign budget contract drift')
            return record['epoch']
        except json.JSONDecodeError:
            time.sleep(.05)
    raise RuntimeError('campaign clock record incomplete')


@contextmanager
def bounded_checkpoint_saves(indices, start=None, campaign=None):
    from src.tasks.hammer.rl.runner import HammerOnPolicyRunner
    original = HammerOnPolicyRunner.save

    def save(runner, path, infos=None):
        if campaign is not None and (campaign / 'STOP.json').exists():
            raise RuntimeError('campaign stopped; preserve evidence')
        match = re.fullmatch(r'model_(\d+)\.pt', Path(path).name)
        if match is None:
            raise ValueError('unexpected checkpoint filename')
        if int(match.group(1)) in indices:
            original(runner, path, infos)
        if start is not None and time.time() - start >= TRAINING_SECONDS:
            raise TrainingBudgetReached('training reserve deadline reached')

    HammerOnPolicyRunner.save = save
    try:
        yield
    finally:
        HammerOnPolicyRunner.save = original


def evaluation_command(spec, checkpoint, output, updates, *, smoke=False):
    final = updates == 1000
    command = [sys.executable, 'scripts/evaluate_impact_speed.py', '--task', tasks()[spec['variant']],
               '--checkpoint', str(checkpoint), '--speed-bounds', '1.0', '1.5', '--speed-cost', str(COST),
               '--seed', str(20261012 if final else 20261011), '--num-envs', str(8 if smoke else 384 if final else 96),
               '--mode', 'smoke' if smoke else 'policy', '--output', str(output), '--device', 'cuda:0',
               '--sampled-pd500', '--sampled-pd500-gain-mode', 'variable',
               '--measurement-protocol', 'common-window']
    if not smoke:
        command += ['--balanced-routes', '--contact-safety-summary']
    return command


def require_gates(root, identity):
    if (root / 'STOP.json').exists():
        raise RuntimeError('campaign has STOP record')
    for name in ('STARTUP_PASS.json', 'QUALIFICATION_PASS.json'):
        record = json.loads((root / name).read_text())
        if record.get('gate') != 'PASS' or record.get('source_identity') != identity:
            raise ValueError(f'{name}: identity-matched gate required')
        if name == 'QUALIFICATION_PASS.json' and (
                record.get('variants') != list(VARIANTS) or
                record.get('budget_estimate', {}).get('feasible') is not True or
                record.get('max_concurrent_gpus') != 11):
            raise ValueError('qualification lacks full matrix and feasible budget')
    for arm in VARIANTS:
        record = json.loads((root / 'smoke' / arm / 'completion.json').read_text())
        if (record.get('status') != 'smoke_pass' or record.get('source_identity') != identity
                or record.get('variant') != arm or record.get('iterations') != 2 or record.get('worlds') != 32
                or len(record.get('checkpoints', [])) != 1):
            raise ValueError(f'{arm}: smoke missing or mismatched')
        benchmark = json.loads((root / 'benchmark' / arm / 'completion.json').read_text())
        timing = benchmark.get('training_only_timings', [])
        if (benchmark.get('status') != 'benchmark_pass' or benchmark.get('source_identity') != identity
                or benchmark.get('variant') != arm or benchmark.get('worlds') != 1024
                or benchmark.get('iterations') != 5 or len(timing) != 5
                or any(not math.isfinite(v['total_s']) or v['total_s'] <= 0 for v in timing)):
            raise ValueError(f'{arm}: full-scale throughput evidence missing or mismatched')
        evaluation = json.loads((root / 'evaluation-benchmark' / arm / 'timing.json').read_text())
        if (evaluation.get('variant') != arm or evaluation.get('attempts') != 96
                or evaluation.get('source_identity') != identity
                or not isinstance(evaluation.get('seconds'), (int, float))
                or not math.isfinite(evaluation['seconds']) or evaluation['seconds'] <= 0):
            raise ValueError(f'{arm}: matched evaluation throughput evidence missing')
    qualification = json.loads((root / 'QUALIFICATION_PASS.json').read_text())
    evidence = qualification.get('evidence_sha256', {})
    required = {f'{phase}/{arm}/completion.json' for phase in ('smoke', 'benchmark') for arm in VARIANTS}
    required |= {'startup-final-O21/manifest.json', 'qualification-tests.xml'}
    required |= {f'evaluation-benchmark/{arm}/timing.json' for arm in VARIANTS}
    if not required.issubset(evidence):
        raise ValueError('qualification lacks immutable startup/reload/benchmark evidence')
    for relative, expected in evidence.items():
        path = root / relative
        if path.resolve().parent != root.resolve() and root.resolve() not in path.resolve().parents:
            raise ValueError('qualification evidence path escapes campaign')
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'qualification evidence changed: {relative}')
    startup = json.loads((root / 'startup-final-O21' / 'manifest.json').read_text())
    if (startup.get('gate') != 'PASS' or startup.get('source_identity_before') != identity['sha256']
            or startup.get('source_identity_after') != identity['sha256']
            or startup.get('reset_and_gains_matched') is not True
            or startup.get('checkpoint_sha256') != '58f515120986b054a476a9700db71ed79c4f63ad9088dd5839919db3ac6a6745'):
        raise ValueError('startup gate does not bind final O checkpoint and frozen source')
    import xml.etree.ElementTree as ET
    cases = list(ET.parse(root / 'qualification-tests.xml').iter('testcase'))
    if not cases or any(case.find('failure') is not None or case.find('error') is not None for case in cases):
        raise ValueError('qualification regression/reload tests did not pass')
    if not any(case.get('name') == 'test_live_learning_contracts_save_reload_only_own_arm_and_reject_semantic_drift' for case in cases):
        raise ValueError('qualification omitted live own/cross-contract reload test')


def run_cell(spec, output, *, smoke=False, benchmark=False, campaign=None):
    import torch
    from scripts.train import run_train
    from scripts.vega_three_route_impact_campaign import _selector_preflight
    output.mkdir(parents=True, exist_ok=False)
    identity = source_identity()
    start = None if smoke or benchmark else campaign_start(campaign)
    write_json(output / 'manifest.json', {**spec, 'source_identity': identity,
               'bounds_mps': BOUNDS, 'speed_cost': COST, 'task': tasks()[spec['variant']],
               'checkpoint_updates': [100, 250, 500, 1000], 'campaign_start_epoch': start,
               'budget_hours': 12, 'evaluation_cohorts': {'intermediate': {'seed': 20261011, 'attempts': 96},
                                                        'final': {'seed': 20261012, 'attempts': 384}}})
    if start is not None and time.time() - start >= TRAINING_SECONDS:
        write_json(output / 'completion.json', {**spec, 'status': 'budget_not_started',
                   'source_identity': identity, 'checkpoints': []})
        return
    began = time.time()
    train_dir = output / 'train'
    budget_hit = False
    try:
        with bounded_checkpoint_saves(checkpoint_indices(spec['iterations']), start, campaign):
            run_train(tasks()[spec['variant']], training_config(spec), train_dir)
    except TrainingBudgetReached:
        budget_hit = True
    training_seconds = time.time() - began
    timings = training_timings(train_dir)
    checkpoints = []
    for updates in ([] if benchmark else [spec['iterations']] if smoke else [100, 250, 500, 1000]):
        checkpoint = train_dir / f'model_{updates-1}.pt'
        if not checkpoint.exists():
            continue
        payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if payload.get('iter') != updates - 1:
            raise ValueError('checkpoint completed-update identity differs')
        contract = (payload.get('infos') or {}).get('impact_speed_contract')
        if not isinstance(contract, dict):
            raise ValueError('checkpoint contract missing')
        reload_began = time.time()
        reload = _selector_preflight(checkpoint, spec, task=tasks()[spec['variant']],
                                    speed_bounds=BOUNDS, speed_cost=COST, config_builder=training_config)
        reload_seconds = time.time() - reload_began
        remaining = None if start is None else BUDGET_SECONDS - (time.time() - start)
        if remaining is not None and remaining <= 0:
            break
        eval_began = time.time()
        try:
            subprocess.run(evaluation_command(spec, checkpoint, output / f'eval-{updates}', updates, smoke=smoke),
                           check=True, timeout=remaining)
        except subprocess.TimeoutExpired:
            if start is None:
                raise
            write_json(output / f'eval-{updates}-budget-incomplete.json',
                       dict(completed_updates=updates, reason='shared campaign deadline',
                            partial_evaluation_directory=str(output / f'eval-{updates}')))
            break
        checkpoints.append(dict(completed_updates=updates,
                                checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                                runtime_contract=contract, strict_reload=reload,
                                reload_seconds=reload_seconds,
                                evaluation_seconds=time.time()-eval_began))
    if source_identity() != identity:
        raise ValueError('source/assets changed during cell')
    if smoke and len(checkpoints) != 1:
        raise ValueError('smoke checkpoint/evaluation missing')
    status = 'benchmark_pass' if benchmark else 'smoke_pass' if smoke else 'completed' if len(checkpoints) == 4 else 'budget_incomplete'
    write_json(output / 'completion.json', {**spec, 'status': status, 'source_identity': identity,
               'training_seconds': training_seconds, 'training_only_timings': timings,
               'initialization_and_save_seconds': training_seconds-sum(t['total_s'] for t in timings),
               'training_budget_hit': budget_hit, 'checkpoints': checkpoints})


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=('smoke', 'benchmark', 'train'), required=True)
    parser.add_argument('--index', type=int, required=True)
    parser.add_argument('--campaign', type=Path, required=True)
    args = parser.parse_args(argv)
    smoke, benchmark = args.phase == 'smoke', args.phase == 'benchmark'
    spec = run_spec(args.index, iterations=2 if smoke else 5 if benchmark else 1000,
                    worlds=32 if smoke else 1024)
    root = args.campaign
    if args.phase == 'train':
        require_gates(root, source_identity())
    output = root / ('smoke' if smoke else 'benchmark' if benchmark else 'runs') / (
        spec['variant'] if smoke or benchmark else f"{spec['variant']}-seed{spec['seed']}")
    try:
        run_cell(spec, output, smoke=smoke, benchmark=benchmark, campaign=root)
    except Exception as exc:
        try:
            fd = os.open(root / 'STOP.json', os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            pass
        else:
            with os.fdopen(fd, 'w') as stream:
                json.dump(dict(epoch=time.time(), variant=spec['variant'], seed=spec['seed'],
                               error_type=type(exc).__name__, error=str(exc)), stream)
        raise


if __name__ == '__main__':
    main()
