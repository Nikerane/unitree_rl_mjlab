"""Approved isolated B/O/P campaign, continuous fresh training and bounded evaluation."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from scripts.vega_spline_speed_curriculum import source_identity

BOUNDS=(1.,1.5)
COST=.8493676
VARIANTS=('B','O','P')


def run_spec(index, *, iterations=500, worlds=1024):
    if type(index) is not int or index not in range(6):
        raise ValueError('cell index must be 0..5')
    if type(iterations) is not int or not 2<=iterations<=500 or type(worlds) is not int or worlds<1:
        raise ValueError('require2..500updates and positive worlds')
    return dict(variant=VARIANTS[index%3],seed=20+index//3,worlds=worlds,iterations=iterations,
                speed_mode='policy',gain_mode='variable',fresh_initialization=True)


def tasks():
    import src.tasks
    from src.tasks.hammer.mdp.spline_speed_variants import TASKS
    return TASKS


def training_config(spec):
    from scripts.train import TrainConfig
    cfg=replace(TrainConfig.from_task(tasks()[spec['variant']]),sampled_pd500=True,
        sampled_pd500_gain_mode='variable',speed_bounds=BOUNDS,speed_cost=COST,
        speed_mode='policy',qualification_checkpoint=None,enable_nan_guard=True)
    cfg.env.scene.num_envs=spec['worlds']
    cfg.agent.seed=spec['seed']; cfg.agent.max_iterations=spec['iterations']
    cfg.agent.resume=False; cfg.agent.save_interval=1; cfg.agent.logger='tensorboard'
    return cfg


def checkpoint_indices(updates):
    return tuple(sorted({0,updates-1,*[n-1 for n in (100,250,500) if n<=updates]}))


def require_smoke_pass(directory, identity):
    record=json.loads((Path(directory)/'PASS').read_text())
    if (record.get('variants')!=list(VARIANTS) or record.get('iterations')!=2
        or record.get('worlds')!=32 or record.get('source_identity')!=identity):
        raise ValueError('all three identity-matched2update32world smokes required')


def require_training_gates(root, identity):
    if (Path(root)/'STOP.json').exists():
        raise ValueError('campaign stopped after a failure; inspect preserved evidence')
    for name in ('STARTUP_PASS.json','QUALIFICATION_PASS.json'):
        record=json.loads((Path(root)/name).read_text())
        if record.get('gate')!='PASS' or record.get('source_identity')!=identity:
            raise ValueError(f'{name} missing PASS or source/assets identity differs')
        if name=='QUALIFICATION_PASS.json' and (record.get('variants')!=list(VARIANTS)
                or record.get('budget_estimate',{}).get('feasible') is not True):
            raise ValueError('qualification lacks three variants or feasible bounded budget')


def evaluation_command(variant, checkpoint, output, updates, *, smoke=False):
    command=[sys.executable,'scripts/evaluate_impact_speed.py','--task',tasks()[variant],
        '--checkpoint',str(checkpoint),'--speed-bounds','1.0','1.5','--speed-cost',str(COST),
        '--seed',str(20261002 if updates==500 else 20261001),
        '--num-envs',str(8 if smoke else 384 if updates==500 else 96),
        '--mode','smoke' if smoke else 'policy','--output',str(output),'--device','cuda:0',
        '--sampled-pd500','--sampled-pd500-gain-mode','variable','--measurement-protocol','common-window']
    if not smoke:command+=['--balanced-routes','--contact-safety-summary']
    return command


def budget_estimate(update_seconds, *, initialization_s, evaluation_s_per_cell):
    if len(update_seconds)!=3 or any(not isinstance(v,(float,int)) or not 0<v<3600 for v in update_seconds):
        raise ValueError('three positive variant training-only measurements required')
    training=max(update_seconds)*1.25*500*2
    wall=training+2*initialization_s+2*evaluation_s_per_cell
    return {'training_seconds':training,'wall_seconds':wall,'feasible':wall<=8*3600,
            'throughput_margin':1.25,'concurrent_cells':3,'waves':2,
            'evaluation_s_per_cell':evaluation_s_per_cell,'initialization_s':initialization_s}


def training_timings(directory):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    events=EventAccumulator(str(directory));events.Reload()
    collect={v.step:v.value for v in events.Scalars('Perf/collection_time')}
    learn={v.step:v.value for v in events.Scalars('Perf/learning_time')}
    if collect.keys()!=learn.keys() or not collect:raise ValueError('training timing evidence incomplete')
    return [{'iteration':step,'collect_s':collect[step],'learn_s':learn[step],
             'total_s':collect[step]+learn[step]} for step in sorted(collect)]


def benchmark(spec,output):
    from scripts.train import run_train
    output.mkdir(parents=True,exist_ok=False)
    began=time.time()
    with bounded_checkpoint_saves((2,)):
        run_train(tasks()[spec['variant']],training_config(spec),output/'train')
    total=time.time()-began
    timing=training_timings(output/'train')
    write_json(output/'completion.json',{**spec,'source_identity':source_identity(),
        'training_only_timings':timing,'training_seconds':sum(v['total_s'] for v in timing),
        'initialization_and_save_seconds':total-sum(v['total_s'] for v in timing)})


def write_json(path, data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


def campaign_start(root):
    path=root/'campaign-start.json'
    try:
        fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o644)
    except FileExistsError:
        for _ in range(100):
            try:return json.loads(path.read_text())['epoch']
            except (ValueError,KeyError):time.sleep(.05)
        raise ValueError('campaign start record incomplete')
    with os.fdopen(fd,'w') as stream:
        json.dump({'epoch':time.time(),'budget_seconds':8*3600,
                   'queue_policy':'initial queue before first training allocation excluded; subsequent waiting included',
                   'training_reserve_deadline_seconds':6*3600},stream)
    return json.loads(path.read_text())['epoch']


def training_allowed(start, *, now=None):
    return (time.time() if now is None else now)-start < 6*3600


class TrainingBudgetReached(RuntimeError):pass


@contextmanager
def bounded_checkpoint_saves(indices, start=None, campaign=None):
    """Save exact completed-update checkpoints without restarting learning."""
    from src.tasks.hammer.rl.runner import HammerOnPolicyRunner
    original=HammerOnPolicyRunner.save
    def save(runner,path,infos=None):
        if campaign is not None and (Path(campaign)/'STOP.json').exists():
            raise RuntimeError('campaign stopped after another cell failure')
        match=re.fullmatch(r'model_(\d+)\.pt',Path(path).name)
        if match is None:raise ValueError('unexpected checkpoint filename')
        index=int(match.group(1))
        if index in indices:original(runner,path,infos)
        if start is not None and time.time()-start>=6*3600:
            raise TrainingBudgetReached('training reserve deadline reached')
    HammerOnPolicyRunner.save=save
    try:yield
    finally:HammerOnPolicyRunner.save=original


def smoke_pass(root,identity):
    for variant in VARIANTS:
        record=json.loads((root/'smoke'/variant/'completion.json').read_text())
        if record.get('source_identity')!=identity or record.get('variant')!=variant or record.get('status')!='smoke_pass':
            raise ValueError('variant smoke identity/status differs')
    write_json(root/'smoke'/'PASS',dict(variants=list(VARIANTS),iterations=2,worlds=32,source_identity=identity))


def run_cell(spec,output,*,smoke=False,campaign=None):
    import torch
    from scripts.train import run_train
    from scripts.vega_three_route_impact_campaign import _selector_preflight
    output.mkdir(parents=True,exist_ok=False)
    identity=source_identity()
    start=None if smoke else campaign_start(campaign)
    manifest={**spec,'source_identity':identity,'bounds_mps':BOUNDS,'speed_cost':COST,
        'task':tasks()[spec['variant']], 'checkpoint_updates':[100,250,500],
        'evaluation_cohorts':{'intermediate':{'seed':20261001,'attempts':96},'final':{'seed':20261002,'attempts':384}},
        'campaign_start_epoch':start,'budget_hours':8,'preservation':'append-only run directory'}
    write_json(output/'manifest.json',manifest)
    if start is not None and not training_allowed(start):
        write_json(output/'completion.json',{**spec,'status':'budget_not_started','source_identity':identity,
            'checkpoints':[],'training_only_timings':[]})
        return
    train_dir=output/'train'; began=time.time(); budget_hit=False
    try:
        with bounded_checkpoint_saves(checkpoint_indices(spec['iterations']),start,campaign):
            run_train(tasks()[spec['variant']],training_config(spec),train_dir)
    except TrainingBudgetReached:budget_hit=True
    training_seconds=time.time()-began
    checkpoints=[]
    for updates in ([spec['iterations']] if smoke else [100,250,500]):
        checkpoint=train_dir/f'model_{updates-1}.pt'
        if not checkpoint.exists():continue
        payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if payload.get('iter')!=updates-1:raise ValueError('checkpoint iteration does not match completed updates')
        contract=(payload.get('infos') or {}).get('impact_speed_contract')
        if not isinstance(contract,dict):raise ValueError('checkpoint contract missing')
        preflight=_selector_preflight(checkpoint,spec,task=tasks()[spec['variant']],speed_bounds=BOUNDS,
            speed_cost=COST,config_builder=training_config)
        eval_dir=output/f'eval-{updates}'
        if start is not None and time.time()-start>=8*3600:break
        eval_began=time.time()
        remaining=None if start is None else max(1,8*3600-(time.time()-start))
        subprocess.run(evaluation_command(spec['variant'],checkpoint,eval_dir,updates,smoke=smoke),
                       check=True,timeout=remaining)
        checkpoints.append(dict(completed_updates=updates,checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            runtime_contract=contract,strict_reload=preflight,evaluation_seconds=time.time()-eval_began))
    if source_identity()!=identity:raise ValueError('source/assets changed during cell')
    if smoke and len(checkpoints)!=1:raise ValueError('smoke checkpoint/evaluation missing')
    status='smoke_pass' if smoke else 'completed' if len(checkpoints)==3 else 'budget_incomplete'
    result={**spec,'status':status,'training_only_timings':training_timings(train_dir),'training_seconds':training_seconds,'training_budget_hit':budget_hit,
            'source_identity':identity,'checkpoints':checkpoints}
    write_json(output/'completion.json',result)
    print('OVERNIGHT_CELL_COMPLETE',json.dumps({k:result[k] for k in ('variant','seed','status','training_seconds')}),flush=True)


def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('--phase',choices=('smoke','qualify','benchmark','train'),required=True)
    parser.add_argument('--index',type=int,default=0)
    parser.add_argument('--campaign',type=Path,required=True)
    args=parser.parse_args(argv); root=args.campaign
    if args.phase=='qualify':smoke_pass(root,source_identity());return
    spec=run_spec(args.index,iterations=2 if args.phase=='smoke' else 3 if args.phase=='benchmark' else 500,worlds=32 if args.phase=='smoke' else 1024)
    if args.phase=='benchmark':benchmark(spec,root/'benchmark'/spec['variant']);return
    if args.phase=='train':
        identity=source_identity()
        require_smoke_pass(root/'smoke',identity)
        require_training_gates(root,identity)
    output=root/'smoke'/spec['variant'] if args.phase=='smoke' else root/'runs'/f"{spec['variant']}-seed{spec['seed']}"
    try:
        run_cell(spec,output,smoke=args.phase=='smoke',campaign=root)
    except Exception as exc:
        stop=root/'STOP.json'
        try:
            fd=os.open(stop,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o644)
        except FileExistsError:
            pass
        else:
            with os.fdopen(fd,'w') as stream:
                json.dump({'variant':spec['variant'],'seed':spec['seed'],'epoch':time.time(),
                           'error_type':type(exc).__name__,'error':str(exc)},stream)
        raise


if __name__=='__main__':main()
