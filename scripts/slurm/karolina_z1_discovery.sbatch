#!/bin/bash
#SBATCH --job-name=z1-discovery
#SBATCH --account=eu-26-66
#SBATCH --partition=qgpu
#SBATCH --gpus=1
#SBATCH --array=0-11%8
#SBATCH --time=12:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/project/eu-26-66/nikhil/logs/z1-discovery-%A_%a.out
#SBATCH --error=/scratch/project/eu-26-66/nikhil/logs/z1-discovery-%A_%a.err
set -euo pipefail
readonly ROOT=/scratch/project/eu-26-66/nikhil/z1/discovery-20261001
readonly PY=/scratch/project/eu-26-66/nikhil/z1/env/bin/python
if [[ "${1:-}" != guarded ]]; then
 REMAINING_SECONDS=$("$PY" - "$ROOT" "$SLURM_ARRAY_JOB_ID" <<'CLOCK_PY'
import datetime,json,os,subprocess,sys,time
from pathlib import Path
path=Path(sys.argv[1])/'campaign-start.json'
if not path.exists():
 rows=subprocess.check_output(['squeue','-h','-j',sys.argv[2],'-o','%T|%S'],text=True).splitlines()
 starts=[datetime.datetime.fromisoformat(row.split('|')[1]).timestamp()
         for row in rows if row.split('|')[0] in ('RUNNING','COMPLETING')]
 if not starts: raise RuntimeError('first actual array allocation unavailable')
 try: fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o644)
 except FileExistsError: pass
 else:
  with os.fdopen(fd,'w') as stream:
   json.dump(dict(epoch=min(starts),budget_seconds=43200,training_reserve_seconds=36000,
                  clock_origin='first_training_Slurm_allocation',
                  queue_policy='initial queue excluded; subsequent waiting included'),stream)
for attempt in range(100):
 try: record=json.loads(path.read_text()); break
 except ValueError: time.sleep(.05)
else: raise RuntimeError('shared allocation clock incomplete')
if record['budget_seconds']!=43200: raise RuntimeError('campaign clock contract drift')
print(int(record['epoch']+43200-time.time()))
CLOCK_PY
)
 if (( REMAINING_SECONDS <= 0 )); then
  echo CAMPAIGN_BUDGET_EXPIRED_BEFORE_CELL
  exit 0
 fi
 exec timeout --signal=TERM --kill-after=10s "$REMAINING_SECONDS" bash "$0" guarded
fi
export PYTHONPATH="$ROOT/source:$ROOT/source/scripts"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MUJOCO_GL=egl
export WARP_CACHE_PATH="/scratch/project/eu-26-66/nikhil/z1/cache/warp-discovery-$SLURM_JOB_ID"
mkdir -p "$WARP_CACHE_PATH"
cd "$ROOT/source"
"$PY" scripts/karolina_z1_discovery.py --phase train --index "$SLURM_ARRAY_TASK_ID" --campaign "$ROOT"
