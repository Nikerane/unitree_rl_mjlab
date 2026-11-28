#!/usr/bin/env bash
#SBATCH --job-name=z1-spline-overnight
#SBATCH --account=d2026d06-166-users
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --no-requeue
set -euo pipefail
readonly CAMPAIGN="${1:?campaign directory required}"
readonly PHASE="${2:?smoke or train required}"
readonly PY=/cephhome/eunikhilr/repos/unitree_rl_mjlab/.venv/bin/python
if [[ "$PHASE" == train && "${3:-}" != guarded ]]; then
    REMAINING_SECONDS=$("$PY" - "$CAMPAIGN" "$SLURM_ARRAY_JOB_ID" <<'CLOCK_PY'
import datetime,json,os,re,subprocess,sys,time
from pathlib import Path
root=Path(sys.argv[1]);path=root/'campaign-start.json'
if not path.exists():
    rows=subprocess.check_output(['squeue','-h','-j',sys.argv[2],'-o','%T|%S'],text=True).splitlines()
    starts=[datetime.datetime.fromisoformat(row.split('|')[1]).timestamp()
            for row in rows if row.split('|')[0] in ('RUNNING','COMPLETING')]
    if not starts:raise RuntimeError('first actual array allocation start unavailable')
    epoch=min(starts)
    try:fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o644)
    except FileExistsError:pass
    else:
        with os.fdopen(fd,'w') as stream:
            json.dump({'epoch':epoch,'budget_seconds':28800,'clock_origin':'first_training_Slurm_allocation',
                       'training_reserve_deadline_seconds':21600,'queue_policy':'initial queue excluded; later waiting included'},stream)
for attempt in range(100):
    try:record=json.loads(path.read_text());break
    except ValueError:time.sleep(.05)
else:raise RuntimeError('shared clock record incomplete')
print(int(record['epoch']+record['budget_seconds']-time.time()))
CLOCK_PY
)
    readonly REMAINING_SECONDS
    if (( REMAINING_SECONDS <= 0 )); then
        echo "CAMPAIGN_BUDGET_EXPIRED_BEFORE_CELL"
        exit 0
    fi
    exec timeout --signal=TERM --kill-after=10s "$REMAINING_SECONDS" bash "$0" "$CAMPAIGN" "$PHASE" guarded
fi
module load git
export PYTHONPATH="$CAMPAIGN/source:$CAMPAIGN/test-deps"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MUJOCO_GL=egl
export WARP_CACHE_PATH="$CAMPAIGN/cache/${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-single}"
mkdir -p "$WARP_CACHE_PATH"
cd "$CAMPAIGN/source"
sha256sum -c "$CAMPAIGN/source.sha256" > "$WARP_CACHE_PATH/source-check.log"
(cd "$CAMPAIGN/safe_impact_manipulation/hammer_z1_env/assets" && sha256sum -c "$CAMPAIGN/externalassets.sha256") > "$WARP_CACHE_PATH/assets-check.log"
"$PY" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__,torch.cuda.get_device_name(0))'
if [[ "$PHASE" == smoke ]]; then
    "$PY" -m pytest -q tests/test_spline_speed_variants.py tests/test_spline_overnight_runner.py tests/test_spline_overnight_evaluation.py tests/test_spline_startup_diagnostic.py > "$CAMPAIGN/smoke-tests-${SLURM_ARRAY_TASK_ID}.log" 2>&1
elif [[ "$PHASE" == train ]]; then
    test -f "$CAMPAIGN/STARTUP_PASS.json"
    test -f "$CAMPAIGN/QUALIFICATION_PASS.json"
else
    exit 2
fi
"$PY" scripts/vega_spline_overnight.py --phase "$PHASE" --index "${SLURM_ARRAY_TASK_ID:?array required}" --campaign "$CAMPAIGN"
if [[ "$PHASE" == smoke ]]; then
    "$PY" scripts/vega_spline_overnight.py --phase benchmark --index "$SLURM_ARRAY_TASK_ID" --campaign "$CAMPAIGN"
fi
