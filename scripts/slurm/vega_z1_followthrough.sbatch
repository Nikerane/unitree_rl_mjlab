#!/usr/bin/env bash
#SBATCH --job-name=z1-followthrough
#SBATCH --account=d2026d06-166-users
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --no-requeue
# Array limits are explicit in submit_once; qualification uses at most four GPUs.
set -euo pipefail
readonly ROOT="${1:?isolated campaign directory required}"
readonly PHASE="${2:?train or qualification phase required}"
readonly PY="${Z1_PYTHON:-/ceph/hpc/home/eunikhilr/repos/unitree_rl_mjlab/.venv/bin/python}"
WATCHER=
cancel_pending_siblings() {
    if [[ "$PHASE" == train && -n "${SLURM_ARRAY_JOB_ID:-}" ]]; then
        scancel --state=PENDING "$SLURM_ARRAY_JOB_ID" || true
    fi
}
finish() {
    local code=$?
    trap - EXIT
    set +e
    if (( code != 0 )); then
        # Stdlib-only publication survives a failed campaign-module import.
        "$PY" - "$ROOT" "$PHASE" "${SLURM_ARRAY_TASK_ID:-}" "$code" <<'FAILURE_PY'
import json, os, sys, tempfile, time
from pathlib import Path
root, phase, index, code = Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4])
root.mkdir(parents=True, exist_ok=True)
fd, temporary = tempfile.mkstemp(prefix='.failure-', suffix='.tmp', dir=root)
try:
    with os.fdopen(fd, 'w') as stream:
        json.dump(dict(epoch=time.time(), error_type='RuntimeError',
                       error=f'allocation wrapper exited unexpectedly with code {code}',
                       phase=phase, index=int(index) if index else None, exit_code=code), stream)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.link(temporary, root / 'STOP.json')
    except FileExistsError:
        pass
finally:
    Path(temporary).unlink(missing_ok=True)
FAILURE_PY
        cancel_pending_siblings
    fi
    if [[ -n "$WATCHER" ]]; then
        kill "$WATCHER" 2>/dev/null || true
        wait "$WATCHER" 2>/dev/null || true
    fi
    exit "$code"
}
# Install before chdir, imports, scheduler inspection, or shared-clock validation.
trap finish EXIT
export PYTHONPATH="$ROOT/source${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MUJOCO_GL=egl TZ=UTC
export WARP_CACHE_PATH="$ROOT/cache/${SLURM_JOB_ID:?Slurm allocation required}"
cd "$ROOT/source"
mkdir -p "$WARP_CACHE_PATH"
# This stdlib-only entry records actual allocation before simulator imports.
REMAINING_SECONDS=$("$PY" - "$ROOT" "$PHASE" <<'CLOCK_PY'
import datetime, json, math, os, subprocess, sys, time
from pathlib import Path
from scripts.z1_followthrough_campaign import record_allocation, campaign_start, prelaunch_start
root, phase = Path(sys.argv[1]), sys.argv[2]
main = phase == 'train'
clock = root / ('campaign-start.json' if main else 'prelaunch-start.json')
if not clock.exists():
    if not main:
        raise RuntimeError('root must record first shared prelaunch allocation before qualification')
    job = os.environ['SLURM_ARRAY_JOB_ID']
    rows = subprocess.check_output(['squeue', '-h', '-j', job, '-o', '%T|%S'], text=True).splitlines()
    starts = [datetime.datetime.fromisoformat(row.split('|')[1]).timestamp()
              for row in rows if row.split('|')[0] in ('RUNNING', 'COMPLETING')]
    if not starts:
        raise RuntimeError('first actual main allocation unavailable')
    record_allocation(root, min(starts), 'main')
start = campaign_start(root) if main else prelaunch_start(root)
# Reserve process termination grace inside the absolute allocation ceiling.
print(max(0, math.floor(start + (21600 if main else 7200) - time.time() - 5)))
CLOCK_PY
)
if [[ -f "$ROOT/STOP.json" ]]; then
    cancel_pending_siblings
    exit 0
fi
if (( REMAINING_SECONDS <= 0 )); then
    cancel_pending_siblings
    exit 0
fi
readonly DEADLINE_EPOCH=$(( $(date +%s) + REMAINING_SECONDS ))
# Shared STOP is observed inside every update/save and evaluator poll. The
# watchdog also cancels queued siblings; unrelated arrays are never addressed.
(
    trap - EXIT
    while [[ ! -f "$ROOT/STOP.json" ]]; do sleep 1; done
    cancel_pending_siblings
) &
WATCHER=$!
set +e
timeout --signal=TERM --kill-after=5s "$REMAINING_SECONDS" \
    "$PY" -m scripts.z1_followthrough_campaign --phase "$PHASE" \
    --index "${SLURM_ARRAY_TASK_ID:?array index required}" --campaign "$ROOT"
RESULT=$?
set -e
if (( RESULT == 124 || (RESULT == 137 && $(date +%s) >= DEADLINE_EPOCH) )); then
    "$PY" - "$ROOT" "$PHASE" "$SLURM_ARRAY_TASK_ID" <<'PARTIAL_PY'
import sys
from pathlib import Path
from scripts.z1_followthrough_campaign import write_json
write_json(Path(sys.argv[1]) / f'{sys.argv[2]}-{sys.argv[3]}-allocation-deadline.json',
           dict(censored=True, reason='absolute allocation ceiling; preserve partial artifacts'))
PARTIAL_PY
    cancel_pending_siblings
    exit 0
fi
exit "$RESULT"
