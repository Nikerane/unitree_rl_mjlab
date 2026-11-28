#!/usr/bin/env bash
#SBATCH --job-name=z1-cat-dose
#SBATCH --account=d2026d06-166-users
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --array=0-2%3
#SBATCH --no-requeue
set -euo pipefail
module load git

readonly CAMPAIGN="${1:?unique CaT audit campaign directory required}"
readonly TRAINING_CAMPAIGN="${2:?frozen six-run training campaign directory required}"
readonly SOURCE="$TRAINING_CAMPAIGN/source"
readonly OVERLAY="$CAMPAIGN/overlay"
readonly LAUNCHER="$CAMPAIGN/vega_cat_dose_audit.sbatch"
readonly PY=/cephhome/eunikhilr/repos/unitree_rl_mjlab/.venv/bin/python
readonly TASK_INDEX="${SLURM_ARRAY_TASK_ID:?array index required}"

export PYTHONPATH="$OVERLAY:$SOURCE:$TRAINING_CAMPAIGN/test-deps"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MUJOCO_GL=egl
export WARP_CACHE_PATH="$CAMPAIGN/cache/${SLURM_JOB_ID}_${TASK_INDEX}"
mkdir -p "$WARP_CACHE_PATH" "$CAMPAIGN/logs"
cd "$SOURCE"

sha256sum -c "$TRAINING_CAMPAIGN/source.sha256" > "$WARP_CACHE_PATH/source-check.log"
(cd "$OVERLAY" && sha256sum -c overlay.sha256) > "$WARP_CACHE_PATH/overlay-check.log"
(cd "$CAMPAIGN" && sha256sum -c launcher.sha256) > "$WARP_CACHE_PATH/launcher-check.log"
"$PY" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'
cd "$OVERLAY"
"$PY" -m pytest -q \
    "$OVERLAY/tests/test_cat_dose_audit.py" \
    "$OVERLAY/tests/test_vega_cat_dose_audit.py" \
    > "$CAMPAIGN/logs/tests_${TASK_INDEX}.log" 2>&1
"$PY" -m pytest -q "$OVERLAY/tests/test_impact_speed_evaluation.py" -k cat_dose \
    > "$CAMPAIGN/logs/tests_evaluator_${TASK_INDEX}.log" 2>&1
"$PY" -m pytest -q "$OVERLAY/tests/test_contact_trace.py" -k contact_safety_summary \
    > "$CAMPAIGN/logs/tests_contact_trace_${TASK_INDEX}.log" 2>&1
"$PY" "$OVERLAY/scripts/vega_cat_dose_audit.py" \
    --index "$TASK_INDEX" \
    --training-campaign "$TRAINING_CAMPAIGN" \
    --output "$CAMPAIGN" \
    --evaluator-script "$OVERLAY/evaluate_impact_speed.py"
