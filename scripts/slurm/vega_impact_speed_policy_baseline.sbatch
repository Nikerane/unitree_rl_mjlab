#!/usr/bin/env bash
#SBATCH --job-name=z1-impact-baseline
#SBATCH --account=d2026d06-166-users
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
set -euo pipefail
module load git

readonly CAMPAIGN="${1:?unique baseline campaign directory required}"
readonly TRAINING_CAMPAIGN="${2:?frozen six-run training campaign directory required}"
readonly SOURCE="$TRAINING_CAMPAIGN/source"
readonly TEST_DEPS="$TRAINING_CAMPAIGN/test-deps"
readonly PY=/cephhome/eunikhilr/repos/unitree_rl_mjlab/.venv/bin/python

export PYTHONPATH="$CAMPAIGN/overlay:$SOURCE:$TEST_DEPS"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MUJOCO_GL=egl
cd "$SOURCE"

sha256sum -c "$TRAINING_CAMPAIGN/source.sha256"
readonly STAGE_TOOL="$CAMPAIGN/overlay/stage_impact_speed_baseline_overlay.py"
"$PY" "$STAGE_TOOL" --verify-only --overlay "$CAMPAIGN/overlay" \
    --import-root "$SOURCE" --import-root "$TEST_DEPS" --python "$PY"
"$PY" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'

# One GPU, one sequential three-checkpoint job; Slurm enforces a 30-minute total cap.
for TASK_INDEX in 0 1 2; do
    export WARP_CACHE_PATH="$CAMPAIGN/cache/${SLURM_JOB_ID}_${TASK_INDEX}"
    mkdir -p "$WARP_CACHE_PATH" "$CAMPAIGN/logs"
    sha256sum -c "$TRAINING_CAMPAIGN/source.sha256" \
        > "$WARP_CACHE_PATH/source-check.log"
    (cd "$CAMPAIGN/overlay" && sha256sum -c overlay.sha256) \
        > "$WARP_CACHE_PATH/overlay-check.log"
    "$PY" "$CAMPAIGN/overlay/vega_impact_speed_baseline.py" \
        --index "$TASK_INDEX" \
        --training-campaign "$TRAINING_CAMPAIGN" \
        --output "$CAMPAIGN" \
        --evaluator-script "$CAMPAIGN/overlay/evaluate_impact_speed.py"
done
