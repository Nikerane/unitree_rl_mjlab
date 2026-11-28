#!/usr/bin/env bash
# Bounded, no-optimizer qualification of both velocity-CaT dose-loading paths.
# This is deliberately not the six-slot audit or the learning pilot.
#SBATCH --job-name=z1-cat-qual
#SBATCH --account=d2026d06-166-users
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --array=0-1%2
#SBATCH --no-requeue
set -euo pipefail
module load git

readonly CAMPAIGN="${1:?isolated qualification campaign directory required}"
readonly TRAINING_CAMPAIGN="${2:?frozen three-route training campaign directory required}"
readonly PY=/cephhome/eunikhilr/repos/unitree_rl_mjlab/.venv/bin/python
readonly TASK_INDEX="${SLURM_ARRAY_TASK_ID:?array index required}"
readonly ASSET_DIR="$CAMPAIGN/safe_impact_manipulation/hammer_z1_env/assets"

export PYTHONPATH="$CAMPAIGN/source:$TRAINING_CAMPAIGN/test-deps"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MUJOCO_GL=egl CUDA_DEVICE_ORDER=PCI_BUS_ID
export Z1_AUDIT_SOURCE_MANIFEST="$CAMPAIGN/source.sha256"
export WARP_CACHE_PATH="$CAMPAIGN/cache/${SLURM_JOB_ID}_${TASK_INDEX}"
mkdir -p "$WARP_CACHE_PATH" "$CAMPAIGN/logs"
cd "$CAMPAIGN/source"

sha256sum -c "$CAMPAIGN/source.sha256" > "$WARP_CACHE_PATH/source-check.log"
(cd "$ASSET_DIR" && sha256sum -c "$CAMPAIGN/source/docs/results/2026-09-24-free-time-spline-external-assets.sha256")
"$PY" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'
"$PY" -m pytest -q tests/test_vega_cat_rollout_audit.py tests/test_contact_trace.py \
    tests/test_cat_ppo_gae.py > "$CAMPAIGN/logs/tests-${TASK_INDEX}.log" 2>&1
"$PY" scripts/vega_cat_rollout_audit.py \
    --index "$TASK_INDEX" \
    --training-campaign "$TRAINING_CAMPAIGN" \
    --output "$CAMPAIGN/results/qualification-slot-${TASK_INDEX}" \
    --num-worlds 96 \
    --device cuda:0
