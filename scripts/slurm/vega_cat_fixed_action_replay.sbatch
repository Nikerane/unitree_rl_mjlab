#!/usr/bin/env bash
#SBATCH --job-name=z1-cat-fixed-aa
#SBATCH --account=d2026d06-166-users
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
set -euo pipefail
module load git

readonly CAMPAIGN="${1:?isolated replay campaign directory required}"
readonly SOURCE_CAMPAIGN="${2:?preserved repeatability campaign directory required}"
readonly TRAINING_CAMPAIGN="${3:?frozen three-route training campaign directory required}"
readonly TASK_INDEX="${4:-0}"
readonly BASE_SOURCE="$SOURCE_CAMPAIGN/source"
readonly OVERLAY="$CAMPAIGN/source-overlay"
readonly INPUT_A="$SOURCE_CAMPAIGN/results/sequential-cat-aa75/baseline-a"
readonly PY=/ceph/hpc/home/eunikhilr/repos/unitree_rl_mjlab/.venv/bin/python
readonly ASSET_DIR="$SOURCE_CAMPAIGN/safe_impact_manipulation/hammer_z1_env/assets"

case "$TASK_INDEX" in
  0) ;;
  *) echo "this gate replays only the seed-10 baseline action tape (index 0)" >&2; exit 2 ;;
esac

export PYTHONPATH="$OVERLAY:$BASE_SOURCE:$TRAINING_CAMPAIGN/test-deps"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MUJOCO_GL=egl CUDA_DEVICE_ORDER=PCI_BUS_ID
export Z1_AUDIT_SOURCE_MANIFEST="$SOURCE_CAMPAIGN/source.sha256"
export WARP_CACHE_PATH="$CAMPAIGN/cache/${SLURM_JOB_ID:?job id required}"
export MPLCONFIGDIR="$CAMPAIGN/mplconfig/$SLURM_JOB_ID"
mkdir -p "$WARP_CACHE_PATH" "$CAMPAIGN/logs" "$MPLCONFIGDIR"

cd "$BASE_SOURCE"
sha256sum -c "$Z1_AUDIT_SOURCE_MANIFEST" > "$CAMPAIGN/logs/source-check.log"
(cd "$ASSET_DIR" && sha256sum -c "$BASE_SOURCE/docs/results/2026-09-24-free-time-spline-external-assets.sha256")
cd "$OVERLAY"
sha256sum -c overlay.sha256 > "$CAMPAIGN/logs/overlay-check.log"
"$PY" -c 'from pathlib import Path; import scripts.cat_rollout_audit_schema as schema; import scripts.contact_trace as trace; import scripts.impact_speed_observer as observer; import scripts.vega_cat_fixed_action_replay as replay; root = Path.cwd().resolve(); assert Path(schema.__file__).resolve() == root / "scripts/cat_rollout_audit_schema.py", schema.__file__; assert Path(trace.__file__).resolve() == root / "scripts/contact_trace.py", trace.__file__; assert Path(observer.__file__).resolve() == root / "scripts/impact_speed_observer.py", observer.__file__; assert Path(replay.__file__).resolve() == root / "scripts/vega_cat_fixed_action_replay.py", replay.__file__; print(*(Path(module.__file__).resolve() for module in (schema, trace, observer, replay)), sep="\n")' \
    > "$CAMPAIGN/logs/observer-import-${TASK_INDEX}.log"
"$PY" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'
"$PY" -m pytest -q \
    "$OVERLAY/tests/test_vega_cat_fixed_action_replay.py" \
    > "$CAMPAIGN/logs/fixed-action-tests-${TASK_INDEX}.log" 2>&1
"$PY" -m pytest -q \
    "$OVERLAY/tests/test_impact_speed_evaluation.py::test_cat_dose_snapshot_reads_the_actual_post_update_velocity_normalizer" \
    >> "$CAMPAIGN/logs/fixed-action-tests-${TASK_INDEX}.log" 2>&1
"$PY" -m pytest -q "$OVERLAY/tests/test_contact_trace.py" \
    >> "$CAMPAIGN/logs/fixed-action-tests-${TASK_INDEX}.log" 2>&1

"$PY" "$OVERLAY/scripts/vega_cat_fixed_action_replay.py" \
    --index "$TASK_INDEX" \
    --training-campaign "$TRAINING_CAMPAIGN" \
    --source-completion "$INPUT_A/completion.json" \
    --source-rollout "$INPUT_A/rollout.pt" \
    --output "$CAMPAIGN/results/fixed-action-aa-${TASK_INDEX}" \
    --device cuda:0
