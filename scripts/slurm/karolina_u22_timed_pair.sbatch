#!/bin/bash
#SBATCH --account=eu-26-66
#SBATCH --partition=qgpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=0-5%6
set -euo pipefail

stage=${SLURM_SUBMIT_DIR:?}
base="$(dirname "$stage")/u22-five-full-b-20261118-a1/base/source"
py=/scratch/project/eu-26-66/nikhil/z1/env/bin/python
export PYTHONPATH="$base" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MUJOCO_GL=egl
export Z1_STUDY_CACHE="$stage/warp-cache-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID}"
arms=(control preview)
arm=${arms[SLURM_ARRAY_TASK_ID % 2]}
seed=$((SLURM_ARRAY_TASK_ID / 2))
run="$stage/$arm-$seed"
test -f "$stage/gates-passed"
cd "$stage"
sha256sum -c source.sha256
cp -a "$stage/warp-cache" "$Z1_STUDY_CACHE"
cd "$base"

runner=( "$py" -B "$stage/z1_u22_timed_pair.py" --arm "$arm" --seed-index "$seed" )
case "${1:?}" in
    qualify)
        "${runner[@]}" --smoke --output "$run/smoke"
        "${runner[@]}" --worlds 32 --evaluate "$run/smoke/model_0.pt" --output "$run/smoke-eval"
        sha256sum "$stage/z1_u22_timed_pair.py" > "$run/qualification.sha256"
        ;;
    train)
        sha256sum -c "$run/qualification.sha256"
        test -s "$run/smoke/qualified.json"
        "${runner[@]}" --output "$run/production"
        "${runner[@]}" --worlds 32 --evaluate "$run/production/model_199.pt" --output "$run/eval"
        ;;
    *) exit 2 ;;
esac
