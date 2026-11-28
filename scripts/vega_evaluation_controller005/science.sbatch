#!/bin/bash
#SBATCH --account=d2026d06-166-users
#SBATCH --partition=cpu
#SBATCH --nodelist=cn0290
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8192M
#SBATCH --time=00:20:00
#SBATCH --array=1,2,4,5,7,8,10,11,13,14,16,17%1
#SBATCH --no-requeue
#SBATCH --output=/cephhome/eunikhilr/campaigns/z1-horizon-evaluation-20261027-staged-integration002/batch-logs/staged-integration002-science-%A_%a.log
set -euo pipefail
umask 077
case "${SLURM_ARRAY_TASK_ID:?}" in 1|2|4|5|7|8|10|11|13|14|16|17) ;; *) exit 64 ;; esac
export GIT_PYTHON_REFRESH=quiet CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TZ=UTC
unset PYTHONPATH
z1_python=/cephhome/eunikhilr/repos/unitree_rl_mjlab/.venv/bin/python
z1_release=/cephhome/eunikhilr/campaigns/z1-horizon-evaluation-20261027-staged-integration002/admission-staged-integration002/science/release.json
test -f "$z1_release"
"$z1_python" -B /cephhome/eunikhilr/campaigns/z1-horizon-evaluation-20261027-staged-integration002/admission-staged-integration002/autonomous005/controller-source/science_parent.py --index "$SLURM_ARRAY_TASK_ID"
exec srun --ntasks=1 --cpus-per-task=2 --cpu-bind=threads "$z1_python" /cephhome/eunikhilr/campaigns/z1-horizon-evaluation-20261027-staged-integration002/package-staged-integration002/supervisor/cpu_supervisor.py --release "$z1_release" --index "$SLURM_ARRAY_TASK_ID"
