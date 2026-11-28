#!/bin/bash
#SBATCH --job-name=z1-eval026
#SBATCH --account=d2026d06-166-users
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8192M
#SBATCH --time=02:15:00
# Root supplies an exact disjoint early/late --array list with %7.
#SBATCH --no-requeue
#SBATCH --input=/dev/null
#SBATCH --output=/cephhome/eunikhilr/campaigns/z1-thirty-evaluation-20261031-recovery-v1/stream026/batchlogs/evaluation-%A_%a.out
#SBATCH --error=/cephhome/eunikhilr/campaigns/z1-thirty-evaluation-20261031-recovery-v1/stream026/batchlogs/evaluation-%A_%a.err
set -euo pipefail
umask 077
export TZ=UTC GIT_PYTHON_REFRESH=quiet
ulimit -S -f 2048
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
exec srun --cpu-bind=threads --input=/dev/null /cephhome/eunikhilr/repos/unitree_rl_mjlab/.venv/bin/python -B -I -S /cephhome/eunikhilr/campaigns/z1-thirty-evaluation-20261031-recovery-v1/stream026/package/z1_thirty_streaming_evaluation026/bootstrap.py case --index "${SLURM_ARRAY_TASK_ID:?}"
