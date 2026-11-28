#!/bin/bash
#SBATCH --job-name=z1-qualify020
#SBATCH --account=d2026d06-166-users
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32768M
#SBATCH --time=00:45:00
#SBATCH --no-requeue
#SBATCH --output=/cephhome/eunikhilr/campaigns/z1-training-thirty-20261030-v2/batchlogs/%j.out
#SBATCH --error=/cephhome/eunikhilr/campaigns/z1-training-thirty-20261030-v2/batchlogs/%j.err
set -euo pipefail
umask 077
export GIT_PYTHON_REFRESH=quiet PYTHONUNBUFFERED=1 TZ=UTC
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
ulimit -S -f 1024
exec srun --ntasks=1 --cpus-per-task=4 --cpu-bind=threads /cephhome/eunikhilr/repos/unitree_rl_mjlab/.venv/bin/python -B -I -S /cephhome/eunikhilr/campaigns/z1-training-thirty-20261030-v2/source/scripts/z1_timing_noise020/__main__.py "$@" </dev/null
