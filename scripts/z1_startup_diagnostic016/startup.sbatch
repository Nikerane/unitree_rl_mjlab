#!/bin/bash
#SBATCH --job-name=z1-startup-failed-pair64-016
#SBATCH --account=d2026d06-166-users
#SBATCH --partition=cpu
#SBATCH --nodelist=cn0724
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8192M
#SBATCH --time=00:15:00
#SBATCH --no-requeue
#SBATCH --output=/cephhome/eunikhilr/campaigns/z1-startup-observer-20261030-preparation016/batchlogs/slurm-%j.out
#SBATCH --error=/cephhome/eunikhilr/campaigns/z1-startup-observer-20261030-preparation016/batchlogs/slurm-%j.err
#SBATCH --chdir=/cephhome/eunikhilr/campaigns/z1-startup-observer-20261030-preparation016/package016
set -euo pipefail
umask 077
export GIT_PYTHON_REFRESH=quiet CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TZ=UTC
unset PYTHONPATH
exec srun --ntasks=1 --cpus-per-task=2 --cpu-bind=threads /cephhome/eunikhilr/repos/unitree_rl_mjlab/.venv/bin/python -B -I -S /cephhome/eunikhilr/campaigns/z1-startup-observer-20261030-preparation016/package016/scripts/z1_startup_diagnostic016/__main__.py "$@"
