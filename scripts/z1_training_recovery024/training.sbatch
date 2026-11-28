#!/bin/bash
#SBATCH --job-name=z1-recovery024
#SBATCH --account=d2026d06-166-users
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32768M
#SBATCH --time=09:00:00
#SBATCH --no-requeue
#SBATCH --input=/dev/null
#SBATCH --output=/cephhome/eunikhilr/campaigns/z1-training-thirty-20261031-recovery-v1/batchlogs/%j.out
#SBATCH --error=/cephhome/eunikhilr/campaigns/z1-training-thirty-20261031-recovery-v1/batchlogs/%j.err
set -euo pipefail
umask 077
export TZ=UTC GIT_PYTHON_REFRESH=quiet
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
ulimit -S -f 1024
exec srun --ntasks=1 --cpus-per-task=4 --cpu-bind=threads --input=/dev/null /cephhome/eunikhilr/repos/unitree_rl_mjlab/.venv/bin/python -B -I -S /cephhome/eunikhilr/campaigns/z1-training-thirty-20261031-recovery-v1/package/z1_training_recovery024/bootstrap.py slot --slot "${1:?one reviewed slot index required}"
