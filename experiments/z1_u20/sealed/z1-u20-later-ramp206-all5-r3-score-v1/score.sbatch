#!/bin/bash
set -euo pipefail
stage=$(pwd -P)
scratch=$(mktemp -d "/tmp/z1-u20-score-$SLURM_JOB_ID-XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
sha256sum --quiet -c sources.sha256
runtime="$HOME/z1-checks/u22-llm12h-nxCxjMwN/python-runtime.tar.gz"
tar -xzf "$runtime" -C "$scratch"
export PYTHONHOME=$(echo "$scratch"/cpython-*-linux-x86_64-gnu)
export PYTHONPATH="$scratch/site-packages" OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
lib=/cvmfs/sling.si/modules/el7/software
export LD_LIBRARY_PATH="$lib/libiconv/1.17-GCCcore-13.3.0/lib:$lib/zlib/1.3.1-GCCcore-13.3.0/lib"
train=$1
"$PYTHONHOME/bin/python3.12" -S -B "$stage/scorers/speed/score_soft_command206.py" "$1" "$2" "$stage/scores-$SLURM_JOB_ID.json" --localized-command-aggregation
