#!/bin/bash
#SBATCH --job-name=z1-discovery-gates
#SBATCH --account=eu-26-66
#SBATCH --partition=qgpu_exp
#SBATCH --gpus=1
#SBATCH --array=0-3%4
#SBATCH --time=00:55:00
#SBATCH --output=/scratch/project/eu-26-66/nikhil/logs/z1-discovery-gates-%A_%a.out
#SBATCH --error=/scratch/project/eu-26-66/nikhil/logs/z1-discovery-gates-%A_%a.err
set -euo pipefail
readonly ROOT=/scratch/project/eu-26-66/nikhil/z1/discovery-20261001
readonly PY=/scratch/project/eu-26-66/nikhil/z1/env/bin/python
export PYTHONPATH="$ROOT/source:$ROOT/source/scripts"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MUJOCO_GL=egl
export WARP_CACHE_PATH="/scratch/project/eu-26-66/nikhil/z1/cache/warp-discovery-gates-$SLURM_JOB_ID"
mkdir -p "$WARP_CACHE_PATH"
cd "$ROOT/source"
"$PY" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name(0))'
"$PY" scripts/karolina_z1_discovery.py --phase smoke --index "$SLURM_ARRAY_TASK_ID" --campaign "$ROOT"
"$PY" scripts/karolina_z1_discovery.py --phase benchmark --index "$SLURM_ARRAY_TASK_ID" --campaign "$ROOT"
"$PY" - "$ROOT" "$SLURM_ARRAY_TASK_ID" <<'EVAL_BENCH_PY'
import hashlib,json,subprocess,sys,time
from pathlib import Path
from scripts.karolina_z1_discovery import evaluation_command,run_spec,write_json
from scripts.vega_spline_speed_curriculum import source_identity
root=Path(sys.argv[1]); spec=run_spec(int(sys.argv[2]),iterations=2,worlds=32)
identity=source_identity(); checkpoint=root/'smoke'/spec['variant']/'train/model_1.pt'
output=root/'evaluation-benchmark'/spec['variant']; began=time.time()
subprocess.run(evaluation_command(spec,checkpoint,output,100),check=True)
if source_identity()!=identity: raise RuntimeError('source/assets drift during evaluation benchmark')
write_json(output/'timing.json',dict(variant=spec['variant'],attempts=96,seconds=time.time()-began,
           source_identity=identity,checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
           meaning='qualification throughput only; checkpoint trained2updates'))
EVAL_BENCH_PY
if [[ "$SLURM_ARRAY_TASK_ID" == 0 ]]; then
 "$PY" -m pytest -q tests/test_spline_learning_variants.py tests/test_sampled_pd500_startup.py tests/test_karolina_z1_discovery.py tests/test_spline_speed_variants.py tests/test_spline_overnight_evaluation.py tests/test_spline_startup_diagnostic.py --junitxml="$ROOT/qualification-tests.xml" > "$ROOT/qualification-tests.log" 2>&1
 "$PY" scripts/spline_startup_diagnostic.py --task Unitree-Z1-Hammer-Quintic-ThreeStarts-SplineSpeedCurriculum-Observation --checkpoint "$ROOT/checkpoints/O21-500.pt" --checkpoint-sha256 58f515120986b054a476a9700db71ed79c4f63ad9088dd5839919db3ac6a6745 --output "$ROOT/startup-final-O21" --device cuda:0 --seed 20261010 --num-envs 24
fi
