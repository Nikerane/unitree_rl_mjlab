#!/bin/bash
set -euo pipefail
stage=$(cd "${VEGA_RUN_DIR:-$SLURM_SUBMIT_DIR}" && pwd -P)
[[ $stage == /ceph/hpc/data/d2026d06-166-users/z1-u20-k8-4096-to400-206-v1 ]]
export QUALIFIED_STAGE="$stage/../z1-u20-sbto-native-std206-k8-v1"
export PARENT_RUN="$stage/../z1-u20-k8-100-envs-206-v1/runs/4096"
export SOURCE_CHECKPOINT="$PARENT_RUN/train/model_99.pt"
test -s "$QUALIFIED_STAGE/PASS"
printf '%s  %s\n' 5d1365b5ebaf3bb8134a7831cd693ecdb11d8ca84c083a3e79054fbf339d0d2a "$SOURCE_CHECKPOINT" | sha256sum -c -
mode=preflight
parent="$HOME/z1-checks/z1-u20-overnight-20261130-v1"
[[ $mode == preflight || $mode == train ]]
base=$HOME/z1-checks
previous="$base/z1-impulse-top-pilot-sEeT1Hp6/unit-reward-sweep-v2"
work=$(mktemp -d "/tmp/z1-u20-${SLURM_JOB_ID}-XXXXXX")
trap 'rm -rf -- "$work"' EXIT
(cd "$stage" && sha256sum -c sources.sha256)
(cd "$QUALIFIED_STAGE" && sha256sum --quiet -c sources.sha256)
[[ -n ${VEGA_RUN_DIR:-} && $(pwd -P) == "$stage" ]]
scontrol show job -o "$SLURM_JOB_ID" > "$stage/allocation.txt"
grep -Fq "WorkDir=$stage" "$stage/allocation.txt"
grep -Fq "gres/gpu=1" "$stage/allocation.txt"
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv > "$stage/gpu.csv"
printf '%s  %s\n' 0530bb0b6039abec65e65cde03b3317b5255969aff4417910f628bcd6b54c5e5 "$parent/sources.sha256" | sha256sum -c -
(cd "$parent" && sha256sum --quiet -c sources.sha256)
(cd "$base" && sha256sum -c "$parent/inputs.sha256")

archive="$base/u22-llm12h-nxCxjMwN/python-runtime.tar.gz"
if [[ $mode == preflight ]]; then
  printf '%s  %s\n' 08ce96bf72d072eaccd2450048e922d1bcdfac48599c9ff17630639a040c7ec9 "$archive" | sha256sum -c -
fi
lib=/cvmfs/sling.si/modules/el7/software
export GIT_PYTHON_GIT_EXECUTABLE=$lib/git/2.45.1-GCCcore-13.3.0/bin/git
export PATH="${GIT_PYTHON_GIT_EXECUTABLE%/*}:$PATH"
export LD_LIBRARY_PATH="$lib/libiconv/1.17-GCCcore-13.3.0/lib:$lib/zlib/1.3.1-GCCcore-13.3.0/lib"
cd "$work"
tar xzf "$archive"
tar xzf "$base/z1-fixed-coverage-riu5uru0/fixed-narrow-500/inputs.tar.gz"
tar xzf "$base/z1-kx-overnight-3VrNOmGj/accuracy/stage/eval-extras.tar.gz"
cp -r "$parent/scripts" "$parent/src" source/
cp "$QUALIFIED_STAGE"/runtime/scripts/*.py source/scripts/
cp "$QUALIFIED_STAGE/runtime/sampled_pd500.py" source/src/tasks/hammer/mdp/
cp "$QUALIFIED_STAGE/runtime/rl/u20_lagrangian.py" source/src/tasks/hammer/rl/
cp replay/pilot_{train,test}.json source/src/tasks/hammer/config/z1/data/recorded_tracking_v1/
export PYTHONHOME=$(echo "$work"/cpython-*-linux-x86_64-gnu)
export PYTHONPATH="$work/source:$work/site-packages" PYTHONNOUSERSITE=1
export TMPDIR="$work" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MUJOCO_GL=egl
export Z1_STUDY_CACHE="$work/warp-cache" XDG_CACHE_HOME="$work/cache" CUDA_CACHE_PATH="$work/cuda-cache"
export U20_IK_BANK="$QUALIFIED_STAGE/ik-state-bank.pt"
export Z1_IMPULSE_TOP_CONTACT=1 Z1_PILOT_CAT_CONSTRAINT=combined
unset Z1_STRIKE_ACCURACY Z1_PILOT_CAT_MODE
py=("$PYTHONHOME/bin/python3.12" -S -B)
cd source
"${py[@]}" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'
receipt="$stage/preflight-$SLURM_JOB_ID"
select_arm() {
  local row
  row=$(sed -n "$(($1+1))p" "$QUALIFIED_STAGE/wave.tsv")
  IFS=$'\t' read -r name clock arm beta idx radius gain speed_weight zero_share <<< "$row"
  test -n "$name"
  export U20_TRAINING_SEED="2026110${name##*-}" U20_STARTUP_AGGREGATION=survival
  export U20_PPO_ARM="${name%-*}"
  case "${name%-*}" in
    warm|fresh) export U20_STARTUP_SCALE=.95;;
    *) exit 2;;
  esac
  export U20_EXACT_ZERO_SHARE="$zero_share" U20_EXEC_TARGET_CAP=0 U20_COMMAND_RATE_PMAX=.25
  export U20_OVERSPEED_MODE=soft U20_FRESH_INITIAL_LR=0.00001
  export U20_ABSOLUTE_RATE_WEIGHT="$radius" U20_RTT_GAIN="$gain" U20_SPEED_WEIGHT="$speed_weight"
  args=(--u20-screen --constraint-arm "$arm" --clock-mode "$clock" --study pilot --pilot-two-term --arm preview --seed-index "$idx" --coefficient 1750
        --impulse-shape tanh --impulse-delay-ms 200 --impulse-beta "$beta" --impulse-weight .1 --tracking-budget .9
        --training-trajectory U20 --peak-torque-caps-nm 42.87 89.25 45.34 34.20 38.43 10.37)
  launch=("${py[@]}" "$stage/continuation.py" --trainer "$work/source/scripts/z1_u22_timed_pair.py" "${args[@]}")
}

select_arm 0
mkdir -p "$receipt"
for gate in validate_rewards verify_contact_sensor verify_reward_setup; do
  "${py[@]}" "docs/research/reward-design/$gate.py" > "$receipt/$gate.log" 2>&1
done
grep -Fq 'ALL PHASES PASSED' "$receipt/validate_rewards.log"
"${py[@]}" -m pytest -q tests/test_impact_progress_reward.py tests/test_impulse_bound.py tests/test_impulse_constraint.py tests/test_delivered_impulse_reward.py tests/test_cat_soft_hook.py "$parent/test_tracking_budget.py" "$QUALIFIED_STAGE/test_screen.py" "$QUALIFIED_STAGE/runtime/test_clock.py" "$QUALIFIED_STAGE/runtime/test_relative.py" > "$receipt/tests.log" 2>&1
grep -Fq '179 passed' "$receipt/tests.log"
printf '%s\n' "$receipt" > "$stage/PASS"

train="$stage/train"
if [[ ! -s "$train/qualified.json" ]]; then
  "${launch[@]}" --worlds 4096 --output "$train" > "$stage/training.log" 2>&1
fi
for completed in 200 400; do
  model="$train/model_$((completed-1)).pt"
  dest="$stage/eval-$completed"
  "${launch[@]}" --worlds 32 --output "$dest" --evaluate "$model" --evaluation-role train-fit > "$stage/replay-$completed.log" 2>&1
  cmp "$dest/initial-context.json" "$PARENT_RUN/eval/initial-context.json"
  "${py[@]}" "$QUALIFIED_STAGE/verify_rate.py" "$dest" "$radius" "$gain"
  "${py[@]}" "$QUALIFIED_STAGE/verify_soft_command.py" eval "$dest" "$completed"
  "${py[@]}" "$parent/check_lag.py" --eval "$dest" --output "$dest/physical-costs.json"
  "${py[@]}" "$QUALIFIED_STAGE/analysis/phase_report.py" "$dest" --bank "$work/replay/pilot_train.json" --output "$dest/phase-report.json"
done
