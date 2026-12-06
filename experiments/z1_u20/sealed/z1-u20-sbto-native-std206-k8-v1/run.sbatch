#!/bin/bash
set -euo pipefail
stage=$(cd "${VEGA_RUN_DIR:-$SLURM_SUBMIT_DIR}" && pwd -P)
[[ $stage == /ceph/hpc/data/d2026d06-166-users/z1-u20-sbto-native-std206-k8-v1 ]]
mode=${1:?preflight or train}
parent="$HOME/z1-checks/z1-u20-overnight-20261130-v1"
[[ $mode == preflight || $mode == train ]]
base=$HOME/z1-checks
previous="$base/z1-impulse-top-pilot-sEeT1Hp6/unit-reward-sweep-v2"
work=$(mktemp -d "/tmp/z1-u20-${SLURM_JOB_ID}-XXXXXX")
trap 'rm -rf -- "$work"' EXIT
(cd "$stage" && sha256sum -c sources.sha256)
python3 "$stage/verify_allocation.py" "$stage" "$work" "$mode"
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
cp "$stage"/runtime/scripts/*.py source/scripts/
cp "$stage/runtime/sampled_pd500.py" source/src/tasks/hammer/mdp/
cp "$stage/runtime/rl/u20_lagrangian.py" source/src/tasks/hammer/rl/
cp replay/pilot_{train,test}.json source/src/tasks/hammer/config/z1/data/recorded_tracking_v1/
export PYTHONHOME=$(echo "$work"/cpython-*-linux-x86_64-gnu)
export PYTHONPATH="$work/source:$work/site-packages" PYTHONNOUSERSITE=1
export TMPDIR="$work" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MUJOCO_GL=egl
export Z1_STUDY_CACHE="$work/warp-cache" XDG_CACHE_HOME="$work/cache" CUDA_CACHE_PATH="$work/cuda-cache"
export U20_IK_BANK="$stage/ik-state-bank.pt"
export Z1_IMPULSE_TOP_CONTACT=1 Z1_PILOT_CAT_CONSTRAINT=combined
unset Z1_STRIKE_ACCURACY Z1_PILOT_CAT_MODE
py=("$PYTHONHOME/bin/python3.12" -S -B)
cd source
"${py[@]}" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'
receipt="$stage/preflight-$SLURM_JOB_ID"
select_arm() {
  local row
  row=$(sed -n "$(($1+1))p" "$stage/wave.tsv")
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
  launch=("${py[@]}" "$stage/pair/ppo_pair.py" --trainer "$work/source/scripts/z1_u22_timed_pair.py" "${args[@]}")
}
verify_training() {
  local folder=$1 updates=$2
  "${py[@]}" "$stage/check_training.py" "$folder" "$arm" "$beta" "$idx" "$updates" "$gain" "$radius"
  "${py[@]}" -c 'import json,sys; c=json.load(open(sys.argv[1]))["objective"]["reference_clock"]; assert c["version"]=="kyber_substep_v2" and c["mode"]==sys.argv[2] and c["rate_bounds"]=={"fixed1":[1.,1.],"half":[.5,.5],"mixed":[.5,1.],"learned":[.5,2.]}[sys.argv[2]] and c["action_index"]==6,c' "$folder/qualified.json" "$clock"
  "${py[@]}" -c 'import json,sys; q=json.load(open(sys.argv[1])); o=q["objective"]; w=float(sys.argv[2]); assert "relative_joint_targets" not in o and o["action_rate_penalty"]["weight"] == w; assert (q["checked_terminal_transitions"]["action_rate_cost_sum"] > 0) == (w > 0)' "$folder/qualified.json" "$radius"
  if [[ $arm == lag ]]; then
    "${py[@]}" "$stage/verify_lag.py" --train "$folder" --updates "$updates" --output "$folder/lag-ledger-proof.json"
  fi
  "${py[@]}" "$stage/check_dr_training.py" "$folder" "$updates"
  "${py[@]}" "$stage/verify_soft_command.py" train "$folder" "$updates"
  "${py[@]}" "$stage/verify_overspeed206.py" "$folder" "$updates"
  if [[ $updates == 200 ]]; then
    cmp "$folder/fresh-initial.json" "$(cat "$stage/PASS")/first-update-$name/fresh-initial.json"
  fi
}
evaluate() {
  local model=$1 dest=$2 log=$3 train=$4
  "${launch[@]}" --worlds 32 --output "$dest" --evaluate "$model" --evaluation-role train-fit > "$log" 2>&1
  "${py[@]}" "$stage/verify_rate.py" "$dest" "$radius" "$gain"
  "${py[@]}" "$stage/verify_soft_command.py" eval "$dest" 200
  if [[ $arm == lag ]]; then
    "${py[@]}" "$stage/verify_lag.py" --eval "$dest" --output "$dest/lag-physical-proof.json"
  fi
  cmp "$dest/initial-context.json" "$stage/bounded-32-context.json"
  "${py[@]}" "$parent/check_lag.py" --eval "$dest" --output "$dest/physical-costs.json"
  "${py[@]}" "$stage/analysis/phase_report.py" "$dest" --bank "$work/replay/pilot_train.json" --train "$train" --output "$dest/phase-report.json"
}
if [[ $mode == preflight ]]; then
  mkdir "$receipt"
  "${py[@]}" "$stage/check_speed.py" --device cuda:0 --output "$receipt/graded-family-sentinels.json"
  for gate in validate_rewards verify_contact_sensor verify_reward_setup; do
    "${py[@]}" "docs/research/reward-design/$gate.py" > "$receipt/$gate.log" 2>&1
  done
  grep -Fq 'ALL PHASES PASSED' "$receipt/validate_rewards.log"
  "${py[@]}" -m pytest -q tests/test_impact_progress_reward.py tests/test_impulse_bound.py tests/test_impulse_constraint.py tests/test_delivered_impulse_reward.py tests/test_cat_soft_hook.py "$parent/test_tracking_budget.py" "$stage/test_screen.py" "$stage/runtime/test_clock.py" "$stage/runtime/test_relative.py" > "$receipt/tests.log" 2>&1
  "${py[@]}" - "$receipt/clock-action-sentinels.json" <<'PYRATE'
import json, sys, torch
from scripts.u20_reference_clock import ReferenceClock
clock = ReferenceClock("learned", 3, "cuda:0", 19., 7.)
clock.advance(torch.tensor([-1., 0., 1.], device="cuda:0"))
rates = clock.rate.tolist()
assert rates == [.5, 1., 2.]
torch.testing.assert_close(clock.progress, torch.tensor(rates, device="cuda:0")/19.)
with open(sys.argv[1],"w") as f:
    json.dump({"device": "cuda:0", "actions": [-1,0,1], "rates": rates, "delta_phase": clock.progress.tolist()}, f)
PYRATE
  reference="$stage/../z1-u20-velocity-scale206-all5-v1/runs/scale1-206"
  reference_eval="$reference/$(cat "$reference/COMPLETE")"
  for i in 0; do
    select_arm "$i"
    cold="$receipt/first-update-$name"
    "${launch[@]}" --worlds 128 --smoke --output "$cold" > "$cold.log" 2>&1
    cmp "$cold/execution-timing.json" "$parent/runs/off-b4-s1/final-execution-timing.json"
    verify_training "$cold" 1
    test -s "$cold/first-live-sampling.json"
    evaluate "$cold/model_0.pt" "$receipt/eval-$name" "$receipt/eval-$name.log" "$cold"
    cmp "$reference_eval/initial-context.json" "$receipt/eval-$name/initial-context.json"
  done
  "${py[@]}" "$stage/verify_coefficient.py" "$receipt/first-update-warm-206" "$stage/../z1-u20-sbto-native-std206-v1/runs/warm-206/train"
  printf '%s\n' "$receipt" > "$stage/PASS.tmp"
  mv "$stage/PASS.tmp" "$stage/PASS"
  exit 0
fi
test -s "$stage/PASS"
select_arm "$SLURM_ARRAY_TASK_ID"
result="$stage/runs/$name"
mkdir -p "$result"
exec 9>"$result/allocation.lock"
flock -n 9 || { echo "Another allocation is executing $name"; exit 1; }
[[ ! -f $result/COMPLETE ]] || exit 0
if [[ ! -e $result/train && ! -L $result/train ]]; then
  shopt -s nullglob
  candidates=()
  for folder in "$result"/train-*; do
    if [[ -s $folder/model_199.pt ]]; then candidates+=("$folder"); fi
  done
  if (( ${#candidates[@]} > 1 )); then
    echo "Multiple final checkpoints already exist for $name; inspect their receipts" >&2
    exit 1
  elif (( ${#candidates[@]} == 1 )); then
    train=${candidates[0]}
  else
    train="$result/train-$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
    [[ ! -e $train ]] || { echo "Partial allocation already exists: $train" >&2; exit 1; }
    "${launch[@]}" --worlds 1024 --output "$train" > "$result/training-$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}.log" 2>&1
  fi
  verify_training "$train" 200
  ln -s "$(basename "$train")" "$result/.train-publish.$$"
  mv "$result/.train-publish.$$" "$result/train"
fi
train="$result/train"
verify_training "$train" 200
dest="$result/eval-$SLURM_JOB_ID"
evaluate "$train/model_199.pt" "$dest" "$result/eval-$SLURM_JOB_ID.log" "$train"
cmp "$(cat "$stage/PASS")/eval-$name/initial-context.json" "$dest/initial-context.json"
printf '%s\n' "$(basename "$dest")" > "$result/COMPLETE.tmp"
mv "$result/COMPLETE.tmp" "$result/COMPLETE"
