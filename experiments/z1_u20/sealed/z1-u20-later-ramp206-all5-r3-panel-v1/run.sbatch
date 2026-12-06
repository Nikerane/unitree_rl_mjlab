#!/bin/bash
set -euo pipefail
stage=$(cd "${VEGA_RUN_DIR:-$SLURM_SUBMIT_DIR}" && pwd -P)
[[ "$stage" == /ceph/hpc/data/d2026d06-166-users/z1-u20-later-ramp206-all5-r3-panel-v1 ]]
held="${stage%-panel-v1}-v1"
[[ "$stage" == "$SLURM_SUBMIT_DIR" && "$stage" == "$VEGA_RUN_DIR" ]]
parent="$HOME/z1-checks/z1-u20-overnight-20261130-v1"
base=$HOME/z1-checks
work=$(mktemp -d "/tmp/z1-u20-${SLURM_JOB_ID}-XXXXXX")
trap 'rm -rf -- "$work"' EXIT
(cd "$stage" && sha256sum -c sources.sha256)
(cd "$held" && sha256sum --quiet -c sources.sha256)
printf '%s  %s\n' 0530bb0b6039abec65e65cde03b3317b5255969aff4417910f628bcd6b54c5e5 "$parent/sources.sha256" | sha256sum -c -
(cd "$parent" && sha256sum --quiet -c sources.sha256)
(cd "$base" && sha256sum -c "$parent/inputs.sha256")

archive="$base/u22-llm12h-nxCxjMwN/python-runtime.tar.gz"
{
  printf '%s  %s\n' 08ce96bf72d072eaccd2450048e922d1bcdfac48599c9ff17630639a040c7ec9 "$archive" | sha256sum -c -
}
lib=/cvmfs/sling.si/modules/el7/software
export GIT_PYTHON_GIT_EXECUTABLE=$lib/git/2.45.1-GCCcore-13.3.0/bin/git
export PATH="${GIT_PYTHON_GIT_EXECUTABLE%/*}:$PATH"
export LD_LIBRARY_PATH="$lib/libiconv/1.17-GCCcore-13.3.0/lib:$lib/zlib/1.3.1-GCCcore-13.3.0/lib"
cd "$work"
tar xzf "$archive"
tar xzf "$base/z1-fixed-coverage-riu5uru0/fixed-narrow-500/inputs.tar.gz"
tar xzf "$base/z1-kx-overnight-3VrNOmGj/accuracy/stage/eval-extras.tar.gz"
cp -r "$parent/scripts" "$parent/src" source/
cp "$held"/runtime/scripts/*.py source/scripts/
cp "$held/runtime/rl/u20_lagrangian.py" source/src/tasks/hammer/rl/
cp "$stage"/{fixed_panel,encoder,u20_physics_dr,u20_pose_dr,ladder}.py source/scripts/
cp "$stage/sampled_pd500.py" source/src/tasks/hammer/mdp/
cp replay/pilot_{train,test}.json source/src/tasks/hammer/config/z1/data/recorded_tracking_v1/
export PYTHONHOME=$(echo "$work"/cpython-*-linux-x86_64-gnu)
export PYTHONPATH="$work/source:$work/site-packages" PYTHONNOUSERSITE=1
export TMPDIR="$work" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MUJOCO_GL=egl
export Z1_STUDY_CACHE="$work/warp-cache" XDG_CACHE_HOME="$work/cache" CUDA_CACHE_PATH="$work/cuda-cache"
export U20_IK_BANK="$held/ik-state-bank.pt"
export Z1_IMPULSE_TOP_CONTACT=1 Z1_PILOT_CAT_CONSTRAINT=combined
unset Z1_STRIKE_ACCURACY Z1_PILOT_CAT_MODE
py=("$PYTHONHOME/bin/python3.12" -S -B)
cd source
"${py[@]}" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'
select_arm() {
  local row
  row=$(sed -n "$(($1+1))p" "$held/wave.tsv")
  IFS=$'\t' read -r name clock arm beta idx radius gain speed_weight zero_share <<< "$row"
  test -n "$name"
  export U20_EXACT_ZERO_SHARE="$zero_share"
  export U20_ABSOLUTE_RATE_WEIGHT="$radius" U20_RTT_GAIN="$gain" U20_SPEED_WEIGHT="$speed_weight"
  args=(--u20-screen --constraint-arm "$arm" --clock-mode "$clock" --study pilot --pilot-two-term --arm preview --seed-index "$idx" --coefficient 1750
        --impulse-shape tanh --impulse-delay-ms 200 --impulse-beta "$beta" --impulse-weight .1 --tracking-budget .9
        --training-trajectory U20 --peak-torque-caps-nm 42.87 89.25 45.34 34.20 38.43 10.37)
  launch=("${py[@]}" "$stage/fixed_panel_cap_replay.py" "${args[@]}")
}


export U20_EXEC_TARGET_CAP=0
arms=(constant-206 ramp-206)
for arm in "${arms[@]}"; do
  test -s "$held/runs/$arm/COMPLETE"
  sha256sum "$held/runs/$arm/train/model_199.pt"
done
export U20_FIXED_PANEL="$stage/panel.json" U20_PANEL_BATCH="$SLURM_ARRAY_TASK_ID"
receipt="$stage/results/batch-$U20_PANEL_BATCH"
mkdir -p "$receipt"
exec 9>"$receipt/allocation.lock"
flock -n 9
[[ ! -s $receipt/COMPLETE ]] || exit 0
for repeat in 0 1 2; do
  export U20_PANEL_REPEAT=$repeat
  for slot in 1; do
    pair="$receipt/repeat-$repeat-slot-$slot"
    mkdir -p "$pair"
    for index in "${!arms[@]}"; do
      cmd=${arms[$index]}
      if [[ $cmd == constant-206 ]]; then
        prior="$stage/../z1-u20-startup-cold206-all5-r2-panel-v1/results/batch-$U20_PANEL_BATCH"
        test -s "$prior/COMPLETE"
        pair_prior="$prior/repeat-$repeat-slot-$slot"
        test -s "$pair_prior/VERIFIED"
        matched=$(cat "$pair_prior/graded-206.txt")
        grep -Fxq "$matched" "$pair_prior/VERIFIED"
        printf '%s\n' "$matched" > "$pair/$cmd.txt"
        continue
      fi
      select_arm "$index"
      export U20_COMMAND_RATE_PMAX=.25
      export U20_OVERSPEED_MODE=soft U20_FRESH_INITIAL_LR=0.00001
      export U20_TRAINING_SEED="2026110${cmd##*-}" U20_STARTUP_AGGREGATION=survival
  case "${cmd%-*}" in
    constant|ramp) export U20_STARTUP_SCALE=.95;;
    *) exit 2;;
  esac
      model="$held/runs/$cmd/train/model_199.pt"
      attempt="$pair/command-$cmd-$SLURM_JOB_ID"
      "${launch[@]}" --worlds 32 --output "$attempt" --evaluate "$model" --evaluation-role train-fit > "$attempt.log" 2>&1
      "${py[@]}" "$stage/verify_draws.py" "$attempt"
      "${py[@]}" - "$attempt" "$model" "$U20_COMMAND_RATE_PMAX" <<'PYPROOF'
import hashlib, json, sys
from pathlib import Path
import torch

folder, model = (Path(s) for s in sys.argv[1:3])
command_ceiling = float(sys.argv[3])
protocol = json.loads((folder/"evaluation-protocol.json").read_text())
objective = json.loads((folder/"objective.json").read_text())
assert protocol["checkpoint_sha256"] == hashlib.sha256(model.read_bytes()).hexdigest()
assert protocol["checkpoint_objective_preserved"] and protocol["policy_actions"] == "mean"
assert protocol["evaluation_reference"]["ids"] == ["U20"]
assert "executed_target_slew" not in objective
assert objective["command_rate_cat"]["final_pmax"] == command_ceiling
assert objective["domain_randomization"]["training_factor"] == "all5"
assert objective["overspeed_continuation"]["mode"] in ("soft", "terminate")
assert not objective["overspeed_continuation"]["evaluation_cutoff_enabled"]
trace = torch.load(folder/"tracking.pt", weights_only=True, map_location="cpu")
assert objective["cat_family_ceiling_final"] == [.90, .50, .50]
assert trace[0]["active"].sum().item() == 32
PYPROOF
      "${py[@]}" "$held/verify_rate.py" "$attempt" "$radius" "$gain"
      "${py[@]}" "$held/verify_soft_command.py" eval "$attempt" 200
      printf '%s\n' "$attempt" > "$pair/$cmd.txt"
    done
    a=$(cat "$pair/${arms[0]}.txt")
    for cmd in "${arms[@]:1}"; do
      b=$(cat "$pair/$cmd.txt")
    cmp "$a/domain-draws.json" "$b/domain-draws.json"
    cmp "$a/initial-context.json" "$b/initial-context.json"
    "${py[@]}" - "$a" "$b" <<'PYNOISE'
from pathlib import Path
import json, sys
a, b = [json.loads((Path(p)/"encoder-panel.json").read_text()) for p in sys.argv[1:]]
assert a["base_seed"] == b["base_seed"] and a["draw_rad"] == b["draw_rad"]
assert a["initial_context_sha256"] == b["initial_context_sha256"]
shared = a["per_control_term"].keys() & b["per_control_term"].keys()
assert shared and all(a["per_control_term"][k] == b["per_control_term"][k] for k in shared)
PYNOISE
    done
    for cmd in "${arms[@]}"; do cat "$pair/$cmd.txt"; done > "$pair/VERIFIED"
  done
done
printf '%s\n' "$SLURM_JOB_ID" > "$receipt/COMPLETE"
