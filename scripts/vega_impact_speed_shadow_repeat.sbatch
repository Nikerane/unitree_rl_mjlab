#!/usr/bin/env bash
#SBATCH --job-name=z1-shadow-repeat
#SBATCH --account=d2026d06-166-users
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=/cephhome/eunikhilr/campaigns/z1-impact-speed-policy-shadow-20260930-r3/logs/%j.out
#SBATCH --error=/cephhome/eunikhilr/campaigns/z1-impact-speed-policy-shadow-20260930-r3/logs/%j.err

set -euo pipefail
module load git

readonly CAMPAIGN="/cephhome/eunikhilr/campaigns/z1-impact-speed-policy-shadow-20260930-r3"
readonly TRAINING="/cephhome/eunikhilr/campaigns/z1-three-route-speed-20260925.yctE0R"
readonly SOURCE="$TRAINING/source"
readonly TEST_DEPS="$TRAINING/test-deps"
readonly INPUT="$CAMPAIGN/input"
readonly OVERLAY="$CAMPAIGN/overlay"
readonly PY="/cephhome/eunikhilr/repos/unitree_rl_mjlab/.venv/bin/python"
readonly NUM_ENVS=192
readonly SHADOW_POST_ONSET_HORIZON_S=0.5
readonly SHADOW_HARD_CAP_FROM_RESET_S=1.0

export PYTHONPATH="$OVERLAY:$SOURCE:$TEST_DEPS"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MUJOCO_GL=egl

cd "$SOURCE"
sha256sum -c "$TRAINING/source.sha256" > "$CAMPAIGN/source-check.log"
"$PY" "$INPUT/scripts/stage_impact_speed_baseline_overlay.py" \
    --source-root "$INPUT" --output "$OVERLAY" \
    --import-root "$SOURCE" --import-root "$TEST_DEPS" --python "$PY" \
    > "$CAMPAIGN/overlay-stage.json"
"$PY" "$INPUT/scripts/stage_impact_speed_baseline_overlay.py" \
    --verify-only --overlay "$OVERLAY" \
    --import-root "$SOURCE" --import-root "$TEST_DEPS" --python "$PY" \
    > "$CAMPAIGN/overlay-import-check.json"
"$PY" -c 'import importlib.metadata as m, json, platform, sys, torch; assert torch.cuda.is_available(); p=torch.cuda.get_device_properties(0); names=("torch", "mujoco", "warp-lang", "mjlab", "rsl-rl-lib"); versions={n: next((d.version for d in m.distributions() if (d.metadata.get("Name") or "").lower()==n.lower()), None) for n in names}; print(json.dumps({"python": sys.version, "platform": platform.platform(), "torch": torch.__version__, "cuda_runtime": torch.version.cuda, "gpu": torch.cuda.get_device_name(0), "gpu_memory_bytes": p.total_memory, "gpu_compute_capability": [p.major, p.minor], "packages": versions}, sort_keys=True))' \
    > "$CAMPAIGN/runtime-check.json"
"$PY" -m pytest -q "$INPUT/tests/test_contact_trace.py" \
    "$INPUT/tests/test_impact_speed_evaluation.py" \
    > "$CAMPAIGN/observer-tests.log" 2>&1

run_eval() {
    local run_index="$1"
    local train_seed="$2"
    local mode="$3"
    local expected_sha="$4"
    local matched_goal="$5"
    local checkpoint="$TRAINING/runs/run-$run_index/train/model_49.pt"
    local output="$CAMPAIGN/evaluations/run-$run_index-seed-$train_seed"
    export WARP_CACHE_PATH="$CAMPAIGN/cache/${SLURM_JOB_ID}_${run_index}_${train_seed}"
    mkdir -p "$WARP_CACHE_PATH"
    printf '%s  %s\n' "$expected_sha" "$checkpoint" | sha256sum -c -

    local args=(
        --task Unitree-Z1-Hammer-Quintic-ThreeStarts-ImpactSpeed
        --checkpoint "$checkpoint"
        --speed-bounds 1.5 2.2 --speed-cost 0.8493676
        --seed 20260928 --num-envs "$NUM_ENVS" --mode "$mode"
        --output "$output" --device cuda:0
        --sampled-pd500 --sampled-pd500-gain-mode variable
        --measurement-protocol common-window --trace-contact --post-terminal-shadow
        --shadow-post-onset-horizon-s "$SHADOW_POST_ONSET_HORIZON_S"
        --shadow-hard-cap-from-reset-s "$SHADOW_HARD_CAP_FROM_RESET_S"
    )
    if [[ "$mode" == "external" ]]; then
        args+=(--goals "$matched_goal")
    fi
    "$PY" "$OVERLAY/evaluate_impact_speed.py" "${args[@]}"
}

# Repeat the exact six frozen checkpoints and reset seed from R2, changing only
# the evaluation-only post-onset recording horizon from 0.25 s to 0.5 s.
run_eval 0 10 external b424dd34e6d00bdc3117ec8bfa4e33d5655d28ec5d58cf14a858eac3dc0cabd6 1.50
run_eval 1 10 policy   5d106461e602fbbfe5a1ab9c97b4d860298bfb3760ec6384a3fdb1dc3eb43f54 -
run_eval 2 11 external 771fa14c539665bdf54026fb65caa4571a581eb5079658dcb75bf5384fe7633f 1.63
run_eval 3 11 policy   89cd86ca904854a39143a173e0a77217ed5b82710b509b0b90a696dd07dcd689 -
run_eval 4 12 external 762574586bfe9cd2a64b367719026896cf7c411368449799ad0abb2ab59911cd 2.01
run_eval 5 12 policy   bdb0bc0a7c4445a29b2b75fb06b654d30c44627a07b8bdfaaef9276d36ac1ead -

printf 'Z1_POLICY_SHADOW_REPEAT_COMPLETED campaign=%s learning_updates=0 worlds_per_checkpoint=%s post_onset_horizon_s=%s hard_cap_from_reset_s=%s\n' \
    "$CAMPAIGN" "$NUM_ENVS" "$SHADOW_POST_ONSET_HORIZON_S" "$SHADOW_HARD_CAP_FROM_RESET_S"
