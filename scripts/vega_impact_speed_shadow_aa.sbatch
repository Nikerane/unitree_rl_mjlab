#!/usr/bin/env bash
#SBATCH --job-name=z1-shadow-aa
#SBATCH --account=d2026d06-166-users
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=/cephhome/eunikhilr/campaigns/z1-impact-speed-policy-shadow-aa-20260930-a370/logs/%j.out
#SBATCH --error=/cephhome/eunikhilr/campaigns/z1-impact-speed-policy-shadow-aa-20260930-a370/logs/%j.err

set -euo pipefail
module load git

# New campaign: preserve the original R3 artifacts and use them only as the
# frozen input/source reference for a same-protocol, evaluation-only repeat.
readonly CAMPAIGN="/cephhome/eunikhilr/campaigns/z1-impact-speed-policy-shadow-aa-20260930-a370"
readonly REFERENCE="/cephhome/eunikhilr/campaigns/z1-impact-speed-policy-shadow-20260930-r3"
readonly TRAINING="/cephhome/eunikhilr/campaigns/z1-three-route-speed-20260925.yctE0R"
readonly SOURCE="$TRAINING/source"
readonly TEST_DEPS="$TRAINING/test-deps"
readonly INPUT="$REFERENCE/input"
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

run_policy_eval() {
    local run_index="$1"
    local train_seed="$2"
    local expected_sha="$3"
    local checkpoint="$TRAINING/runs/run-$run_index/train/model_49.pt"
    local output="$CAMPAIGN/evaluations/run-$run_index-seed-$train_seed"
    export WARP_CACHE_PATH="$CAMPAIGN/cache/${SLURM_JOB_ID}_${run_index}_${train_seed}"
    mkdir -p "$WARP_CACHE_PATH"
    [[ ! -e "$output" ]] || {
        printf 'Refusing to overwrite existing repeat output: %s\n' "$output" >&2
        return 1
    }
    printf '%s  %s\n' "$expected_sha" "$checkpoint" | sha256sum -c -

    "$PY" "$OVERLAY/evaluate_impact_speed.py" \
        --task Unitree-Z1-Hammer-Quintic-ThreeStarts-ImpactSpeed \
        --checkpoint "$checkpoint" \
        --speed-bounds 1.5 2.2 --speed-cost 0.8493676 \
        --seed 20260928 --num-envs "$NUM_ENVS" --mode policy \
        --output "$output" --device cuda:0 \
        --sampled-pd500 --sampled-pd500-gain-mode variable \
        --measurement-protocol common-window --trace-contact --post-terminal-shadow \
        --shadow-post-onset-horizon-s "$SHADOW_POST_ONSET_HORIZON_S" \
        --shadow-hard-cap-from-reset-s "$SHADOW_HARD_CAP_FROM_RESET_S"

    "$PY" -c 'import json, pathlib, sys; p=pathlib.Path(sys.argv[1]); s=json.loads(p.read_text()); assert s["mode"]=="policy" and s["learning_updates"]==0 and s["checkpoint_sha256"]==sys.argv[2], (s.get("mode"), s.get("learning_updates"), s.get("checkpoint_sha256")); print("Verified evaluation-only policy summary:", p)' \
        "$output/summary.json" "$expected_sha"
    sha256sum "$output/summary.json" "$output/episodes.jsonl" \
        "$output/condition-0/contact-trace.pt" \
        "$output/condition-0/contact-trace.json" \
        > "$output/artifact-sha256.txt"
}

# These are the three policy-selected terminal-speed checkpoints used in R3.
# The external-speed rows are intentionally omitted from this repeat.
run_policy_eval 1 10 5d106461e602fbbfe5a1ab9c97b4d860298bfb3760ec6384a3fdb1dc3eb43f54
run_policy_eval 3 11 89cd86ca904854a39143a173e0a77217ed5b82710b509b0b90a696dd07dcd689
run_policy_eval 5 12 bdb0bc0a7c4445a29b2b75fb06b654d30c44627a07b8bdfaaef9276d36ac1ead

printf 'Z1_POLICY_SHADOW_AA_COMPLETED campaign=%s learning_updates=0 worlds_per_checkpoint=%s post_onset_horizon_s=%s hard_cap_from_reset_s=%s\n' \
    "$CAMPAIGN" "$NUM_ENVS" "$SHADOW_POST_ONSET_HORIZON_S" "$SHADOW_HARD_CAP_FROM_RESET_S"
