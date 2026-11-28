"""Run a bounded frozen-policy CaT component audit for the three saved checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


TASK = "Unitree-Z1-Hammer-Quintic-ThreeStarts-ImpactSpeed"
BOUNDS = (1.5, 2.2)
SPEED_COST = .8493676
EVALUATION_SEED = 20260926
EVALUATION_WORLDS = 384
BASELINE_MAX_P = .5
TARGET_MAX_P = .75
CHECKPOINTS = (
    {"run_index": 1, "seed": 10,
     "expected_sha256": "5d106461e602fbbfe5a1ab9c97b4d860298bfb3760ec6384a3fdb1dc3eb43f54"},
    {"run_index": 3, "seed": 11,
     "expected_sha256": "89cd86ca904854a39143a173e0a77217ed5b82710b509b0b90a696dd07dcd689"},
    {"run_index": 5, "seed": 12,
     "expected_sha256": "bdb0bc0a7c4445a29b2b75fb06b654d30c44627a07b8bdfaaef9276d36ac1ead"},
)


def checkpoint_spec(index: int) -> dict:
    if isinstance(index, bool) or not isinstance(index, int) or index not in range(len(CHECKPOINTS)):
        raise ValueError("array index must be 0..2")
    return dict(CHECKPOINTS[index])


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def evaluation_command(checkpoint: Path, output: Path, evaluator_script: Path) -> list[str]:
    return [
        sys.executable, str(evaluator_script),
        "--task", TASK,
        "--checkpoint", str(checkpoint),
        "--speed-bounds", str(BOUNDS[0]), str(BOUNDS[1]),
        "--speed-cost", str(SPEED_COST),
        "--seed", str(EVALUATION_SEED),
        "--num-envs", str(EVALUATION_WORLDS),
        "--mode", "policy",
        "--output", str(output),
        "--device", "cuda:0",
        "--sampled-pd500", "--sampled-pd500-gain-mode", "variable",
        "--measurement-protocol", "native",
        "--cat-dose-audit", "--cat-dose-target-max-p", str(TARGET_MAX_P),
    ]


def validate_summary(summary: dict, expected_checkpoint_hash: str) -> None:
    """Refuse any run that changes the frozen replay or safety contract."""
    try:
        conditions = summary["conditions"]
        if (summary["task"] != TASK or summary["seed"] != EVALUATION_SEED
                or summary["actor_status"] != "checkpoint" or summary["mode"] != "policy"
                or summary["learning_updates"] != 0
                or summary["checkpoint_sha256"] != expected_checkpoint_hash
                or summary["cat_dose_audit_enabled"] is not True
                or summary["cat_dose_target_max_p"] != TARGET_MAX_P
                or len(conditions) != 1):
            raise ValueError("summary identity, frozen-policy mode, or offline target differs")
        condition = conditions[0]
        if (condition["goal_mps"] is not None
                or condition["contract"]["speed_mode"] != "policy"
                or condition["contract"]["speed_bounds_mps"] != list(BOUNDS)
                or condition["contract"]["action_dim"] != 13
                or condition["contract"]["action_term_dims"] != [6, 6, 1]
                or condition["contract"]["action_terms"] != ["joint_position", "joint_stiffness", "strike_speed"]
                or condition["contract"]["action_type"] != "joint_position_variable_impedance_sampled_pd"
                or condition["contract"]["controller_identity"] != "sampled_vic500_v1"
                or condition["contract"]["sampled_pd"]["gain_mode"] != "variable"
                or condition["contract"]["sampled_pd"]["version"] != "variable_impedance_pd500_v1"
                or condition["measurement"]["protocol"] != "native"):
            raise ValueError("audit must preserve autonomous terminal-speed selection, learned joint impedance, and native timing")
        selector = condition["selector_validation"]
        if (selector["first_episode_count"] != EVALUATION_WORLDS
                or selector["expected_per_episode"] != 1
                or selector["episodes_with_expected_count"] != EVALUATION_WORLDS
                or selector["total_selections"] != EVALUATION_WORLDS):
            raise ValueError("policy must select exactly one terminal speed per first episode")
        cat = condition["contract"]["safety"]["cat_soft"]
        if (cat["max_p"] != BASELINE_MAX_P or cat["min_p"] != 0.
                or cat["tau"] != .95 or cat["imp_max_p"] != .2
                or cat["limit"] != 3.1415 or cat["use_vel"] is not True
                or cat["use_impulse"] is not True or cat["vel_detection"] != "substep"
                or cat["imp_limit"] != [.369, .246, .738, .369, .246, .0164]
                or condition["contract"]["safety"]["substep_impulse"]["event_window_substeps"] != 200):
            raise ValueError("live CaT configuration differs from the prescribed .5 baseline")
        transfer = condition["checkpoint_transfer"]
        if (not isinstance(transfer, dict)
                or transfer["loaded_model_components"] != ["actor"]
                or transfer["restored_runner_state"] != ["common_step_counter"]
                or transfer["exact_impact_speed_contract_validated"] is not True
                or not transfer["checkpoint_contract_sha256"]
                or transfer["cat_ema_state"] != "fresh evaluator environment; not part of actor inference weights"):
            raise ValueError("checkpoint transfer semantics were not validated")
        audit = condition["cat_dose_audit"]
        if (audit["baseline_velocity_max_p"] != BASELINE_MAX_P
                or audit["offline_counterfactual_velocity_max_p"] != TARGET_MAX_P
                or audit["load_max_p_changed"] is not False
                or audit["dynamics_or_policy_changed"] is not False
                or audit["learning_updates"] != 0
                or audit["coverage"]["worlds"] != EVALUATION_WORLDS
                or audit["coverage"]["complete_episodes"] != EVALUATION_WORLDS
                or audit["coverage"]["incomplete_episodes"] != 0):
            raise ValueError("CaT attribution evidence is incomplete or has altered live settings")
        route_counts = condition["route_stratified"]["route_counts"]
        if set(route_counts) != {"-1", "0", "1"} or any(count <= 0 for count in route_counts.values()):
            raise ValueError("first-episode trace does not cover all three spline routes")
        if condition["cat_dose_trace"] != "cat-dose-trace.pt":
            raise ValueError("condition lacks the serialized component trace")
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("CaT dose audit summary is missing required evidence") from exc
    except ValueError as exc:
        if "missing required evidence" in str(exc):
            raise
        raise ValueError(f"frozen CaT dose audit contract violation: {exc}") from exc


def run_evaluation(index: int, training_campaign: Path, output_root: Path,
                   evaluator_script: Path) -> dict:
    spec = checkpoint_spec(index)
    checkpoint = (Path(training_campaign) / "runs" / f"run-{spec['run_index']}"
                  / "train" / "model_49.pt")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"saved policy checkpoint missing: {checkpoint}")
    checkpoint_hash = file_sha256(checkpoint)
    if checkpoint_hash != spec["expected_sha256"]:
        raise ValueError(f"checkpoint hash mismatch for run-{spec['run_index']}")

    result_dir = Path(output_root) / "audits" / f"seed-{spec['seed']}"
    if result_dir.exists():
        raise FileExistsError(f"refusing to overwrite CaT dose audit: {result_dir}")
    result_dir.mkdir(parents=True)
    evaluation_dir = result_dir / "evaluation"
    command = evaluation_command(checkpoint, evaluation_dir, Path(evaluator_script))
    subprocess.run(command, check=True)
    summary_path = evaluation_dir / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError("frozen-policy evaluator did not produce summary.json")
    summary = json.loads(summary_path.read_text())
    validate_summary(summary, checkpoint_hash)
    trace_path = evaluation_dir / "condition-0" / "cat-dose-trace.pt"
    if not trace_path.is_file():
        raise FileNotFoundError("frozen-policy evaluator did not preserve the CaT component trace")

    manifest = {
        "status": "completed",
        "training_run_index": spec["run_index"],
        "training_seed": spec["seed"],
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_hash,
        "evaluator_sha256": file_sha256(evaluator_script),
        "cat_dose_audit_module_sha256": file_sha256(Path(__file__).with_name("cat_dose_audit.py")),
        "runner_sha256": file_sha256(Path(__file__)),
        "evaluation_seed": EVALUATION_SEED,
        "worlds": EVALUATION_WORLDS,
        "route_counts": summary["conditions"][0]["route_stratified"]["route_counts"],
        "live_velocity_max_p": BASELINE_MAX_P,
        "offline_counterfactual_velocity_max_p": TARGET_MAX_P,
        "load_max_p": .2,
        "learning_updates": 0,
        "evaluation_summary": str(summary_path.relative_to(result_dir)),
        "component_trace": str(trace_path.relative_to(result_dir)),
        "component_trace_sha256": file_sha256(trace_path),
    }
    (result_dir / "completion.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True, type=int)
    parser.add_argument("--training-campaign", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--evaluator-script", required=True, type=Path)
    args = parser.parse_args(argv)
    result = run_evaluation(args.index, args.training_campaign, args.output, args.evaluator_script)
    print("CAT_DOSE_AUDIT_COMPLETED", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
