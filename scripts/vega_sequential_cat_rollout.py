"""Run a bounded same-device .5/.5/.75 CatPPO rollout repeatability gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.cat_rollout_audit_schema import (
    validate_baseline_repeatability,
    validate_dose_intervention_compatibility,
)


def run_sequential_gate(
    output: Path,
    training_campaign: Path,
    *,
    audit_runner=None,
    device="cuda:0",
    num_worlds: int = 96,
) -> dict:
    """Run A, A, then B; never launch B unless the exact A/A gate passes."""
    if audit_runner is None:
        from scripts.vega_cat_rollout_audit import run_audit

        audit_runner = run_audit
    output, training_campaign = Path(output), Path(training_campaign)
    output.mkdir(parents=True, exist_ok=False)
    baseline_a = audit_runner(
        0, training_campaign, output / "baseline-a", device=device, num_worlds=num_worlds,
    )
    baseline_b = audit_runner(
        0, training_campaign, output / "baseline-b", device=device, num_worlds=num_worlds,
    )
    try:
        repeatability = validate_baseline_repeatability(baseline_a, baseline_b)
    except ValueError as exc:
        report = {
            "schema_version": "cat_sequential_repeatability_v1",
            "status": "baseline_repeatability_failed",
            "baseline_repeatable": False,
            "baseline_failure": str(exc),
            "target_run_started": False,
            "training_updates": 0,
            "matched_dose_comparison_allowed": False,
            "generalized_research_conclusion_allowed": False,
        }
        _write_report(output, report)
        print("CAT_SEQUENTIAL_GATE_COMPLETED", json.dumps(report), flush=True)
        return report

    target = audit_runner(
        1, training_campaign, output / "target-0p75", device=device, num_worlds=num_worlds,
    )
    try:
        intervention_match = validate_dose_intervention_compatibility(baseline_b, target)
    except ValueError as exc:
        report = {
            "schema_version": "cat_sequential_repeatability_v1",
            "status": "target_completed_initial_conditions_mismatch",
            "baseline_repeatable": True,
            "baseline_repeatability": repeatability,
            "target_run_started": True,
            "target_pair_failure": str(exc),
            "training_updates": 0,
            "matched_dose_comparison_allowed": False,
            "generalized_research_conclusion_allowed": False,
        }
        _write_report(output, report)
        print("CAT_SEQUENTIAL_GATE_COMPLETED", json.dumps(report), flush=True)
        return report

    report = {
        "schema_version": "cat_sequential_repeatability_v1",
        "status": "matched_intervention_completed",
        "baseline_repeatable": True,
        "baseline_repeatability": repeatability,
        "target_run_started": True,
        "intervention_match": intervention_match,
        "training_updates": 0,
        "matched_dose_comparison_allowed": True,
        "generalized_research_conclusion_allowed": False,
        "strict_identical_rollout_pair_status": "not_required_for_dose_intervention",
    }
    _write_report(output, report)
    print("CAT_SEQUENTIAL_GATE_COMPLETED", json.dumps(report), flush=True)
    return report


def _write_report(output: Path, report: dict) -> None:
    (output / "gate.json").write_text(json.dumps(report, indent=2) + "\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-campaign", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-worlds", type=int, default=96)
    args = parser.parse_args(argv)
    report = run_sequential_gate(
        args.output,
        args.training_campaign,
        device=args.device,
        num_worlds=args.num_worlds,
    )
    if report["status"] == "matched_intervention_completed":
        return 0
    if report["status"] == "baseline_repeatability_failed":
        return 2
    return 3


if __name__ == "__main__":
    raise SystemExit(main())
