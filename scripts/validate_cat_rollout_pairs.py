"""Validate paired frozen-policy .5/.75 CaT audit initialization and trajectories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.cat_rollout_audit_schema import validate_paired_rollout_manifests


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "completion_json", nargs="+", type=Path,
        help="explicit completion.json files to validate (one .5/.75 pair per seed)",
    )
    parser.add_argument("--expected-seeds", nargs="+", type=int)
    args = parser.parse_args(argv)
    manifests = [json.loads(path.read_text()) for path in args.completion_json]
    pairs = validate_paired_rollout_manifests(manifests)
    seeds = sorted({pair["seed"] for pair in pairs})
    if args.expected_seeds is not None and seeds != sorted(args.expected_seeds):
        raise ValueError(f"validated seed pairs {seeds} differ from expected {sorted(args.expected_seeds)}")
    report = {
        "schema_version": "cat_rollout_pair_validation_v1",
        "completion_json": [str(path) for path in args.completion_json],
        "seeds": seeds,
        "pairs": pairs,
        "all_pairs_valid": True,
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
