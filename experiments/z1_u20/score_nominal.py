"""Rescore a completed U20 nominal replay with the archived physical and path gates."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys


PACKAGE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    args = parser.parse_args()
    config = json.loads((PACKAGE / "stages.json").read_text())
    sys.path.insert(0, str(PACKAGE / config["nominal_scorer"]))
    from score_wave import score

    replay = args.replay
    phase = json.loads((replay / "phase-report.json").read_text())
    if sha256((replay / "tracking.pt").read_bytes()).hexdigest() != phase["trace_sha256"]:
        raise ValueError(f"Trace does not match the saved phase report in {replay}")
    protocol = json.loads((replay / "evaluation-protocol.json").read_text())
    if protocol["checkpoint_sha256"] != phase["checkpoint"]:
        raise ValueError(f"Evaluation and phase report disagree on the checkpoint in {replay}")
    row = score(replay)
    fields = ("frames", "tracking", "productive", "simultaneous", "crossings",
              "whole_speed_max_rad_s", "path_rmse_mm")
    result = {field: row[field] for field in fields}
    result["training_run"] = protocol["training_run"]
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
