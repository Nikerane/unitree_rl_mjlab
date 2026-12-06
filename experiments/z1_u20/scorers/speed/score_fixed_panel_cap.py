"""Score each verified fixed-panel batch and report overall paired coverage."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from score_wave import score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--seed205", action="store_true")
    mode.add_argument("--midpoint205", action="store_true")
    mode.add_argument("--impulse206", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    panel = args.archive / "panel.json"
    assert sha256(panel.read_bytes()).hexdigest() == "f3c372b2c8d898803b7f6ed10644afc6207efcb999aed65fbdf0762d36402ba4"
    cases = json.loads(panel.read_text())["cases"]
    checkpoints = dict(line.split(maxsplit=1)[::-1]
                       for line in (args.archive / "checkpoints.sha256").read_text().splitlines())
    rows, batches = [], []
    seed205 = args.seed205 or args.midpoint205
    tight_cap = .045 if args.midpoint205 else .04
    slots_to_seeds = {1: 2026110205} if seed205 else {1: 2026110203, 2: 2026110204}
    if args.impulse206:
        slots_to_seeds = {1: 2026110206}
    settings = (.50, .75) if args.impulse206 else (.05, tight_cap)
    setting_key = "impulse_pmax" if args.impulse206 else "cap_rad"
    for complete in sorted((args.archive / "results").glob("batch-*/COMPLETE")):
        batch_dir = complete.parent
        batch = int(batch_dir.name.rsplit("-", 1)[1])
        batches.append(batch)
        batch_cases = [case for case in cases if case["batch"] == batch]
        assert [case["world_index"] for case in batch_cases] == list(range(32))
        xy_offset = torch.tensor([case["nail_offset_xyz_m"][:2] + [0.] for case in batch_cases])
        for repeat in range(3):
            for slot, seed in slots_to_seeds.items():
                pair = batch_dir / f"repeat-{repeat}-slot-{slot}"
                baseline, tight = (pair / Path(p).name for p in (pair / "VERIFIED").read_text().splitlines())
                assert (baseline / "initial-context.json").read_bytes() == (tight / "initial-context.json").read_bytes()
                for setting, folder in zip(settings, (baseline, tight), strict=True):
                    protocol = json.loads((folder / "evaluation-protocol.json").read_text())
                    row = score(folder, reference_xy_offset=xy_offset)
                    stage, run = ("fresh205", "held-205") if seed205 else ("slew90-r2", f"slew90-s{slot}")
                    if args.impulse206:
                        stage, run = ("fresh206" if setting == .50 else "fresh206-imp75"), "held040-206"
                        objective = json.loads((folder / "objective.json").read_text())
                        assert objective["cat_family_ceiling_final"] == [.90, setting, .50]
                        assert objective["executed_target_slew"]["max_joint_delta_rad"] == .04
                    elif setting == tight_cap:
                        stage += f"-cap{round(setting * 1000):03d}"
                    suffix = f"/z1-u20-speed-six-hour-{stage}/runs/{run}/train/model_199.pt"
                    expected, = (digest for path, digest in checkpoints.items() if path.endswith(suffix))
                    assert protocol["checkpoint_sha256"] == expected
                    assert row["seed"] == seed
                    rows.append(dict(batch=batch, repeat=repeat, checkpoint=expected, **{setting_key: setting}, **row))
    assert batches and len(rows) == 6 * len(slots_to_seeds) * len(batches)
    args.output.write_text(json.dumps({"completed_batches": batches, "tracking_alignment": "nail_xy",
                                      "rows": rows}, indent=2, allow_nan=False) + "\n")
    for seed in slots_to_seeds.values():
        for setting in settings:
            selected = [r for r in rows if r["seed"] == seed and r[setting_key] == setting]
            print(seed, setting, sum(r["simultaneous"] for r in selected), 32 * len(selected),
                  [sum(r["crossings"][i] for r in selected) for i in range(3)])


if __name__ == "__main__":
    main()
