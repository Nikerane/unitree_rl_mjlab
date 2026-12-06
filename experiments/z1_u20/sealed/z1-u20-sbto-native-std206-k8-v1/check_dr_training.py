"""Verify the live all-five DR objective and cold/warm reset receipts."""

import json
import os
from pathlib import Path
import sys

folder = Path(sys.argv[1])
updates = int(sys.argv[2])
objective = json.loads((folder / "objective.json").read_text())
dr = objective["domain_randomization"]
assert dr["training_factor"] == "all5"
assert dr["active_factors"] == ["mass", "friction", "nail", "initial_q", "offsets"]
assert dr["training_draw_seed"] == objective["seed"] == int(os.environ["U20_TRAINING_SEED"])
assert objective["shared_encoder"]["feedback"].endswith("at 2 ms")
assert objective["shared_encoder"]["reward_and_constraints"] == "true physical state"
assert objective["reference_state_initialization"]["zero_branch_probability"] == .5
assert objective["cat_family_ceiling_final"] == [.90, .50, .50]

if updates < 200:
    proof = json.loads((folder / "dr-reset-proof.json").read_text())
    assert set(proof) == {"frame_zero", "moving"}
    for kind, record in proof.items():
        assert all((frame == 0) == (kind == "frame_zero") for frame in record["frame"])
        q = [abs(delta) for row in record["q_delta"] for delta in row]
        assert .001 < max(q) <= .020001
        physical, visible = record["physical_site_m"], record["visible_target_anchor_m"]
        differences = [abs(a[2] - b[2]) for a, b in zip(physical, visible, strict=True)]
        assert .0001 < max(differences) <= .005001
        physics = record["physics"]["factors"]
        assert set(physics) == {"mass", "friction", "offsets"}
        for factor, lo, hi in (("mass", .95, 1.05), ("friction", .9, 1.1), ("offsets", -.01, .01)):
            entry = physics[factor]
            flat = [value for row in entry["sampled_value"] for value in row]
            assert all(lo - 1e-6 <= value <= hi + 1e-6 for value in flat)
            assert len(set(flat)) > 1
            if factor == "offsets":
                assert set(entry["draw_count"]) == {1}
                for nominal, sample, effective in zip(entry["nominal_default_rad"], entry["sampled_value"],
                                                       entry["effective_default_rad"], strict=True):
                    assert all(abs(n + d - e) < 1e-6 for n, d, e in zip(nominal, sample, effective, strict=True))
            elif factor == "mass":
                for mass, draw in zip(entry["effective_mass_kg"], flat, strict=True):
                    assert abs(mass - entry["nominal_mass_kg"] * draw) < 1e-6
            else:
                for pair, draw in zip(entry["effective_pair_friction"], flat, strict=True):
                    assert all(abs(value - nominal * draw) < 1e-6
                               for value, nominal in zip(pair[:2], entry["nominal_friction"][:2], strict=True))
