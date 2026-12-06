"""Check the realized model, reset state and evaluation protocol against every assigned case."""
import json
import os
from pathlib import Path
import sys
import torch

folder = Path(sys.argv[1])
def read(name):
    return json.loads((folder / name).read_bytes())
def tensor(values):
    return torch.as_tensor(values, dtype=torch.float64)
def check(actual, expected):
    torch.testing.assert_close(tensor(actual), tensor(expected), rtol=2e-6, atol=3e-7)

panel = json.loads(Path(os.environ["U20_FIXED_PANEL"]).read_bytes())
batch = int(os.environ["U20_PANEL_BATCH"])
repeat = int(os.environ["U20_PANEL_REPEAT"])
cases = [c for c in panel["cases"] if c["batch"] == batch]
assert [c["world_index"] for c in cases] == list(range(32))
def given(field):
    return tensor([c[field] for c in cases])

draws = read("domain-draws.json")
assert draws["frame"] == [0] * 32
factors = draws["physics"]["factors"]
mass, friction, offsets = [factors[k] for k in ("mass","friction","offsets")]
scale = given("hammer_mass_and_inertia_multiplier")
check(mass["effective_mass_kg"], scale * mass["nominal_mass_kg"])
check(mass["effective_inertia_kg_m2"], scale[:,None] * tensor(mass["nominal_inertia_kg_m2"]))
expected_mu = tensor(friction["nominal_friction"]).expand(32,-1).clone()
expected_mu[:,:2] *= given("effective_sliding_friction_multiplier")[:,None]
check(friction["effective_pair_friction"], expected_mu)
check(tensor(draws["q_initial_rad"]) - tensor(draws["q_base_rad"]), given("physical_start_offset_j1_j6_rad"))
check(draws["nail_offset_m"], given("nail_offset_xyz_m"))
site, anchor = tensor(draws["actual_nail_site_m"]), tensor(draws["reference_anchor_m"])
check(site[:,:2], anchor[:,:2])
check(site[:,2]-anchor[:,2], given("nail_offset_xyz_m")[:,2])
check(tensor(offsets["effective_default_rad"])-tensor(offsets["nominal_default_rad"]), given("encoder_bias_j1_j6_rad"))
noise = read("encoder-panel.json")
check(noise["draw_rad"], given("encoder_bias_j1_j6_rad"))
assert noise["base_seed"] == panel["noise_seed_base_by_repeat_and_batch"][repeat][batch]
