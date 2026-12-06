"""Frozen U20 domain inputs, addressed by the native world ids across resets."""
import json
import os
from functools import lru_cache

import torch

with open(os.environ["U20_FIXED_PANEL"]) as file:
    panel = json.load(file)
batch = int(os.environ["U20_PANEL_BATCH"])
repeat = int(os.environ["U20_PANEL_REPEAT"])
cases = [row for row in panel["cases"] if row["batch"] == batch]
assert [row["world_index"] for row in cases] == list(range(32))
noise_base = panel["noise_seed_base_by_repeat_and_batch"][repeat][batch]


@lru_cache(maxsize=None)
def values(name, device):
    return torch.tensor([row[name] for row in cases], device=device, dtype=torch.float32).reshape(32, -1)


def take(name, ids):
    return values(name, ids.device)[ids]
