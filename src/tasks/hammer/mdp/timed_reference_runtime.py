"""Bind the recorded tracking bank to the existing native hammer task."""
from __future__ import annotations

import hashlib
import json
import math

import torch

from .human_reference import human_error, human_phase, reset_human_joints, reset_human_reference
from .ordered_reference import OrderedPolylineReference
from .timed_reference_bank import DATA_DIR, SPLITS, TimedReferenceBatch, load_reference_bank

MANIFEST_SHA256 = "75a2415fba681d9c94c7841c83f40b307929ba33ed3a3796aeda618e764c0424"


def _manifest():
    raw = (DATA_DIR / "manifest.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Recorded tracking manifest digest differs")
    return json.loads(raw)


def study_budget(cohort):
    return _manifest()["approved_protocol"]["cohorts"][cohort]


def validate_final_checkpoint(cohort, run, iteration, role):
    budget = study_budget(cohort)
    if (type(run) is not dict or set(run) != {"updates", "smoke", "worlds"} or type(run["smoke"]) is not bool
            or type(run["worlds"]) is not int or run["worlds"] < 1 or type(run["updates"]) is not int):
        raise ValueError("Invalid recorded study training run")
    if run["smoke"]:
        if (iteration, run["updates"]) != (0, 1):
            raise ValueError("Smoke checkpoint requires one complete update")
        if cohort == "main" and role == "test":
            raise ValueError("Main smoke checkpoints use train-fit evaluation to preserve the final five")
    elif (run["updates"], iteration, run["worlds"]) != (budget["ppo_updates"], budget["final_checkpoint"], 1024):
        raise ValueError("Study evaluation requires the final checkpoint of the cohort's production budget")


def load_study_bank(cohort, role):
    """Load only the authorized payload, with an independently pinned manifest."""
    if cohort not in SPLITS or role not in SPLITS[cohort]:
        raise ValueError("Unknown recorded tracking cohort or payload role")
    entry = _manifest()["banks"][f"{cohort}_{role}"]
    return load_reference_bank(DATA_DIR / entry["file"], entry["sha256"], role, SPLITS[cohort][role])


class ResetPreviews:
    """Time-zero relative targets, indexed only for worlds entering a new episode."""
    def __init__(self, bank, offsets_s, device):
        n = len(bank.records)
        fixed = TimedReferenceBatch(bank, n, device, 0, bank.ids, training=False)
        self._offsets = fixed.targets(torch.zeros(n, device=device), torch.zeros(n, 3, device=device), offsets_s)

    def __call__(self, indices, anchors):
        return anchors[:, None] + self._offsets[indices]


class StudyGeometry:
    """One ordered reader per eligible path, selected by the same bank as the timed target."""
    path_shape = "human_polyline"

    def __init__(self, batch):
        self.batch = batch
        self.num_envs, self.device = batch.num_envs, batch.device
        self._worlds = torch.arange(batch.num_envs, device=batch.device)
        self._indices = (list(range(len(batch.bank.records))) if batch.training else
                         sorted(set(batch.clip_index.tolist())))
        self._readers = []
        apex = []
        for index in self._indices:
            record = batch.bank.records[index]
            reader = OrderedPolylineReference(record.points_m, batch.num_envs, batch.device)
            self._readers.append(reader)
            distances = [math.dist(a, b) for a, b in zip(record.points_m, record.points_m[1:])]
            apex.append(sum(distances[:record.apex_index]) / sum(distances))
        self._apex = torch.tensor(apex, device=batch.device, dtype=torch.float32)
        self._lookup = torch.full((len(batch.bank.records),), -1, dtype=torch.long, device=batch.device)
        self._lookup[self._indices] = torch.arange(len(self._indices), device=batch.device)
        self.axis_tol = self._readers[0].axis_tol
        self._selection = self._lookup[batch.clip_index]
        self.setup_draws = batch.num_envs if batch.training else 0
        self.reset_draws = 0

    def reset(self, env_ids=None):
        self.batch.reset(env_ids)
        if self.batch.training:
            self.reset_draws += self.num_envs if env_ids is None else len(env_ids)
            self._selection = self._lookup[self.batch.clip_index]
        for reader in self._readers:
            reader.reset(env_ids)

    def _pick(self, values):
        if len(values) == 1:
            return values[0]
        return torch.stack(values, dim=1)[self._worlds, self._selection]

    def _call(self, name, *args):
        return self._pick([getattr(reader, name)(*args) for reader in self._readers])

    @property
    def _nail(self):
        return self._pick([reader._nail for reader in self._readers])

    @property
    def _head0(self):
        return self._pick([reader._head0 for reader in self._readers])

    @property
    def _anchored(self):
        return self._pick([reader._anchored for reader in self._readers])

    @property
    def apex_fraction(self):
        return self._apex[self._selection]

    def update(self, head, nail, step):
        return self._call("update", head, nail, step)

    def peek(self):
        return self._call("peek")

    def guidance(self, head):
        return self._call("guidance", head)

    def diagnose_current_height(self, head):
        fields = zip(*(reader.diagnose_ordered(head) for reader in self._readers))
        return tuple(self._pick(field) for field in fields)

    def approach_height_coordinate(self, head):
        return self._call("approach_coordinate", head)


def _select(env, env_ids):
    env._strike_reference.reset(env_ids)


def _position(env, env_ids, asset_cfg):
    q = env._strike_reference.batch.reset_joints()
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    q = q[ids]
    env.scene[asset_cfg.name].write_joint_state_to_sim(
        q, torch.zeros_like(q), joint_ids=asset_cfg.joint_ids, env_ids=ids)


def _geometry(env, robot_cfg, nail_cfg):
    head = env.scene[robot_cfg.name].data.site_pos_w[:, robot_cfg.site_ids].squeeze(1)
    nail = env.scene[nail_cfg.name].data.site_pos_w[:, nail_cfg.site_ids].squeeze(1)
    ref = env._strike_reference
    ref.update(head, nail, env.episode_length_buf)
    return ref, head


def _phase(env, robot_cfg, nail_cfg):
    ref, _ = _geometry(env, robot_cfg, nail_cfg)
    return ref.peek().unsqueeze(-1)


def _error(env, robot_cfg, nail_cfg):
    ref, head = _geometry(env, robot_cfg, nail_cfg)
    return ref.guidance(head) - head


def bind_study_reference(env, bank, *, seed, assignment=None, training=True):
    """Replace four observation terms and two reset events on the constructed B plant."""
    batch = TimedReferenceBatch(bank, env.num_envs, env.device, seed, assignment, training=training)
    if env._sampled_pd500.gain_mode != "variable" or (env.physics_dt, env.step_dt) != (.002, .02):
        raise ValueError("Recorded tracking requires the native 2 ms variable-gain B controller")
    terms = [(env.event_manager.get_term_cfg(name), old, new) for name, old, new in (
        ("sample_strike_route_signs", reset_human_reference, _select),
        ("reset_strike_route_joints", reset_human_joints, _position))]
    for group in ("actor", "critic"):
        for name, old, new in (("strike_phase", human_phase, _phase), ("strike_ref_error", human_error, _error)):
            terms.append((env.observation_manager.get_term_cfg(group, name), old, new))
    if any(term.func is not old or term.params.get("reference_id") != "U22" for term, old, _ in terms):
        raise ValueError("Expected the native U22 reset and observation wiring before bank binding")
    geom = StudyGeometry(batch)
    for term, _, new in terms:
        term.func = new
        term.params = {key: value for key, value in term.params.items() if key != "reference_id"}
    env._strike_reference = geom
    return geom
