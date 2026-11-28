"""Immutable recorded trajectories and per-world targets on their original clocks."""

from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from numbers import Integral
from pathlib import Path
import struct
from types import MappingProxyType

import torch


DATA_DIR = Path(__file__).parents[1] / "config/z1/data/recorded_tracking_v1"
SOURCE_DT = 0.01
POLICY_DT = 0.02
SOURCE_FRAMES_PER_CONTROL = round(POLICY_DT / SOURCE_DT)
SCHEMA = "z1_recorded_tracking_bank_v1"
GEOMETRY_ARCHIVE_SHA256 = "e3cf55b36d0ea65b814054472b4ba3652fcbbf035f58f62a601d098bbe64c530"
BROAD_AUDIT_SHA256 = "ef13a50fab20eac37e90dfb62287ceb0e3c01ac0125f4b5db1a80418344fb1b0"
NATIVE_REFERENCE_SHA256 = "7985c0fe07ba1c6d3ab567954217ef84f822fe23991bccef1dc678388a372b4d"
SOURCE_RECORDING_SHA256 = "bbf1d1a868abb5bdc470f370a785b12f74ba7891f12abec0fd00a34a32036d79"
SOURCE_ANALYSIS_SHA256 = "c5457385cd1c06efd9238f412ae36dd5c5fa032a2657599ec59b9372944523bd"
NATIVE_START_IDS = frozenset(("U20", "U22"))
NATIVE_RESET_SOURCE = "reference_spec.start_q_rad_float32"
ARCHIVED_RESET_SOURCE = "archived_mechanical_path.archived_first_pose.reset_q_float32_rad"
CLIP_IDS = tuple(f"U{i:02d}" for i in range(1, 26))
_INTEGER_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64,
                   torch.uint8, torch.uint16, torch.uint32, torch.uint64)
_MAIN_TEST = ("U09", "U12", "U15", "U19", "U24")
SPLITS = MappingProxyType({
    "pilot": MappingProxyType({"train": ("U18", "U20", "U22"), "test": ("U04", "U13")}),
    "main": MappingProxyType({
        "train": tuple(clip_id for clip_id in CLIP_IDS if clip_id not in _MAIN_TEST),
        "test": _MAIN_TEST,
    }),
})


@dataclass(frozen=True, slots=True)
class ReferenceProvenance:
    geometry_archive_sha256: str
    source_recording_sha256: str
    source_analysis_sha256: str
    geometry_sha256: str
    broader_audit_sha256: str
    reset_source: str
    reset_source_sha256: str
    reset_q_sha256: str


@dataclass(frozen=True, slots=True)
class ReferenceRecord:
    id: str
    source_episode_zero_based: int
    source_frames: tuple[int, ...]
    points_m: tuple[tuple[float, float, float], ...]
    apex_index: int
    reset_q_rad: tuple[float, ...]
    provenance: ReferenceProvenance

    @property
    def source_times_s(self) -> tuple[float, ...]:
        """Episode-clock timestamps of the consecutive archived 100 Hz samples."""
        return tuple(frame * SOURCE_DT for frame in self.source_frames)

    @property
    def excerpt_times_s(self) -> tuple[float, ...]:
        return tuple(index * SOURCE_DT for index in range(len(self.source_frames)))

    @property
    def duration_s(self) -> float:
        return (len(self.source_frames) - 1) * SOURCE_DT

    @property
    def apex_source_frame(self) -> int:
        return self.source_frames[self.apex_index]


@dataclass(frozen=True, slots=True)
class ReferenceBank:
    cohort: str
    role: str
    digest: str
    records: tuple[ReferenceRecord, ...]

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(record.id for record in self.records)


def payload_digest(payload) -> str:
    """Hash JSON values with a fixed key order and no formatting whitespace."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(encoded.encode("utf-8")).hexdigest()


def float32_joints(joints) -> tuple[float, ...]:
    """Return the six exact float32 values that a simulator reset consumes."""
    return struct.unpack("<6f", struct.pack("<6f", *joints))


def _json_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Reference bank contains duplicate JSON fields")
    return result


def _exact_fields(payload, fields, label):
    if not isinstance(payload, dict) or payload.keys() != set(fields):
        raise ValueError(f"Invalid {label} fields")


def _vector(values, width, label):
    if not isinstance(values, list) or len(values) != width:
        raise ValueError(f"Invalid {label} vector")
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
        raise ValueError(f"Invalid {label} vector")
    return tuple(values)


def _load_record(row, clip_id):
    geometry_fields = ("id", "source_episode_zero_based", "source_frames", "points_m", "apex_index")
    _exact_fields(row, (*geometry_fields, "reset_q_rad", "provenance"), "reference record")
    if row["id"] != clip_id:
        raise ValueError("Reference bank clip membership or order differs")
    episode = row["source_episode_zero_based"]
    if type(episode) is not int or episode != int(clip_id[1:]) - 1:
        raise ValueError(f"Invalid source episode for {clip_id}")
    frames = row["source_frames"]
    if (not isinstance(frames, list) or len(frames) < 2 or
        any(type(frame) is not int or frame < 0 for frame in frames) or
        any(b != a + 1 for a, b in zip(frames, frames[1:]))):
        raise ValueError(f"Expected consecutive original source frames for {clip_id}")
    points = row["points_m"]
    if not isinstance(points, list) or len(points) != len(frames):
        raise ValueError(f"Point and source-frame counts differ for {clip_id}")
    points = tuple(_vector(point, 3, f"{clip_id} point") for point in points)
    apex = row["apex_index"]
    if type(apex) is not int or not 0 <= apex < len(frames):
        raise ValueError(f"Invalid excerpt apex for {clip_id}")
    joints = _vector(row["reset_q_rad"], 6, f"{clip_id} reset joint")
    if joints != float32_joints(joints):
        raise ValueError(f"Reset joints for {clip_id} must retain exact float32 values")

    reset_source, reset_source_sha = (
        (NATIVE_RESET_SOURCE, NATIVE_REFERENCE_SHA256) if clip_id in NATIVE_START_IDS
        else (ARCHIVED_RESET_SOURCE, BROAD_AUDIT_SHA256)
    )
    expected_provenance = {
        "geometry_archive_sha256": GEOMETRY_ARCHIVE_SHA256,
        "source_recording_sha256": SOURCE_RECORDING_SHA256,
        "source_analysis_sha256": SOURCE_ANALYSIS_SHA256,
        "broader_audit_sha256": BROAD_AUDIT_SHA256,
        "reset_source": reset_source,
        "reset_source_sha256": reset_source_sha,
    }
    provenance = row["provenance"]
    _exact_fields(provenance, (*expected_provenance, "geometry_sha256", "reset_q_sha256"), "provenance")
    if any(provenance[key] != value for key, value in expected_provenance.items()):
        raise ValueError(f"Source or reset provenance differs for {clip_id}")
    if provenance["geometry_sha256"] != payload_digest({key: row[key] for key in geometry_fields}):
        raise ValueError(f"Reference geometry digest differs for {clip_id}")
    if provenance["reset_q_sha256"] != payload_digest(row["reset_q_rad"]):
        raise ValueError(f"Reference reset digest differs for {clip_id}")
    return ReferenceRecord(clip_id, episode, tuple(frames), points, apex, joints,
                           ReferenceProvenance(**provenance))


def load_reference_bank(path, expected_digest, role, expected_ids) -> ReferenceBank:
    """Load a specific reviewed payload and verify its role, IDs and source identity."""
    raw = Path(path).read_bytes()
    digest = sha256(raw).hexdigest()
    if digest != expected_digest:
        raise ValueError("Reference bank payload digest differs from the expected digest")
    payload = json.loads(raw, object_pairs_hook=_json_object)
    _exact_fields(payload, ("schema", "cohort", "role", "source_dt_s", "policy_dt_s", "scale", "clips"),
                  "reference bank")
    if payload["schema"] != SCHEMA:
        raise ValueError("Unknown recorded reference bank schema")
    if role not in ("train", "test") or payload["role"] != role:
        raise ValueError("Reference bank role differs from the requested role")
    clock = (payload["source_dt_s"], payload["policy_dt_s"], payload["scale"])
    if (any(type(value) not in (int, float) for value in clock) or
        clock != (SOURCE_DT, POLICY_DT, 1.0)):
        raise ValueError("Reference bank clock or geometry scale differs from the approved protocol")
    cohort = payload["cohort"]
    if not isinstance(cohort, str) or cohort not in SPLITS:
        raise ValueError("Unknown recorded reference bank cohort")
    members = SPLITS[cohort][role]
    rows = payload["clips"]
    if tuple(expected_ids) != members or not isinstance(rows, list) or len(rows) != len(members):
        raise ValueError("Reference bank membership differs from the requested approved split")
    records = tuple(_load_record(row, clip_id) for row, clip_id in zip(rows, members, strict=True))
    return ReferenceBank(cohort, role, digest, records)


class TimedReferenceBatch:
    """Select one recording per world and compute that world's wall-clock targets."""

    def __init__(self, bank, num_envs, device, seed, assignment=None, *, training: bool | None = None):
        if type(num_envs) is not int or num_envs <= 0:
            raise ValueError("A timed reference batch requires at least one world")
        if training is None:
            training = bank.role == "train"
        if type(training) is not bool:
            raise ValueError("Reference batch training mode must be a boolean")
        if training and bank.role != "train":
            raise ValueError("Only the train role can supply training resets")
        if training and assignment is not None:
            raise ValueError("Training clip assignment is sampled uniformly at reset")
        if not training and assignment is None:
            raise ValueError("Evaluation clip assignment is required for every world")
        self._training = training
        self.bank = bank
        self.num_envs = num_envs
        self.device = torch.device(device)

        frames = [len(clip.source_frames) - 1 for clip in bank.records]
        max_samples = max(frames) + 1
        padded = [clip.points_m + (clip.points_m[-1],) * (max_samples - len(clip.points_m))
                  for clip in bank.records]
        points = torch.tensor(padded, dtype=torch.float32, device=self.device)
        # Subtract the recorded endpoint at runtime precision, as in the single-clip reader.
        self._points = points - points[:, -1:, :]
        self._last_frame = torch.tensor(frames, dtype=torch.long, device=self.device)
        self._durations_s = tuple(clip.duration_s for clip in bank.records)
        self._cutoffs = (self._last_frame + SOURCE_FRAMES_PER_CONTROL - 1) // SOURCE_FRAMES_PER_CONTROL
        self._reset_joints = torch.tensor([clip.reset_q_rad for clip in bank.records],
                                          dtype=torch.float32, device=self.device)
        self._clip_index = torch.empty(num_envs, dtype=torch.long, device=self.device)
        self._generator = None
        if self.training:
            self._generator = torch.Generator(device="cpu").manual_seed(seed)
            self.reset()
        else:
            self._clip_index.copy_(self._fixed_assignment(assignment))

    def _fixed_assignment(self, assignment):
        ids = self.bank.ids
        if isinstance(assignment, torch.Tensor):
            assignment = assignment.tolist()
        assignment = tuple(assignment)
        if len(assignment) != self.num_envs:
            raise ValueError("Evaluation clip assignment requires one ID or bank index per world")
        if all(type(item) is str and item in ids for item in assignment):
            assignment = tuple(ids.index(item) for item in assignment)
        if any(type(item) is not int or not 0 <= item < len(ids) for item in assignment):
            raise ValueError("Evaluation clip assignment contains an ID or index outside the bank")
        return torch.tensor(assignment, dtype=torch.long, device=self.device)

    @property
    def training(self) -> bool:
        return self._training

    @property
    def mode(self) -> str:
        return "train" if self.training else "eval"

    @property
    def clip_index(self):
        """A snapshot of the current bank index for every world."""
        return self._clip_index.clone()

    def _draw(self, count):
        return torch.randint(len(self.bank.records), (count,), device="cpu", generator=self._generator)

    def _validate_reset_ids(self, env_ids):
        if isinstance(env_ids, torch.Tensor):
            if (env_ids.ndim != 1 or env_ids.dtype not in _INTEGER_DTYPES or
                env_ids.layout != torch.strided or env_ids.device.type == "meta"):
                raise ValueError("Reset world IDs must be a one-dimensional integer tensor")
            values = env_ids.tolist()
        elif isinstance(env_ids, Sequence) and not isinstance(env_ids, (str, bytes, bytearray)):
            values = env_ids
        else:
            raise ValueError("Reset world IDs must be a one-dimensional integer tensor or sequence")
        if any(isinstance(value, bool) or not isinstance(value, Integral) for value in values):
            raise ValueError("Reset world IDs must be integers")
        if any(not 0 <= value < self.num_envs for value in values):
            raise ValueError("Reset world IDs must be within the batch")
        if len(set(values)) != len(values):
            raise ValueError("Reset world IDs must be unique")

    def reset(self, env_ids=None):
        """Draw fresh training clips for the supplied unique integer world IDs."""
        if env_ids is None:
            if self.training:
                self._clip_index.copy_(self._draw(self.num_envs))
            return
        self._validate_reset_ids(env_ids)
        if self.training and len(env_ids):
            ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
            self._clip_index.index_copy_(0, ids, self._draw(ids.numel()).to(self.device))

    def _steps(self, step):
        step = torch.as_tensor(step, dtype=torch.float32, device=self.device)
        if step.shape != (self.num_envs,):
            raise ValueError("Expected one control step per reference world")
        return step

    def targets(self, step, nail, offsets_s):
        """Return world-space targets of shape (worlds, offsets, XYZ)."""
        offsets = torch.as_tensor(offsets_s, dtype=torch.float32, device=self.device)
        nail = torch.as_tensor(nail, dtype=torch.float32, device=self.device)
        if offsets.ndim != 1 or not offsets.numel() or nail.shape != (self.num_envs, 3):
            raise ValueError("Expected 1D preview offsets and one XYZ nail anchor per world")
        clips = self._clip_index[:, None]
        last = self._last_frame[clips]
        query = self._steps(step)[:, None] * SOURCE_FRAMES_PER_CONTROL + offsets / SOURCE_DT
        frame = torch.minimum(query.clamp_min(0), last)
        lower = frame.long()
        upper = torch.minimum(lower + 1, last)
        xyz = torch.lerp(self._points[clips, lower], self._points[clips, upper],
                         (frame - lower).unsqueeze(-1))
        return nail[:, None] + xyz

    def unit_phase(self, step):
        """Return clamped per-world progress in [0, 1] for the tracking normalizer."""
        elapsed = self._steps(step) * POLICY_DT
        # Keep the legacy scalar division so each backend applies the same rounding.
        by_clip = torch.stack([elapsed / duration for duration in self._durations_s])
        return by_clip.gather(0, self._clip_index[None]).squeeze(0).clamp(0., 1.)

    def phase(self, step):
        """Return the encoded per-world progress in [-1, 1]."""
        return 2.0 * self.unit_phase(step) - 1.0

    def cutoffs(self):
        """Last inclusive policy control for tracking reward, per world."""
        return self._cutoffs[self._clip_index]

    def reset_joints(self):
        return self._reset_joints[self._clip_index]
