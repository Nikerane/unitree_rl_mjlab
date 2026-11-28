"""Recorded-shape identity and independent per-world clocks for the Z1 studies."""

from dataclasses import FrozenInstanceError, replace
from hashlib import sha256
import json
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
BANKS = ROOT / "src/tasks/hammer/config/z1/data/recorded_tracking_v1"
ARCHIVE = ROOT / ".superpowers/sdd"
GEOMETRY = ARCHIVE / "2026-11-17-z1-recovery-dose-noise/trajectory-qualification/original-scale-all25-references.json"
AUDIT = ARCHIVE / "2026-11-21-z1-broader-command-audit/results.json"
MAIN_TEST = ("U09", "U12", "U15", "U19", "U24")
EXPECTED = {
    ("pilot", "train"): ("U18", "U20", "U22"),
    ("pilot", "test"): ("U04", "U13"),
    ("main", "train"): tuple(f"U{i:02d}" for i in range(1, 26) if f"U{i:02d}" not in MAIN_TEST),
    ("main", "test"): MAIN_TEST,
}


def _load(cohort, role):
    from src.tasks.hammer.mdp.timed_reference_bank import load_reference_bank

    name = f"{cohort}_{role}"
    manifest = json.loads((BANKS / "manifest.json").read_bytes())
    entry = manifest["banks"][name]
    return load_reference_bank(BANKS / entry["file"], entry["sha256"], role, EXPECTED[cohort, role])


@pytest.mark.parametrize(("cohort", "role"), EXPECTED)
def test_role_bank_matches_the_approved_membership(cohort, role):
    bank = _load(cohort, role)
    assert bank.cohort == cohort and bank.role == role
    assert bank.ids == EXPECTED[cohort, role]
    assert len(bank.records) == len(bank.ids)
    for clip in bank.records:
        assert clip.source_episode_zero_based == int(clip.id[1:]) - 1
        assert clip.source_frames == tuple(range(clip.source_frames[0], clip.source_frames[-1] + 1))
        assert clip.source_times_s[0] == pytest.approx(clip.source_frames[0] * 0.01)
        assert clip.excerpt_times_s == pytest.approx([i * 0.01 for i in range(len(clip.points_m))])
        assert clip.source_frames[clip.apex_index] == clip.apex_source_frame
    with pytest.raises(FrozenInstanceError):
        bank.records[0].apex_index = 0
    with pytest.raises(FrozenInstanceError):
        bank.records[0].provenance.reset_source = "other branch"


def test_bank_rejects_other_role_membership_and_reported_hash():
    from src.tasks.hammer.mdp.timed_reference_bank import load_reference_bank

    path = BANKS / "pilot_train.json"
    digest = sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="digest"):
        load_reference_bank(path, "0" * 64, "train", EXPECTED["pilot", "train"])
    with pytest.raises(ValueError, match="role"):
        load_reference_bank(path, digest, "test", EXPECTED["pilot", "test"])
    with pytest.raises(ValueError, match="membership"):
        load_reference_bank(path, digest, "train", EXPECTED["main", "train"])


@pytest.mark.parametrize(
    ("field", "replacement", "error"),
    [
        ("source_episode_zero_based", 18, "episode"),
        ("source_frames", [298, 300] + list(range(301, 323)), "consecutive"),
        ("apex_index", 0, "geometry digest"),
        ("points_m", [[0.0, 0.0, 0.0]] * 24, "geometry digest"),
        ("reset_q_rad", [0.0] * 6, "reset.*digest"),
        ("provenance.geometry_archive_sha256", "0" * 64, "provenance"),
        ("provenance.source_recording_sha256", "0" * 64, "provenance"),
        ("provenance.reset_source", "broader_start_solve.selected", "provenance"),
    ],
)
def test_rehashed_payload_cannot_hide_inconsistent_clip_provenance(tmp_path, field, replacement, error):
    from src.tasks.hammer.mdp.timed_reference_bank import load_reference_bank

    payload = json.loads((BANKS / "pilot_train.json").read_bytes())
    clip = payload["clips"][0]
    parent = clip
    if "." in field:
        key, field = field.split(".")
        parent = clip[key]
    parent[field] = replacement
    path = tmp_path / "forged.json"
    encoded = json.dumps(payload).encode()
    path.write_bytes(encoded)
    with pytest.raises(ValueError, match=error):
        load_reference_bank(path, sha256(encoded).hexdigest(), "train", EXPECTED["pilot", "train"])


def test_boolean_or_changed_clock_metadata_is_rejected(tmp_path):
    from src.tasks.hammer.mdp.timed_reference_bank import load_reference_bank

    payload = json.loads((BANKS / "pilot_train.json").read_bytes())
    path = tmp_path / "changed_clock.json"
    for name, value in (("scale", True), ("policy_dt_s", .01), ("source_dt_s", .02)):
        encoded = json.dumps(dict(payload, **{name: value})).encode()
        path.write_bytes(encoded)
        with pytest.raises(ValueError, match="clock or geometry scale"):
            load_reference_bank(path, sha256(encoded).hexdigest(), "train", EXPECTED["pilot", "train"])


def test_training_generator_stays_on_cpu_when_the_default_device_changes():
    from src.tasks.hammer.mdp.timed_reference_bank import TimedReferenceBatch

    bank = _load("pilot", "train")
    expected = TimedReferenceBatch(bank, 8, "cpu", seed=31)
    expected.reset([0, 4, 6])
    with torch.device("meta"):
        actual = TimedReferenceBatch(bank, 8, "cpu", seed=31)
        actual.reset([0, 4, 6])
    torch.testing.assert_close(actual.clip_index, expected.clip_index, rtol=0, atol=0)


def test_native_float32_resets_and_timed_targets_match_u20_u22():
    from src.tasks.hammer.mdp.human_reference import reference_spec
    from src.tasks.hammer.mdp.timed_reference_bank import TimedReferenceBatch
    from scripts.z1_u22_timed_pair import recorded_time_phase, reference_errors

    bank = _load("pilot", "train")
    batch = TimedReferenceBatch(bank, 32, "cpu", seed=2026110201)
    step = torch.arange(32)
    nail = torch.linspace(-0.4, 0.7, 96).reshape(32, 3)
    head = torch.zeros_like(nail)
    offsets = torch.tensor([0.0, 0.02, 0.04, 0.08, 0.16])
    targets = batch.targets(step, nail, offsets)
    for clip_id, cutoff in (("U20", 19), ("U22", 21)):
        clip = bank.records[bank.ids.index(clip_id)]
        reference = reference_spec(clip_id)
        assert clip.points_m == tuple(map(tuple, reference["points_m"]))
        assert clip.source_frames == tuple(reference["source_frames"])
        assert clip.apex_index == reference["apex_index"]
        selected = batch.clip_index == bank.ids.index(clip_id)
        assert selected.any()
        expected_reset = torch.tensor(reference["start_q_rad"], dtype=torch.float32)
        torch.testing.assert_close(batch.reset_joints()[selected], expected_reset.expand(int(selected.sum()), -1), rtol=0, atol=0)
        points = torch.tensor(reference["points_m"], dtype=torch.float32)
        frame = step[selected, None] * 2 + offsets / 0.01
        expected_targets = reference_errors(points - points[-1], frame, nail[selected], head[selected])
        torch.testing.assert_close(targets[selected], expected_targets, rtol=0, atol=0)
        phase = recorded_time_phase(step[selected], 0.02, (len(reference["source_frames"]) - 1) * 0.01)
        torch.testing.assert_close(batch.phase(step)[selected], 2 * phase - 1)
        assert (batch.cutoffs()[selected] == cutoff).all()


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
])
@pytest.mark.parametrize("clip_id", ("U20", "U22"))
def test_phase_matches_the_old_actor_and_critic_feature_bitwise(clip_id, device):
    from scripts.z1_u22_timed_pair import recorded_time_phase
    from src.tasks.hammer.mdp.timed_reference_bank import TimedReferenceBatch

    bank = _load("pilot", "train")
    step = torch.arange(251, device=device)
    timed = TimedReferenceBatch(bank, len(step), device, seed=0, assignment=[clip_id] * len(step), training=False)
    duration = bank.records[bank.ids.index(clip_id)].duration_s
    expected = recorded_time_phase(step, .02, duration)
    torch.testing.assert_close(timed.unit_phase(step), expected, rtol=0, atol=0)
    torch.testing.assert_close(timed.phase(step), 2 * expected - 1, rtol=0, atol=0)


@pytest.mark.parametrize(
    "selector",
    [
        pytest.param(torch.tensor([False, False, True, False]), id="mask"),
        pytest.param([True, 2], id="mixed-bool"),
        pytest.param(torch.tensor([2.9]), id="fractional-tensor"),
        pytest.param([2.0], id="float-valued-id"),
        pytest.param([2, 9], id="out-of-range"),
        pytest.param([2, -1], id="negative"),
        pytest.param([2, 2], id="duplicate"),
        pytest.param(torch.tensor([[2]]), id="rank-two"),
        pytest.param(torch.tensor(2), id="scalar"),
        pytest.param({2, 3}, id="unordered"),
    ],
)
def test_invalid_partial_reset_preserves_assignments_and_the_next_draw(selector):
    from src.tasks.hammer.mdp.timed_reference_bank import TimedReferenceBatch

    bank = _load("main", "train")
    actual = TimedReferenceBatch(bank, 4, "cpu", seed=217)
    control = TimedReferenceBatch(bank, 4, "cpu", seed=217)
    with pytest.raises(ValueError, match="Reset world IDs"):
        actual.reset(selector)
    assert torch.equal(actual.clip_index, control.clip_index)
    actual.reset([3, 0, 2])
    control.reset([3, 0, 2])
    assert torch.equal(actual.clip_index, control.clip_index)


def test_partial_reset_preserves_supplied_order_and_empty_reset_draws_nothing():
    from src.tasks.hammer.mdp.timed_reference_bank import TimedReferenceBatch

    bank = _load("main", "train")
    actual = TimedReferenceBatch(bank, 4, "cpu", seed=217)
    original = actual.clip_index
    generator = torch.Generator(device="cpu").manual_seed(217)
    torch.randint(20, (4,), device="cpu", generator=generator)
    selected = torch.tensor([3, 0, 2], dtype=torch.int32)
    expected = original.clone()
    expected[selected.long()] = torch.randint(20, (3,), device="cpu", generator=generator)
    actual.reset([])
    actual.reset(torch.empty(0, dtype=torch.long))
    assert torch.equal(actual.clip_index, original)
    actual.reset(selected)
    assert torch.equal(actual.clip_index, expected)


def test_evaluation_assignments_are_fixed_and_training_worlds_are_seeded():
    from src.tasks.hammer.mdp.timed_reference_bank import TimedReferenceBatch

    bank = _load("pilot", "train")
    torch.manual_seed(1234)
    global_rng = torch.get_rng_state().clone()
    first = TimedReferenceBatch(bank, 60, "cpu", seed=2026110201)
    second = TimedReferenceBatch(bank, 60, "cpu", seed=2026110201)
    third = TimedReferenceBatch(bank, 60, "cpu", seed=2026110202)
    assert torch.equal(first.clip_index, second.clip_index)
    assert not torch.equal(first.clip_index, third.clip_index)
    assert set(first.clip_index.tolist()) == {0, 1, 2}
    before = first.clip_index.clone()
    ids = torch.tensor([1, 18, 4, 22, 52, 58])
    unaffected = torch.ones(60, dtype=torch.bool)
    unaffected[ids] = False
    initial_joints = first.reset_joints()
    first.reset(ids)
    second.reset(ids.tolist())
    assert torch.equal(torch.get_rng_state(), global_rng)
    assert torch.equal(first.clip_index, second.clip_index)
    assert torch.equal(first.clip_index[unaffected], before[unaffected])
    assert torch.equal(first.reset_joints()[unaffected], initial_joints[unaffected])
    assert not torch.equal(first.clip_index[ids], before[ids])
    first.reset([])
    assert torch.equal(first.clip_index, second.clip_index)
    first.reset()
    second.reset()
    assert torch.equal(first.clip_index, second.clip_index)
    with pytest.raises(ValueError, match="assignment"):
        TimedReferenceBatch(bank, 1, "cpu", seed=0, assignment=["U22"])

    test = _load("pilot", "test")
    with pytest.raises(ValueError, match="assignment"):
        TimedReferenceBatch(test, 3, "cpu", seed=0)
    with pytest.raises(ValueError, match="assignment"):
        TimedReferenceBatch(test, 3, "cpu", seed=0, assignment=["U04", "U22", "U04"])
    fixed = TimedReferenceBatch(test, 3, "cpu", seed=0, assignment=["U04", "U13", "U04"])
    fixed.reset([0, 2])
    fixed.reset()
    assert fixed.clip_index.tolist() == [0, 1, 0]
    assert torch.equal(fixed.reset_joints()[0], fixed.reset_joints()[2])


def test_fixed_evaluation_can_revisit_training_geometry_without_sampling():
    from src.tasks.hammer.mdp.timed_reference_bank import TimedReferenceBatch

    bank = _load("pilot", "train")
    fixed = TimedReferenceBatch(bank, 2, "cpu", seed=0, assignment=["U22", "U20"], training=False)
    assert fixed.bank.role == "train"
    assert not fixed.training and fixed.mode == "eval"
    with pytest.raises(AttributeError):
        fixed.training = True
    fixed.reset()
    fixed.reset([1])
    assert fixed.clip_index.tolist() == [2, 1]
    with pytest.raises(ValueError, match="assignment"):
        TimedReferenceBatch(bank, 2, "cpu", seed=0, training=False)

    bank = _load("pilot", "test")
    with pytest.raises(ValueError, match="train"):
        TimedReferenceBatch(bank, 2, "cpu", seed=0, training=True)


def test_mixed_unequal_clocks_keep_duplicate_samples_fraction_and_odd_endpoint():
    from src.tasks.hammer.mdp.timed_reference_bank import TimedReferenceBatch
    from scripts.z1_u22_timed_pair import tracking_reward

    bank = _load("pilot", "test")
    # Hand-derived sample tape. The first clip is .03 s and has a stationary first
    # interval. The second is .04 s and moves along a different axis.
    odd = replace(
        bank.records[0],
        source_frames=(110, 111, 112, 113),
        points_m=((1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (3.0, 0.0, 0.0), (7.0, 0.0, 0.0)),
        apex_index=0,
    )
    even = replace(
        bank.records[1],
        source_frames=(205, 206, 207, 208, 209),
        points_m=((0.0, 0.0, 8.0), (0.0, 0.0, 6.0), (0.0, 0.0, 4.0), (0.0, 0.0, 2.0), (0.0, 0.0, 0.0)),
        apex_index=0,
    )
    batch = TimedReferenceBatch(replace(bank, records=(odd, even)), 2, "cpu", seed=77, assignment=[0, 1])
    nail = torch.tensor([[10., 20., 30.], [-10., -20., 30.]])
    targets = batch.targets(torch.tensor([0, 1]), nail, [-0.1, 0.005, 0.015, 0.16])
    torch.testing.assert_close(targets, torch.tensor([
        [[4., 20., 30.], [4., 20., 30.], [5., 20., 30.], [10., 20., 30.]],
        [[-10., -20., 38.], [-10., -20., 33.], [-10., -20., 31.], [-10., -20., 30.]],
    ]))
    torch.testing.assert_close(batch.phase(torch.tensor([1, 1])), torch.tensor([1. / 3., 0.]))
    torch.testing.assert_close(batch.phase(torch.tensor([-1, 3])), torch.tensor([-1., 1.]))
    cutoffs = batch.cutoffs()
    assert cutoffs.dtype == torch.int64
    assert cutoffs.tolist() == [2, 2]
    torch.testing.assert_close(batch.targets(torch.tensor([2, 3]), nail, [0.])[:, 0], nail, rtol=0, atol=0)
    torch.testing.assert_close(
        tracking_reward(torch.zeros(2, 3), .02, 100., step=torch.tensor([2, 3]), clip_steps=cutoffs),
        torch.tensor([.01, 0.]),
    )


def test_manifest_binds_each_cohort_to_its_approved_production_budget():
    manifest = json.loads((BANKS / "manifest.json").read_bytes())
    protocol = manifest["approved_protocol"]
    assert protocol.get("cohorts") == {
        "pilot": {"ppo_updates": 500, "final_checkpoint": 499},
        "main": {"ppo_updates": 2000, "final_checkpoint": 1999},
    }
    assert {"ppo_updates", "final_checkpoint"}.isdisjoint(protocol)


def test_source_join_and_byte_for_byte_regeneration(tmp_path):
    from scripts.z1_build_recorded_reference_banks import build_reference_banks

    if not GEOMETRY.is_file() or not AUDIT.is_file():
        pytest.skip("original audit archives are needed only to regenerate the banks")
    geometry = json.loads(GEOMETRY.read_bytes())
    audit = json.loads(AUDIT.read_bytes())
    build_reference_banks(GEOMETRY, AUDIT, tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(p.name for p in BANKS.iterdir())
    for path in tmp_path.iterdir():
        assert path.read_bytes() == (BANKS / path.name).read_bytes()
    pilot_train = _load("pilot", "train")
    pilot_test = _load("pilot", "test")
    main_train = _load("main", "train")
    main_test = _load("main", "test")
    records = {clip.id: clip for clip in (*main_train.records, *main_test.records)}
    for clip in (*pilot_train.records, *pilot_test.records):
        assert clip == records[clip.id]
    for original, measured in zip(geometry["references"], audit["results"], strict=True):
        clip = records[f"U{original['demonstration']:02d}"]
        assert clip.points_m == tuple(map(tuple, original["points_m"]))
        assert clip.source_frames == tuple(original["source_frames"])
        assert clip.apex_index == original["apex_index"]
        if clip.id not in {"U20", "U22"}:
            pose = measured["archived_mechanical_path"]["archived_first_pose"]
            assert clip.reset_q_rad == tuple(pose["reset_q_float32_rad"])
    manifest = json.loads((BANKS / "manifest.json").read_bytes())
    assert manifest["start_pose_disclosures"]["U04"]["masked_board_overlap_m"] == pytest.approx(.005967396232763287)
    assert manifest["start_pose_disclosures"]["static_ik_certifies_dynamic_tracking"] is False
    forged = tmp_path / "altered_geometry.json"
    forged.write_bytes(GEOMETRY.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="geometry archive.*digest"):
        build_reference_banks(forged, AUDIT, tmp_path / "invalid")
    forged.write_bytes(AUDIT.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="broader audit.*digest"):
        build_reference_banks(GEOMETRY, forged, tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()
