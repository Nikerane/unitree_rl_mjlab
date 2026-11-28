import hashlib
import importlib
import json
from pathlib import Path

import pytest
import torch


def replay():
    return importlib.import_module("scripts.vega_cat_fixed_action_replay")


def test_fixed_action_launcher_runs_preflight_from_verified_overlay():
    root = Path(__file__).resolve().parents[1]
    launcher = (root / "scripts/slurm/vega_cat_fixed_action_replay.sbatch").read_text()

    overlay_cwd = launcher.index('cd "$OVERLAY"')
    overlay_hash_check = launcher.index('sha256sum -c overlay.sha256', overlay_cwd)
    resolved_path_check = launcher.index('root = Path.cwd().resolve()', overlay_hash_check)
    pytest_start = launcher.index('"$PY" -m pytest', resolved_path_check)

    assert overlay_cwd < overlay_hash_check < resolved_path_check < pytest_start
    for module in ("schema", "trace", "observer", "replay"):
        assert f"Path({module}.__file__).resolve()" in launcher[resolved_path_check:pytest_start]
    assert '"$OVERLAY/tests/test_vega_cat_fixed_action_replay.py"' in launcher[pytest_start:]
    assert '"$OVERLAY/tests/test_contact_trace.py"' in launcher[pytest_start:]


def artifact_pair(tmp_path, *, max_p=.5, shape=(24, 96, 13), finite=True):
    schema = importlib.import_module("scripts.cat_rollout_audit_schema")
    spec = schema.run_spec(0 if max_p == .5 else 1)
    actions = torch.zeros(shape, dtype=torch.float32)
    if not finite:
        actions[0, 0, 0] = float("nan")
    payload = {
        "actions": actions,
        "native_dones": torch.zeros(24, 96, dtype=torch.bool),
        "timeouts": torch.zeros(24, 96, dtype=torch.bool),
        "episode_index": torch.zeros(24, 96, dtype=torch.long),
        "episode_control_step": torch.arange(24)[:, None].expand(24, 96).clone(),
        "first_episode_mask": torch.ones(24, 96, dtype=torch.bool),
    }
    completion = {
        "schema_version": "cat_rollout_audit_v1",
        "status": "completed",
        "run_class": "bounded_qualification",
        **spec,
        "checkpoint_sha256": spec["expected_checkpoint_sha256"],
        "worlds": 96,
        "num_steps_per_env": 24,
        "action_dim": 13,
        "action_rollout_sha256": schema.tensor_sha256(actions),
        "rollout_tensors_sha256": schema.tensor_sha256(*(payload[key] for key in sorted(payload))),
        "reset_hashes": ["b" * 64] * 96,
        "initial_route_signs": [-1, 0, 1] * 32,
    }
    completion_path = tmp_path / "completion.json"
    rollout_path = tmp_path / "rollout.pt"
    completion_path.write_text(json.dumps(completion) + "\n")
    torch.save(payload, rollout_path)
    return completion_path, rollout_path, spec


def test_action_tape_loader_checks_hash_shape_and_baseline_identity(tmp_path):
    module = replay()
    completion_path, rollout_path, spec = artifact_pair(tmp_path)

    tape = module.load_fixed_action_tape(
        completion_path,
        rollout_path,
        expected_seed=spec["seed"],
        expected_run_index=spec["run_index"],
        expected_checkpoint_sha256=spec["expected_checkpoint_sha256"],
    )

    assert tape["actions"].shape == (24, 96, 13)
    assert tape["action_sha256"] == json.loads(completion_path.read_text())["action_rollout_sha256"]
    assert tape["source_max_p"] == .5


@pytest.mark.parametrize("mutation, message", [
    ("wrong_hash", "action_rollout_sha256"),
    ("target_dose", "baseline .5"),
    ("wrong_shape", "shape"),
    ("nonfinite", "finite"),
])
def test_action_tape_loader_fails_closed_on_invalid_or_nonbaseline_artifacts(
    tmp_path, mutation, message,
):
    module = replay()
    completion_path, rollout_path, spec = artifact_pair(
        tmp_path,
        max_p=.75 if mutation == "target_dose" else .5,
        shape=(24, 95, 13) if mutation == "wrong_shape" else (24, 96, 13),
        finite=mutation != "nonfinite",
    )
    if mutation == "wrong_hash":
        completion = json.loads(completion_path.read_text())
        completion["action_rollout_sha256"] = hashlib.sha256(b"different").hexdigest()
        completion_path.write_text(json.dumps(completion) + "\n")

    with pytest.raises(ValueError, match=message):
        module.load_fixed_action_tape(
            completion_path,
            rollout_path,
            expected_seed=spec["seed"],
            expected_run_index=spec["run_index"],
            expected_checkpoint_sha256=spec["expected_checkpoint_sha256"],
        )


def test_pair_summary_keeps_open_loop_impulse_and_substep_load_evidence(tmp_path):
    module = replay()
    paths = [tmp_path / "replay-a", tmp_path / "replay-b"]
    caps = torch.tensor([.369, .246, .738, .369, .246, .0164], dtype=torch.float64)
    for index, path in enumerate(paths):
        (path / "contact-trace").mkdir(parents=True)
        margins = torch.zeros(2, 2, 6)
        margins[0, 0, 0] = .01 * (index + 1)
        margins[1, 1, 0] = 999.
        torch.save({"cat_impulse_margin_per_joint": margins,
                    "cat_impulse_cmax_per_joint": torch.arange(6),
                    "cat_impulse_seeded_per_joint": torch.ones(6, dtype=torch.bool),
                    "cat_impulse_batch_max_margin_per_joint": torch.ones(2, 6),
                    "cat_impulse_batch_max_world_index_per_joint": torch.zeros(2, 6, dtype=torch.long),
                    "cat_impulse_batch_max_violated_per_joint": torch.ones(2, 6, dtype=torch.bool),
                    "valid": torch.tensor([[True, True], [True, index == 1]]),
                    "native_dones": torch.zeros(2, 2, dtype=torch.bool),
                    "source_cutoff_after_row": torch.tensor([[False, True], [False, False]])},
                   path / "replay-evidence.pt")
        loads = caps.expand(2, 2, 6).clone()
        if index == 0:
            loads[1, 0, 0] += .02
        torch.save({
            "valid": torch.tensor([[True, True], [True, False]]),
            "joint_load_nms": loads,
            "joint_velocity_rad_s": torch.zeros(2, 2, 6),
            "sample_time_s": torch.tensor([[.02, .02], [.04, .04]]),
            "accepted_onset": torch.zeros(2, 2, dtype=torch.bool),
            "native_success_sample": torch.zeros(2, dtype=torch.long),
        }, path / "contact-trace" / "contact-trace.pt")

        save_startup_fixture(path, worlds=2)
        save_replay_manifest(path)

    summary = module._pair_summary(paths[0], paths[1], "a" * 64)

    assert summary["common_support_world_rows"] == 3
    assert summary["same_saved_action_tape"] is True
    assert summary["impulse_margin_summary_by_joint"][0]["replica_a_positive_world_steps"] == 1
    assert summary["impulse_margin_summary_by_joint"][0]["replica_b_max_positive_margin"] == pytest.approx(.02)
    assert summary["channels"]["cat_impulse_cmax_per_joint"]["exactly_equal"] is True
    assert summary["substep_load_summary_by_joint"][0]["replica_a"]["samples_over_cap"] == 1
    assert summary["substep_load_summary_by_joint"][0]["replica_b"]["samples_over_cap"] == 0


def test_first_action_snapshot_captures_reset_and_delivered_command_before_integration(tmp_path):
    from types import SimpleNamespace

    module = importlib.import_module("scripts.impact_speed_observer")
    ids = torch.tensor([3, 0, 4, 1, 5, 2])
    qids = torch.tensor([4, 2, 0, 5, 1, 3])
    vids = torch.tensor([1, 4, 0, 5, 2, 3])
    qpos = torch.tensor([[10., 11., 12., 13., 14., 15.],
                         [20., 21., 22., 23., 24., 25.]])
    qvel = torch.tensor([[30., 31., 32., 33., 34., 35.],
                         [40., 41., 42., 43., 44., 45.]])
    ctrl = torch.tensor([[50., 51., 52., 53., 54., 55.],
                         [60., 61., 62., 63., 64., 65.]])
    data = SimpleNamespace(qpos=qpos.clone(), qvel=qvel.clone(), ctrl=ctrl.clone())
    gains = SimpleNamespace(
        joint_names=tuple(f"joint{index}" for index in range(1, 7)),
        raw_action=torch.zeros(2, 6),
        telemetry=SimpleNamespace(
            p=torch.zeros(2, 6), kp=torch.full((2, 6), 100.),
            kd=torch.full((2, 6), 6.),
        ),
    )

    def integrate_once():
        data.qpos.add_(1000.)
        data.qvel.add_(2000.)

    controller = SimpleNamespace(
        ids=ids,
        qids=qids,
        vids=vids,
        gains=gains,
        count=0,
        updates=0,
        torque=None,
        requested_torque=None,
        saturated=None,
        applied_kp=None,
        applied_kd=None,
        original_step=integrate_once,
    )
    env = SimpleNamespace(
        _sampled_pd500=controller,
        num_envs=2,
        physics_dt=.00025,
        step_dt=.02,
        sim=SimpleNamespace(data=data),
    )
    action = torch.arange(26, dtype=torch.float32).reshape(2, 13)
    original_action = action.clone()
    target = torch.tensor([[70., 71., 72., 73., 74., 75.],
                           [80., 81., 82., 83., 84., 85.]])

    with module.FirstActionSnapshot(env) as snapshot:
        snapshot.set_action(action)
        data.ctrl.copy_(target)
        controller.applied_kp = torch.arange(101., 107.).expand(2, 6).clone()
        controller.applied_kd = torch.arange(201., 207.).expand(2, 6).clone()
        controller.requested_torque = torch.arange(301., 307.).expand(2, 6).clone()
        controller.torque = torch.arange(401., 407.).expand(2, 6).clone()
        controller.saturated = torch.tensor([[False, True, False, True, False, True],
                                             [True, False, True, False, True, False]])
        controller.updates = 1
        controller.original_step()
        tensors = snapshot.tensors()
        metadata = snapshot.metadata()

    assert torch.equal(tensors["reset_joint_position_rad"], torch.tensor([
        [15., 14., 11., 12., 13., 10.], [25., 24., 21., 22., 23., 20.],
    ]))
    assert torch.equal(tensors["reset_joint_velocity_rad_s"], torch.tensor([
        [35., 31., 32., 34., 33., 30.], [45., 41., 42., 44., 43., 40.],
    ]))
    assert torch.equal(tensors["reset_ctrl_target_rad"], torch.tensor([
        [53., 50., 54., 51., 55., 52.], [63., 60., 64., 61., 65., 62.],
    ]))
    assert torch.equal(tensors["first_preintegration_joint_position_rad"],
                       tensors["reset_joint_position_rad"])
    assert torch.equal(tensors["first_preintegration_joint_velocity_rad_s"],
                       tensors["reset_joint_velocity_rad_s"])
    assert torch.equal(tensors["first_delivered_joint_target_rad"], torch.tensor([
        [73., 70., 74., 71., 75., 72.], [83., 80., 84., 81., 85., 82.],
    ]))
    assert torch.equal(tensors["first_action_raw"], original_action)
    assert torch.equal(action, original_action)
    assert tensors["first_physics_time_s"].tolist() == [0., 0.]
    assert tensors["first_controller_count"].tolist() == [0, 0]
    assert tensors["first_controller_updates"].tolist() == [1, 1]
    assert metadata["joint_names"] == ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
    assert metadata["first_command_semantics"] == "after action processing and torque calculation, before first physics integration"
    tensor_path, metadata_path = snapshot.save(tmp_path / "startup")
    assert set(torch.load(tensor_path, weights_only=True)) == set(tensors)
    assert json.loads(metadata_path.read_text()) == metadata


def load_test_tape(paths):
    completion, rollout, spec = paths
    return replay().load_fixed_action_tape(
        completion, rollout, expected_seed=spec["seed"],
        expected_run_index=spec["run_index"],
        expected_checkpoint_sha256=spec["expected_checkpoint_sha256"],
    )


def rewrite_payload(paths, change, *, resign=True):
    completion, rollout, _ = paths
    payload = torch.load(rollout, weights_only=True)
    change(payload)
    torch.save(payload, rollout)
    if resign:
        manifest = json.loads(completion.read_text())
        schema = importlib.import_module("scripts.cat_rollout_audit_schema")
        manifest["rollout_tensors_sha256"] = schema.tensor_sha256(
            *(payload[key] for key in sorted(payload)))
        completion.write_text(json.dumps(manifest))


def test_loader_rejects_nonaction_payload_tamper(tmp_path):
    paths = artifact_pair(tmp_path)
    rewrite_payload(paths, lambda p: p["timeouts"].fill_(True), resign=False)
    with pytest.raises(ValueError, match="rollout_tensors_sha256"):
        load_test_tape(paths)


@pytest.mark.parametrize("field", ["episode_index", "episode_control_step", "first_episode_mask", "timeouts"])
def test_loader_rejects_inconsistent_source_episode_boundaries(tmp_path, field):
    paths = artifact_pair(tmp_path)
    rewrite_payload(paths, lambda p: p[field].__setitem__((1, 0), 7 if field == "episode_control_step" else (1 if field != "first_episode_mask" else False)))
    with pytest.raises(ValueError):
        load_test_tape(paths)


def test_source_cutoff_includes_terminal_row_and_excludes_next_episode(tmp_path):
    paths = artifact_pair(tmp_path)
    def set_boundary(p):
        p["native_dones"][2, 0] = True
        p["episode_index"][3:, 0] = 1
        p["episode_control_step"][3:, 0] = torch.arange(21)
        p["first_episode_mask"][3:, 0] = False
    rewrite_payload(paths, set_boundary)
    tape = load_test_tape(paths)
    assert tape["source_first_done_row"][:2].tolist() == [2, -1]
    assert tape["source_valid"][:5, 0].tolist() == [True, True, True, False, False]
    assert tape["source_valid"][:, 1].all()


def test_support_censors_after_earlier_native_done_without_fabricating_done():
    module = replay()
    assert hasattr(module, "replay_row_support"), "source cutoff must be distinct from native done"
    source = torch.tensor([[1, 1], [1, 1], [1, 1], [0, 1]], dtype=torch.bool)
    done = torch.tensor([[0, 0], [1, 0], [0, 0], [0, 0]], dtype=torch.bool)
    support = module.replay_row_support(source, done)
    assert support.tolist() == [[True, True], [True, True], [False, True], [False, True]]
    assert done[:, 1].sum() == 0


def save_startup_fixture(path, *, worlds=3):
    values = {
        "first_action_raw": torch.zeros(worlds, 13),
        "reset_joint_position_rad": torch.zeros(worlds, 6),
        "reset_joint_velocity_rad_s": torch.full((worlds, 6), .5),
        "reset_ctrl_target_rad": torch.zeros(worlds, 6),
        "first_preintegration_joint_position_rad": torch.zeros(worlds, 6),
        "first_preintegration_joint_velocity_rad_s": torch.full((worlds, 6), .5),
        "first_delivered_joint_target_rad": torch.full((worlds, 6), .1),
        "first_applied_kp": torch.full((worlds, 6), 100.),
        "first_applied_kd": torch.full((worlds, 6), 6.),
        "first_requested_torque_nm": torch.full((worlds, 6), 7.),
        "reset_stiffness_action_raw": torch.zeros(worlds, 6),
        "reset_stiffness_coordinate": torch.zeros(worlds, 6),
        "reset_stiffness_kp": torch.full((worlds, 6), 100.),
        "reset_stiffness_kd": torch.full((worlds, 6), 6.),
        "first_physics_time_s": torch.zeros(worlds),
        "first_controller_count": torch.zeros(worlds, dtype=torch.long),
        "first_controller_updates": torch.ones(worlds, dtype=torch.long),
        "reset_prior_controller_sample_valid": torch.zeros(worlds, dtype=torch.bool),
    }
    (path / "startup").mkdir()
    torch.save(values, path / "startup/first-action-snapshot.pt")


def save_replay_manifest(path, *, mode="baseline_fixed_action", intervention="none"):
    manifest = {
        "schema_version": "cat_fixed_action_replay_v3",
        "status": "completed",
        "replay_mode": mode,
        "intervention": intervention,
        "source_action_sha256": "a" * 64,
    }
    (path / "completion.json").write_text(json.dumps(manifest) + "\n")


def velocity_pair_fixture(tmp_path):
    paths = [tmp_path / "a", tmp_path / "b"]
    for index, path in enumerate(paths):
        (path / "contact-trace").mkdir(parents=True)
        # World 1 is source-censored after row 0; world 2 terminates in A
        # at row 1. B continues, but its later values are outside common support.
        valid = torch.tensor([[1, 1, 1], [1, 0, 1], [1, 0, index == 1]], dtype=torch.bool)
        dones = torch.zeros(3, 3, dtype=torch.bool)
        if index == 0:
            dones[1, 2] = True
        cutoff = torch.zeros_like(dones)
        cutoff[0, 1] = True
        torch.save({"valid": valid, "native_dones": dones,
                    "source_cutoff_after_row": cutoff,
                    "cat_impulse_margin_per_joint": torch.zeros(3, 3, 6)},
                   path / "replay-evidence.pt")
        qvel = torch.zeros(240, 3, 6)
        qvel[0, 0, 1] = -4.  # J2, 0.25 ms
        qvel[79:82, 0, 3] = 5.  # J4 run crosses the 20-ms release boundary
        qvel[100, 2, 1] = 6.
        qvel[80:, 1, :] = 999.  # source-censored sentinel
        qvel[160:, 2, :] = 888.  # counterpart-censored sentinel
        if index == 1:
            qvel[0, 0, 1] = -2.
        accepted = torch.zeros(240, 3, dtype=torch.bool)
        accepted[90, 0] = True
        accepted[100, 1] = True  # never count this censored contact
        success = torch.tensor([0, 100, 150 if index == 0 else 200])
        torch.save({"valid": valid.repeat_interleave(80, dim=0),
                    "joint_load_nms": torch.zeros(240, 3, 6),
                    "joint_velocity_rad_s": qvel,
                    "sample_time_s": (torch.arange(1, 241) * .00025)[:, None].expand(240, 3),
                    "accepted_onset": accepted,
                    "native_success_sample": success},
                   path / "contact-trace/contact-trace.pt")
        save_startup_fixture(path)
        save_replay_manifest(path)
    return paths


def test_pair_summary_refuses_to_call_target_hold_an_aa_repeat(tmp_path):
    paths = velocity_pair_fixture(tmp_path)
    save_replay_manifest(
        paths[1], mode="hold_reset_targets_row_0", intervention="hold_reset_targets_row_0",
    )

    with pytest.raises(ValueError, match="both replicas must be unmodified original replays"):
        replay()._pair_summary(paths[0], paths[1], "a" * 64)


def test_pair_velocity_outcomes_use_common_support_and_split_at_release(tmp_path):
    paths = velocity_pair_fixture(tmp_path)
    summary = replay()._pair_summary(*paths, "a" * 64)
    assert "velocity_outcomes" in summary, "velocity is the primary startup outcome"
    outcomes = summary["velocity_outcomes"]
    row0 = outcomes["segments"]["row_0"]
    later = outcomes["segments"]["later_rows"]
    assert row0["denominators"] == {
        "planned_worlds": 3, "observed_worlds": 3, "complete_worlds": 3,
        "censored_worlds": 0, "unobserved_worlds": 0,
        "planned_samples_per_world": 80, "observed_world_samples": 240,
    }
    assert later["denominators"] == {
        "planned_worlds": 3, "observed_worlds": 2, "complete_worlds": 1,
        "censored_worlds": 2, "unobserved_worlds": 1,
        "planned_samples_per_world": 160, "observed_world_samples": 240,
    }
    a, b = row0["replica_a"], row0["replica_b"]
    assert a["peak_abs_rad_s_by_world_joint"][0][1] == 4.
    assert b["crossing_samples_by_world_joint"][0][1] == 0
    assert a["first_crossing_time_s_by_world_joint"][0][1] == pytest.approx(.00025)
    assert a["first_crossing_time_s_by_world_joint"][0][3] == pytest.approx(.020)
    assert later["replica_a"]["crossing_samples_by_world_joint"][0][3] == 2
    assert later["replica_a"]["crossing_onsets_by_world_joint"][0][3] == 0
    assert later["replica_a"]["first_crossing_time_s_by_world_joint"][0][3] == pytest.approx(.02025)
    assert later["replica_a"]["peak_abs_rad_s_by_world_joint"][1] == [None] * 6
    assert later["replica_a"]["peak_abs_rad_s_by_world_joint"][2][1] == 6.
    assert later["replica_b"]["per_joint"][1]["peak_observed_abs_rad_s"] == 6.
    assert later["replica_a"]["accepted_contact_worlds"] == 1
    assert later["replica_a"]["native_success_worlds"] == 1
    assert later["replica_b"]["native_success_worlds"] == 0
    assert later["replica_a"]["native_terminal_worlds"] == 1
    assert later["replica_b"]["native_terminal_worlds"] == 0
    json.dumps(summary, allow_nan=False)


def test_pair_checks_startup_target_delta_and_pd_torque_including_damping(tmp_path):
    paths = velocity_pair_fixture(tmp_path)
    summary = replay()._pair_summary(*paths, "a" * 64)
    assert "startup_checks" in summary, "first torque needs an independently reconstructed PD check"
    a, b = summary["startup_checks"]["replica_a"], summary["startup_checks"]["replica_b"]
    assert a["reset_to_first_target_delta_rad_by_world_joint"][0] == pytest.approx([.1] * 6)
    assert b["reset_to_first_target_delta_rad_by_world_joint"][0] == pytest.approx([.1] * 6)
    assert b["reconstructed_requested_torque_nm_by_world_joint"][0] == pytest.approx([7.] * 6)
    assert a["requested_torque_matches_pd"] is True
    assert b["requested_torque_matches_pd"] is True
    assert summary["startup_checks"]["first_raw_action_matches"] is True
    assert summary["startup_checks"]["first_gains_match"] is True
    assert summary["startup_checks"]["first_delivered_target_matches"] is True
    assert summary["startup_checks"]["first_requested_torque_matches"] is True
    assert summary["startup_checks"]["reset_gains_match"] is True
    assert b["first_controller_count_all_zero"] is True
    assert summary["startup_checks"]["all_checks_passed"] is True

    snapshot_path = paths[1] / "startup/first-action-snapshot.pt"
    snapshot = torch.load(snapshot_path, weights_only=True)
    snapshot["first_requested_torque_nm"][0, 1] = 3.
    torch.save(snapshot, snapshot_path)
    invalid = replay()._pair_summary(*paths, "a" * 64)["startup_checks"]
    assert invalid["replica_b"]["requested_torque_matches_pd"] is False
    assert invalid["replica_b"]["requested_torque_max_abs_error_nm"] == pytest.approx(4.)
    assert invalid["all_checks_passed"] is False

    snapshot_path = paths[1] / "startup/first-action-snapshot.pt"
    snapshot = torch.load(snapshot_path, weights_only=True)
    snapshot["first_requested_torque_nm"][0, 1] = -3.
    snapshot["first_controller_count"].fill_(1)
    torch.save(snapshot, snapshot_path)
    mistimed = replay()._pair_summary(*paths, "a" * 64)["startup_checks"]
    assert mistimed["replica_b"]["first_controller_count_all_zero"] is False
    assert mistimed["all_checks_passed"] is False
