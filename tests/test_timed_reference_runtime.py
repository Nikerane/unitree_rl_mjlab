import pytest
import torch

from src.tasks.hammer.mdp.ordered_reference import OrderedPolylineReference
from src.tasks.hammer.mdp.timed_reference_bank import TimedReferenceBatch


def runtime():
    from src.tasks.hammer.mdp import timed_reference_runtime
    return timed_reference_runtime


def test_selected_geometry_matches_ordered_reader_on_distinct_anchors_and_partial_reset():
    rt = runtime()
    bank = rt.load_study_bank("pilot", "train")
    batch = TimedReferenceBatch(bank, 3, "cpu", 123, assignment=bank.ids, training=False)
    ref = rt.StudyGeometry(batch)
    oracles = [OrderedPolylineReference(r.points_m, 1, "cpu") for r in bank.records]
    nails = torch.tensor([[.4, .2, .1], [.3, -.2, .1], [.1, .2, .3]])
    for step in range(9):
        clock = torch.full((3,), step)
        heads = batch.targets(clock, nails, [0.])[:, 0]
        ref.update(heads, nails, clock)
        for i, oracle in enumerate(oracles):
            oracle.update(heads[i:i+1], nails[i:i+1], clock[i:i+1])
            assert torch.equal(ref.peek()[i:i+1], oracle.peek())
            assert torch.equal(ref.guidance(heads)[i:i+1], oracle.guidance(heads[i:i+1]))
        assert torch.equal(ref.update(heads, nails, clock), ref.peek())
    before = ref.peek()
    ref.reset(torch.tensor([1]))
    assert torch.equal(ref.peek()[[0, 2]], before[[0, 2]])
    assert ref._anchored.tolist() == [True, False, True]
    assert torch.equal(ref._nail, nails)


def test_native_binds_selected_pose_buffers_and_target_at_first_reset():
    rt = runtime()
    from mjlab.envs import ManagerBasedRlEnv
    from scripts.z1_safety_factorial import build_config
    from scripts.z1_u22_timed_pair import configure_tracking_controller
    from src.tasks.hammer.config.z1.position_action_mapping import MECHANICAL, configure_position_action_mapping
    from src.tasks.hammer.rl.impact_speed_wrapper import configure_impact_speed_experiment, install_impact_speed_controller
    _, cfg = build_config("B", 0)
    cfg.env.scene.num_envs = 3
    configure_tracking_controller(cfg.env, gain_mode=cfg.sampled_pd500_gain_mode)
    configure_impact_speed_experiment(cfg.env, bounds=cfg.speed_bounds, cost=cfg.speed_cost, mode=cfg.speed_mode)
    configure_position_action_mapping(cfg.env, MECHANICAL)
    env = ManagerBasedRlEnv(cfg.env, device="cpu")
    try:
        controller = install_impact_speed_controller(env, sampled_pd500=True, gain_mode=cfg.sampled_pd500_gain_mode)
        bank = rt.load_study_bank("pilot", "train")
        ref = rt.bind_study_reference(env, bank, seed=123, assignment=bank.ids, training=False)
        env.reset()
        q = ref.batch.reset_joints()
        for buffer in (controller.reset_joint_position, controller.requested_joint_position, controller.applied_joint_position,
                       env.sim.data.qpos[:,controller.qids[controller.ids]]):
            assert torch.equal(buffer, q)
        assert not env.sim.data.qvel[:,controller.vids[controller.ids]].any()
        cfg = env.observation_manager.get_term_cfg("actor", "strike_phase").params["robot_cfg"]
        head = env.scene[cfg.name].data.site_pos_w[:,cfg.site_ids].squeeze(1)
        target = ref.batch.targets(env.episode_length_buf, ref._nail, [0.])[:,0]
        torch.testing.assert_close(head, target, atol=3e-7, rtol=0)
        env.step(torch.zeros(3, 13))
        before = env.sim.data.qpos.clone()
        env.reset(env_ids=torch.tensor([1]))
        assert torch.equal(env.sim.data.qpos[[0,2]], before[[0,2]])
        assert torch.equal(controller.requested_joint_position[1], q[1])
        assert env.episode_length_buf.tolist() == [1, 0, 1]
    finally:
        env.close()


def test_summary_reports_censored_endpoint_and_equal_clip_weighting():
    from src.tasks.hammer.mdp.timed_reference_metrics import summarize_study
    rt = runtime()
    bank = rt.load_study_bank("pilot", "test")
    assignments = torch.tensor([0, 0, 1])
    cutoffs = torch.tensor([17, 17, 13])
    trace = []
    for step in range(1, 18):
        first = torch.tensor([True, step <= 2, step <= 13])
        z = torch.zeros(3)
        joints = torch.zeros(3, 6)
        trace.append(dict(active=first, step=torch.full((3,), step), cutoff=cutoffs,
                          clip_index=assignments, error_m=torch.tensor([0., 0., .1]), reward=torch.full((3,), .01),
                          contact=~first, impulse_window_complete=torch.zeros(3,dtype=torch.bool),
                          contact_termination=torch.zeros(3,dtype=torch.bool), time_out=first,
                          delivered_impulse_ns=z, peak_depth_m=z, joint_load_nms=joints,
                          joint_speed_peak_rad_s=joints, effort_saturation_count=joints,
                          action_clip_count=torch.zeros(3,13), torque_peak_nm=joints,
                          contact_time_s=z, axial_speed_m_s=z, productive=torch.zeros_like(first),
                          constraint_excess=dict(joint_impulse_excess=joints, joint_velocity_excess=joints)))
    result = summarize_study(trace, bank, torch.zeros(3), seed=7)
    assert result["clips"]["U04"]["endpoint_reached"] == 1
    assert result["clips"]["U04"]["endpoint_missing"] == 1
    assert result["episodes"][1]["scored_controls"] == 2
    assert result["episodes"][1]["coverage_adjusted_tracking_return"] == pytest.approx(2 / 17)
    assert result["equal_clip_macro"]["prefix_rmse_mm"] == pytest.approx(50.)
    assert result["clips"]["U04"]["complete_J50_mean_ns"] is None


def test_study_cli_rejects_conflicting_reference_and_nontracking_controls(tmp_path):
    import subprocess, sys
    base = [sys.executable, "-B", "-m", "scripts.z1_u22_timed_pair", "--study", "pilot",
            "--arm", "preview", "--seed-index", "0", "--output", str(tmp_path / "unused"), "--smoke"]
    result = subprocess.run([*base, "--reference", "U22", "--impulse-shape", "exponential"], capture_output=True, text=True)
    assert result.returncode == 2
    assert "study requires" in result.stderr


def test_banked_replay_requires_the_matched_controller(tmp_path):
    import subprocess, sys
    result = subprocess.run([sys.executable, "-B", "-m", "scripts.z1_u22_ik_replay", "--bank-reference", "all",
                             "--controller", "feedforward", "--output", str(tmp_path / "unused")],
                            capture_output=True, text=True)
    assert result.returncode == 2
    assert "bank replay requires" in result.stderr


def test_reset_previews_recompute_only_the_reassigned_rows():
    rt = runtime()
    bank = rt.load_study_bank("pilot", "train")
    batch = TimedReferenceBatch(bank, 4, "cpu", 2)
    ref = rt.StudyGeometry(batch)
    offsets = torch.tensor([0., .02, .04, .08, .16])
    reset_targets = rt.ResetPreviews(bank, offsets, "cpu")
    ids = torch.tensor([1, 3])
    ref.reset(ids)
    nail = torch.tensor([[.1, .2, .3], [.3, .1, .2]])
    expected = batch.targets(torch.zeros(4), torch.zeros(4,3).index_copy(0, ids, nail), offsets)[ids]
    assert torch.equal(reset_targets(batch.clip_index[ids], nail), expected)


@pytest.mark.parametrize("clip", ("U20", "U22"))
def test_same_mechanical_mapping_actions_and_native_physics_match_single_reference(clip):
    import numpy as np
    from mjlab.envs import ManagerBasedRlEnv
    from scripts.z1_safety_factorial import build_config
    from scripts.z1_u22_timed_pair import configure_tracking_controller
    from src.tasks.hammer.config.z1.position_action_mapping import MECHANICAL, configure_position_action_mapping
    from src.tasks.hammer.rl.impact_speed_wrapper import configure_impact_speed_experiment, install_impact_speed_controller
    rt = runtime()
    bank = rt.load_study_bank("pilot", "train")
    outputs = []
    for banked in (False, True):
        _, cfg = build_config("B", 0)
        cfg.env.scene.num_envs = 1
        configure_tracking_controller(cfg.env, gain_mode=cfg.sampled_pd500_gain_mode)
        configure_impact_speed_experiment(cfg.env, bounds=cfg.speed_bounds, cost=cfg.speed_cost, mode=cfg.speed_mode)
        configure_position_action_mapping(cfg.env, MECHANICAL)
        env = ManagerBasedRlEnv(cfg.env, device="cpu")
        try:
            ctrl = install_impact_speed_controller(env, sampled_pd500=True, gain_mode=cfg.sampled_pd500_gain_mode)
            if banked:
                rt.bind_study_reference(env, bank, seed=55, assignment=[clip], training=False)
            else:
                for term in ("sample_strike_route_signs", "reset_strike_route_joints"):
                    env.event_manager.get_term_cfg(term).params["reference_id"] = clip
                for group in ("actor", "critic"):
                    for term in ("strike_phase", "strike_ref_error"):
                        env.observation_manager.get_term_cfg(group, term).params["reference_id"] = clip
                if env._strike_reference.reference_id != clip:
                    env._strike_reference = None
            torch.manual_seed(873)
            obs, _ = env.reset()
            samples = []
            for k in range(5):
                samples.append(tuple(v.clone() for v in (obs["actor"], obs["critic"], env.sim.data.qpos, env.sim.data.qvel,
                                                     ctrl.applied_joint_position, env._strike_reference.peek())))
                action = torch.tensor(np.sin(np.arange(13) * .33 + k)[None], dtype=torch.float32)
                obs, *_ = env.step(action)
            outputs.append(samples)
        finally:
            env.close()
    for left, right in zip(*outputs):
        for actual, expected in zip(left, right):
            assert torch.equal(actual, expected)


def test_summary_preserves_joint_level_exposure_and_incomplete_windows():
    # Verify a real mixed-prefix trace's joint diagnostics in the summary test above via its reducer.
    from src.tasks.hammer.mdp.timed_reference_metrics import summarize_physical_clip
    rows = [{"joint_load_nms": [1., 3.], "joint_speed_peak_rad_s": [2., 1.], "torque_peak_nm": [4., 1.],
             "effort_saturation_count": [1, 3], "action_clip_count": [4, 2],
             "joint_velocity_excess_controls": [4, 2], "joint_impulse_excess_controls": [3, 2],
             "joint_velocity_excess_peak": [2., 1.], "joint_impulse_excess_peak": [1., 3.], "controls": 5},
            {"joint_load_nms": [3., 2.], "joint_speed_peak_rad_s": [1., 4.], "torque_peak_nm": [3., 2.],
             "effort_saturation_count": [1, 0], "action_clip_count": [1, 1],
             "joint_velocity_excess_controls": [3, 0], "joint_impulse_excess_controls": [1, 2],
             "joint_velocity_excess_peak": [1., 4.], "joint_impulse_excess_peak": [3., 2.], "controls": 4}]
    physical = summarize_physical_clip(rows)
    assert physical["joint_load_nms"] == [3., 3.]
    assert physical["joint_velocity_excess_controls"] == [7, 2]
    assert physical["effort_saturation_count"] == [2, 3]
    assert physical["controls"] == 9


def test_real_ppo_storage_uses_pre_reset_clip_cutoff_and_zero_impulse_payment(monkeypatch, tmp_path):
    """Synthetic terminal conditions injected into a real native step and PPO storage."""
    import json
    import sys
    from mjlab.envs import ManagerBasedRlEnv
    from scripts import z1_u22_timed_pair as runner
    from src.tasks.hammer.mdp.first_strike import _STATE_FINALIZED
    from src.tasks.hammer.rl.reward_exploration032 import RewardExplorationPPO

    before_step = ManagerBasedRlEnv.step
    before_process = RewardExplorationPPO.process_env_step
    expected = {}
    def inject(env, actions):
        if expected:
            return before_step(env, actions)
        ref = env._strike_reference
        bank = ref.batch.bank
        outgoing = ref.batch.clip_index
        cutoffs = ref.batch.cutoffs()
        # Four distinct cases share one PPO storage row. A finalized J50 at C-1
        # terminates early, C scores, C+1 is unscored, and 5s is a hard timeout.
        step = torch.stack((cutoffs[0]-1, cutoffs[1], cutoffs[2]+1, cutoffs.new_tensor(250)))
        env.episode_length_buf.copy_(step-1)
        native_termination = env.termination_manager.compute
        native_metrics = env.metrics_manager.compute
        def inject_terminal_conditions():
            tr = env._hammer_first_strike
            tr._state[0] = _STATE_FINALIZED
            tr._finalized[0] = True
            tr._delivered[0] = 10.
            tr._substep_count[0] = step[0] * 10
            tr._first_contact_time_s[0] = (tr._substep_count[0] - 100) * env.physics_dt
            return native_termination()
        def oracle():
            result = native_metrics()
            head = env._hammer_first_strike._robot.data.site_pos_w[:, env._hammer_first_strike._site_ids].squeeze(1)
            reward = []
            for i, clip in enumerate(outgoing):
                rec = bank.records[int(clip)]
                raw = head.new_tensor(rec.points_m)
                target = ref._nail[i] + (raw[min(2*int(step[i]),len(raw)-1)] - raw[-1])
                reward.append(.01*torch.exp(-100*(target-head[i]).square().sum()) if step[i] <= cutoffs[i] else head.new_zeros(()))
            expected.update(reward=torch.stack(reward), clip=outgoing.clone(), cutoffs=cutoffs.clone(), step=step.clone())
            return result
        env.termination_manager.compute, env.metrics_manager.compute = inject_terminal_conditions, oracle
        try:
            result = before_step(env, actions)
        finally:
            env.termination_manager.compute, env.metrics_manager.compute = native_termination, native_metrics
        assert env.episode_length_buf.tolist() == [0, int(step[1]), int(step[2]), 0]
        assert torch.equal(outgoing[1:3], ref.batch.clip_index[1:3])
        assert env._hammer_first_strike.delivered[0] == 0.
        return result

    def verify_storage(alg, obs, reward, dones, extras):
        index = alg.storage.step
        result = before_process(alg, obs, reward, dones, extras)
        if "checked" not in expected:
            stored = alg.storage.rewards[index].flatten()
            torch.testing.assert_close(stored, expected["reward"], rtol=2e-6, atol=1e-8)
            assert stored[0] > 0 and stored[1] > 0 and (stored[2:] == 0).all()
            assert alg.storage.dones[index].flatten().tolist() == [True, False, False, True]
            assert not alg.storage.soft_dones[index].any()
            assert "time_outs" not in extras
            expected["checked"] = True
            print("Synthetic PPO storage", {k:v.tolist() if isinstance(v, torch.Tensor) else v for k,v in expected.items()})
        return result
    # Exercise the pre-clamp boundary on the same step that autoresets worlds 0
    # and 3. Count native bias-field saturation before either outgoing ID changes.
    from collections import defaultdict
    raw_by_clip, saturation_by_clip = defaultdict(list), defaultdict(list)
    native_act = RewardExplorationPPO.act
    current = {}

    def boundary_action(algorithm, obs):
        action = native_act(algorithm, obs).clone()
        if not current:
            action[0, :4] = action.new_tensor([1., -1., 1.001, -1.001])
        current["raw"] = action.clone()
        return action

    def checked_native_step(env, clipped):
        torch.testing.assert_close(clipped, current["raw"].clamp(-1, 1), rtol=0, atol=0)
        ref, controller = env._strike_reference, env._sampled_pd500
        clips = [ref.batch.bank.ids[i] for i in ref.batch.clip_index.tolist()]
        for clip, action in zip(clips, current["raw"]):
            raw_by_clip[clip].append(action.abs() > 1.)
        integrate = controller.original_step
        def tap_native_effort():
            delivered = env.sim.model.actuator_biasprm[:, controller.ids, 0]
            requested = controller.requested_torque[:, controller.ids]
            for clip, mask in zip(clips, delivered != requested):
                saturation_by_clip[clip].append(mask.clone())
            return integrate()
        controller.original_step = tap_native_effort
        try:
            return inject(env, clipped)
        finally:
            controller.original_step = integrate

    monkeypatch.setattr(RewardExplorationPPO, "act", boundary_action)
    monkeypatch.setattr(ManagerBasedRlEnv, "step", checked_native_step)
    monkeypatch.setattr(RewardExplorationPPO, "process_env_step", verify_storage)
    monkeypatch.setattr(sys, "argv", ["timed", "--study", "pilot", "--arm", "preview", "--seed-index", "0",
                                     "--worlds", "4", "--smoke", "--output", str(tmp_path/"smoke")])
    runner.main()
    assert expected["checked"]
    receipt = json.loads((tmp_path/"smoke"/"qualified.json").read_text())
    assert receipt["checked_terminal_transitions"]["contact"] >= 1
    assert receipt["checked_terminal_transitions"]["time_out"] >= 1
    telemetry = json.loads((tmp_path/"smoke"/receipt["training_telemetry"]).read_text())
    for clip, rows in raw_by_clip.items():
        measured = telemetry["clips"][clip]
        assert measured["action_clip_count"] == torch.stack(rows).sum(0).tolist()
        assert measured["effort_saturation_count"] == torch.stack(saturation_by_clip[clip]).sum(0).tolist()
        assert measured["pd_samples_per_joint"] == 10*len(rows)


@pytest.mark.parametrize("cohort,updates,iteration,role,accepted", [
    ("pilot", 500, 499, "test", True), ("main", 2000, 1999, "test", True),
    ("main", 500, 499, "test", False), ("main", 2000, 499, "test", False),
    ("pilot", 2000, 1999, "test", False), ("main", 1, 0, "test", False),
    ("main", 1, 0, "train-fit", True), ("pilot", 1, 0, "test", True),
])
def test_final_checkpoint_admission_respects_cohort_budget_and_holdout_seal(cohort, updates, iteration, role, accepted):
    rt = runtime()
    run = dict(updates=updates, worlds=4 if updates == 1 else 1024, smoke=updates == 1)
    if accepted:
        rt.validate_final_checkpoint(cohort, run, iteration, role)
    else:
        with pytest.raises(ValueError):
            rt.validate_final_checkpoint(cohort, run, iteration, role)


def test_training_telemetry_counts_raw_clips_and_every_pd_sample_by_outgoing_clip():
    from src.tasks.hammer.mdp.timed_reference_metrics import TrainingTelemetry
    telemetry = TrainingTelemetry(("U18", "U20"), 2, "cpu", 1.)
    # Clipping requires a strict excursion beyond +/-1. Absence of excursions
    # in the applied actions would hide both events on coordinate 0.
    action = torch.zeros(2,13)
    action[:,0] = torch.tensor([1.1, -1.1])
    action[:,1] = torch.tensor([-1., 1.])
    telemetry.begin_control(action)
    for index in range(10):
        requested = torch.zeros(2,6)
        requested[0,1] = 31 if index < 3 else 30
        requested[1,2] = -31 if index == 9 else -30
        actual = requested.clamp(-30,30)
        telemetry.sample_effort(requested, actual, requested != actual)
    telemetry.finish_control(torch.tensor([1,0]))
    # World 0 gets a different clip after reset. Its first interval stays U20.
    action.zero_()
    action[1,12] = 1.01
    telemetry.begin_control(action)
    for index in range(10):
        requested = torch.zeros(2,6)
        requested[0,3] = -31.
        actual = requested.clamp(-30,30)
        telemetry.sample_effort(requested, actual, requested != actual)
    telemetry.finish_control(torch.tensor([0,0]))
    t = telemetry.receipt([3,1], 10)
    assert t["total"]["action_samples_per_coordinate"] == 4
    assert t["total"]["pd_samples_per_joint"] == 40
    assert t["total"]["action_clip_count"] == [2]+[0]*11+[1]
    assert t["total"]["effort_saturation_count"] == [0,3,1,10,0,0]
    assert t["clips"]["U20"]["effort_saturation_count"] == [0,3,0,0,0,0]
    assert t["clips"]["U18"]["action_samples_per_coordinate"] == 3
    assert t["all_finite"]
    with pytest.raises(ValueError):
        telemetry.receipt([1,3], 10)


def test_training_telemetry_preserves_nonfinite_evidence():
    from src.tasks.hammer.mdp.timed_reference_metrics import TrainingTelemetry
    t = TrainingTelemetry(("U22",), 1, "cpu", 1.)
    action=torch.zeros(1,13)
    action[0,2]=float("nan")
    t.begin_control(action)
    requested=torch.zeros(1,6)
    requested[0,3]=float("inf")
    applied=requested.clamp(-30,30)
    t.sample_effort(requested, applied, requested!=applied)
    t.finish_control(torch.tensor([0]))
    receipt=t.receipt([1],1)
    assert not receipt["all_finite"]
    assert receipt["total"]["raw_action_nonfinite_count"][2] == 1
    assert receipt["total"]["effort_nonfinite_count"][3] == 1
