import importlib
import json

import pytest
import torch


def audit():
    return importlib.import_module("scripts.vega_cat_rollout_audit")


def valid_manifest(max_p):
    schema = importlib.import_module("scripts.cat_rollout_audit_schema")
    spec = schema.run_spec(0 if max_p == .5 else 1)
    digest = "a" * 64
    return {
        "schema_version": "cat_rollout_audit_v1",
        "status": "completed",
        "run_class": "bounded_qualification",
        **spec,
        "worlds": 96,
        "num_steps_per_env": 24,
        "storage_steps": 24,
        "transitions_collected": 96 * 24,
        "training_updates": 0,
        "optimizer_update_called": False,
        "runner_checkpoint_iteration": 49,
        "checkpoint_sha256": spec["expected_checkpoint_sha256"],
        "all_joint_limits_unchanged": True,
        "imp_max_p": .2,
        "velocity_limit_rad_s": 3.1415,
        "impulse_caps_nms": [.369, .246, .738, .369, .246, .0164],
        "gamma": .99,
        "lambda": .95,
        "reward_term_names": ["delivered_impulse", "joint_limit"],
        "reward_term_weights": [4.0, -1.0],
        "impact_reward_term": "delivered_impulse",
        "impact_reward_weight": 4.0,
        "impact_reward_runtime": {
            "callable": "src.tasks.hammer.mdp.rewards.FirstStrikeDeliveredRewardTerm",
            "i_ref": 0.2799950838088989,
            "saturate": False,
            "weight": 4.0,
            "control_dt_s": .02,
        },
        "episode_reset": {
            "native_done_transition_count": 0,
            "timeout_transition_count": 0,
            "episode_segments_observed": 96,
            "episode_reset_consistency": True,
            "episode_index_sha256": digest,
            "native_dones_sha256": digest,
            "storage_dones_sha256": digest,
        },
        "runtime_identity": {
            "node": "gn37",
            "gpu_uuid": "GPU-test-uuid",
            "gpu_name": "NVIDIA test GPU",
            "cuda_device_index": 0,
            "cuda_visible_device": "GPU-test-uuid",
            "cuda_device_uuid": "GPU-test-uuid",
            "cuda_pci_bus_id": "0000:01:00",
            "cuda_device_order": "PCI_BUS_ID",
            "driver_version": "570.12",
            "torch_version": "2.12.0+cu130",
            "cuda_runtime_version": "12.9",
            "python_version": "3.12.13",
            "mujoco_version": "3.3.0",
            "warp_version": "1.7.0",
            "torch_deterministic_algorithms": False,
            "torch_cudnn_deterministic": False,
            "torch_cudnn_benchmark": False,
            "torch_matmul_fp32_precision": "ieee",
        },
        "source_manifest_sha256": digest,
        "native_done_storage_matches": True,
        "stored_reward_matches_reconstruction": True,
        "cat_channels_match_term_payouts": True,
        "returns_reconstruction_matches": True,
        "returns_finite": True,
        "normalize_advantage_per_mini_batch": False,
        "native_termination_preserved": True,
        "actor_critic_parameters_unchanged": True,
        "actor_critic_parameter_sha256": digest,
        "normalizer_buffers_before_sha256": digest,
        "normalizer_buffers_after_sha256": digest,
        "normalizer_buffers_changed_during_collection": False,
        "reset_hashes": [digest] * 96,
        "reset_hashes_sha256": importlib.import_module("hashlib").sha256(
            (digest * 96).encode()
        ).hexdigest(),
        "initial_route_counts": {"-1": 32, "0": 32, "1": 32},
        "initial_route_signs": [-1, 0, 1] * 32,
        "initial_rng_sha256": digest,
        "first_action_sha256": digest,
        "action_rollout_sha256": digest,
        "rollout_tensors_sha256": digest,
        "contact_trace_tensors_sha256": digest,
        "baseline_contract_sha256": digest,
        "impact_payout_observed": True,
        "impact_payout_contact_linkage_observed": True,
        "impact_payout_positive_step_count": 1,
        "impact_payout_linkage_status": "observed",
        "impact_payout_events": [{
            "world": 0,
            "episode_index": 0,
            "first_attempt": True,
            "positive_payout_steps": [2],
            "positive_payout_dt": [.1],
            "payout_total_dt": .1,
            "accepted_contact_seen_same_episode": True,
            "first_contact_step": 1,
            "contact_before_or_at_each_payout": [True],
            "all_payouts_follow_accepted_contact": True,
            "route_sign": -1,
            "cat_delta_at_payout": [.2],
        }],
        "dose_override": {
            "checkpoint_contract_max_p": .5,
            "runtime_override_max_p": max_p,
            "override_applied": max_p != .5,
        },
        "action_type": "joint_position_variable_impedance_sampled_pd",
        "action_dim": 13,
        "action_term_dims": [6, 6, 1],
        "action_terms": ["joint_position", "joint_stiffness", "strike_speed"],
        "speed_mode": "policy",
        "speed_bounds_mps": [1.5, 2.2],
        "controller_identity": "sampled_vic500_v1",
    }


def test_six_audit_slots_pair_both_cat_doses_within_each_checkpoint_seed():
    module = audit()

    rows = [module.run_spec(index) for index in range(6)]

    assert [(row["seed"], row["max_p"]) for row in rows] == [
        (10, .5), (10, .75), (11, .5), (11, .75), (12, .5), (12, .75),
    ]
    assert [row["run_index"] for row in rows] == [1, 1, 3, 3, 5, 5]
    with pytest.raises(ValueError, match="0..5"):
        module.run_spec(6)
    with pytest.raises(ValueError, match="0..5"):
        module.run_spec(True)


def test_cat_stored_reward_reconstruction_includes_only_positive_reward_discount_and_timeout_value():
    module = audit()
    rewards = torch.tensor([2.0, -3.0])
    delta = torch.tensor([.5, .25])
    positive = torch.tensor([4.0, 1.0])
    values = torch.tensor([[10.0], [20.0]])
    timeouts = torch.tensor([1.0, 0.0])

    result = module.expected_stored_reward(
        rewards, delta, positive, values, timeouts, gamma=.99,
    )

    torch.testing.assert_close(result, torch.tensor([4.95, -3.25]))


def test_reward_credit_snapshot_exposes_weighted_term_payout_and_cat_positive_sum():
    module = audit()
    env = type("Env", (), {})()
    env.num_envs = 2
    env.step_dt = .02
    env.extras = {"cat_r_pos": torch.tensor([.20, .10])}
    env.reward_manager = type("RewardManager", (), {
        "active_terms": ["delivered_impulse", "joint_limit"],
        "_step_reward": torch.tensor([[10., -4.], [5., -2.]]),
        "_reward_buf": torch.tensor([.12, .06]),
        "_term_cfgs": [type("Term", (), {"weight": 2.})(), type("Term", (), {"weight": -1.})()],
        "_scale_by_dt": True,
    })()

    snapshot = module.reward_credit_snapshot(env, "cat_r_pos")

    assert snapshot["reward_term_names"] == ["delivered_impulse", "joint_limit"]
    torch.testing.assert_close(
        snapshot["reward_terms_dt"], torch.tensor([[.2, -.08], [.1, -.04]]),
    )
    torch.testing.assert_close(snapshot["cat_r_pos_dt"], torch.tensor([.20, .10]))


def test_reward_credit_snapshot_rejects_cat_channels_that_disagree_with_term_payouts():
    module = audit()
    env = type("Env", (), {})()
    env.num_envs = 1
    env.step_dt = .02
    env.extras = {"cat_r_pos": torch.tensor([.24])}
    env.reward_manager = type("RewardManager", (), {
        "active_terms": ["delivered_impulse", "joint_limit"],
        "_step_reward": torch.tensor([[10., -4.]]),
        "_reward_buf": torch.tensor([.12]),
        "_term_cfgs": [type("Term", (), {"weight": 2.})(), type("Term", (), {"weight": -1.})()],
        "_scale_by_dt": True,
    })()

    with pytest.raises(ValueError, match="cat_r_pos.*positive reward-term payouts"):
        module.reward_credit_snapshot(env, "cat_r_pos")


def test_cat_return_reconstruction_uses_dual_masks_and_terminal_bootstrap():
    module = audit()
    rewards = torch.tensor([[[1.]], [[2.]], [[3.]]])
    values = torch.tensor([[[.1]], [[.2]], [[.3]]])
    soft = torch.tensor([[[.0]], [[.5]], [[.25]]])
    hard = torch.tensor([[[0.]], [[1.]], [[0.]]])
    bootstrap = torch.tensor([[.4]])

    returns, advantages = module.reconstruct_cat_returns(
        rewards, values, soft, hard, bootstrap, gamma=.9, lam=.8,
        normalize_advantage_per_mini_batch=True,
    )

    expected = torch.tensor([[[2.476]], [[2.]], [[3.27]]])
    torch.testing.assert_close(returns, expected)
    torch.testing.assert_close(advantages, expected - values)


def test_velocity_dose_override_only_changes_runtime_max_p_after_baseline_contract():
    module = audit()
    hook = type("Hook", (), {"_max_p": .5})()
    cfg = type("Metric", (), {"params": {"max_p": .5}})()
    env = type("Env", (), {
        "cfg": type("Cfg", (), {"metrics": {"cat_soft": cfg}})(),
        "metrics_manager": type("Metrics", (), {
            "active_terms": ["cat_soft"],
            "_term_cfgs": [type("Term", (), {"func": hook})()],
        })(),
    })()

    record = module.apply_velocity_dose_override(env, .75, checkpoint_max_p=.5)

    assert hook._max_p == cfg.params["max_p"] == .75
    assert record == {
        "checkpoint_contract_max_p": .5,
        "runtime_override_max_p": .75,
        "override_applied": True,
    }
    with pytest.raises(ValueError, match="from the reviewed .5 checkpoint"):
        module.apply_velocity_dose_override(env, .75, checkpoint_max_p=.75)


def test_impact_payout_events_are_episode_scoped_and_keep_ca_t_context():
    module = audit()
    payout = torch.tensor([[0., .2], [.4, 0.], [.4, .3], [.5, 0.]])
    episode = torch.tensor([[0, 0], [0, 0], [1, 0], [1, 0]])
    contact = torch.tensor([[False, False], [True, False], [False, False], [True, False]])
    route = torch.tensor([[-1, 1], [-1, 1], [0, 1], [0, 1]])
    delta = torch.tensor([[.1, .2], [.3, .2], [.4, .2], [.5, .2]])

    events = module.payout_episode_evidence(payout, episode, contact, route, delta)

    assert [(row["world"], row["episode_index"]) for row in events] == [(0, 0), (0, 1), (1, 0)]
    assert events[0]["accepted_contact_seen_same_episode"] is True
    assert events[0]["all_payouts_follow_accepted_contact"] is True
    assert events[0]["cat_delta_at_payout"][0] == pytest.approx(.3)
    assert events[1]["first_attempt"] is False
    assert events[1]["all_payouts_follow_accepted_contact"] is False
    assert events[2]["accepted_contact_seen_same_episode"] is False


def test_paired_audits_require_matching_policy_reset_rng_and_full_frozen_rollout():
    module = audit()
    baseline = valid_manifest(.5)
    target = valid_manifest(.75)

    report = module.validate_paired_rollout_manifests([baseline, target])

    assert report[0]["same_reset_routes_rng_and_actions"] is True
    target["action_rollout_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="action_rollout_sha256"):
        module.validate_paired_rollout_manifests([baseline, target])


def test_rollout_artifact_rejects_learning_updates_or_incomplete_evidence():
    module = importlib.import_module("scripts.cat_rollout_audit_schema")
    artifact = valid_manifest(.75)
    module.validate_rollout_manifest(artifact)
    artifact["training_updates"] = 1
    with pytest.raises(ValueError, match="must contain zero optimizer updates"):
        module.validate_rollout_manifest(artifact)

    with pytest.raises(ValueError, match="missing required evidence"):
        module.validate_rollout_manifest({"schema_version": "cat_rollout_audit_v1"})


def test_rollout_artifact_rejects_multiple_one_shot_payouts_in_one_episode():
    module = importlib.import_module("scripts.cat_rollout_audit_schema")
    artifact = valid_manifest(.5)
    event = artifact["impact_payout_events"][0]
    event["positive_payout_steps"] = [2, 3]
    event["positive_payout_dt"] = [.1, .1]
    event["payout_total_dt"] = .2
    event["contact_before_or_at_each_payout"] = [True, True]
    event["cat_delta_at_payout"] = [.2, .2]
    artifact["impact_payout_positive_step_count"] = 2

    with pytest.raises(ValueError, match="one-shot reward.*one payout per world/episode"):
        module.validate_rollout_manifest(artifact)


def test_episode_counter_advances_exactly_on_native_done_before_next_transition():
    module = importlib.import_module("scripts.cat_rollout_audit_schema")
    episode_index = torch.tensor([[0, 0], [1, 0], [1, 1]])
    native_dones = torch.tensor([[[1], [0]], [[0], [1]], [[0], [0]]])
    timeouts = torch.tensor([[[1], [0]], [[0], [0]], [[0], [0]]])

    result = module.validate_episode_reset_alignment(episode_index, native_dones, timeouts)

    assert result == {
        "episode_reset_consistency": True,
        "native_done_transition_count": 2,
        "timeout_transition_count": 1,
    }
    with pytest.raises(ValueError, match="episode_index increments must match native dones"):
        module.validate_episode_reset_alignment(
            torch.tensor([[0, 0], [0, 0], [1, 1]]), native_dones,
        )
    with pytest.raises(ValueError, match="timeout flags must be a subset of native dones"):
        module.validate_episode_reset_alignment(
            episode_index, native_dones, torch.tensor([[[0], [1]], [[0], [0]], [[0], [0]]]),
        )


def test_physical_gpu_identity_uses_cuda_pci_bus_not_slurm_renumbered_ordinal(monkeypatch):
    module = audit()

    def fake_nvidia_smi(command):
        return (
            "GPU-aaa, 00000000:01:00.0, first model, 570.12\n"
            "GPU-bbb, 00000000:65:00.0, second model, 570.12\n"
        )

    monkeypatch.setattr(module, "_nvidia_smi", fake_nvidia_smi)
    # CUDA_VISIBLE_DEVICES=0 can be a remapped ordinal; CUDA's UUID identifies GPU 1.
    assert module._physical_gpu_uuid("GPU-bbb", "0000:65:00.0") == (
        "GPU-bbb", "second model", "570.12",
    )


def test_physical_gpu_identity_uses_cuda_pci_for_mig_parent_despite_remapped_ordinal(monkeypatch):
    from types import SimpleNamespace

    module = audit()

    def fake_nvidia_smi(_command):
        return "GPU-bbb, 00000000:65:00.0, second model, 570.12\n"

    monkeypatch.setattr(module, "_nvidia_smi", fake_nvidia_smi)
    monkeypatch.setattr(module.torch.cuda, "set_device", lambda _device: None)
    monkeypatch.setattr(module.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(module.torch.cuda, "get_device_properties", lambda _index: SimpleNamespace(
        uuid="MIG-instance", pci_bus_id=101, pci_device_id=0, pci_domain_id=0,
    ))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

    identity = module.runtime_identity("cuda:0")

    assert identity["gpu_uuid"] == "GPU-bbb"
    assert identity["cuda_visible_device"] == "0"
    assert identity["cuda_pci_bus_id"] == "0000:65:00"


def test_runtime_identity_records_new_matmul_precision_api_not_legacy_tf32(monkeypatch):
    from types import SimpleNamespace

    module = audit()

    class MatmulPrecisionApi:
        fp32_precision = "tf32"

        @property
        def allow_tf32(self):
            raise RuntimeError("legacy TF32 getter conflicts with fp32_precision")

    monkeypatch.setattr(module.torch.backends.cuda, "matmul", MatmulPrecisionApi())
    monkeypatch.setattr(module.torch.cuda, "set_device", lambda _device: None)
    monkeypatch.setattr(module.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(module.torch.cuda, "get_device_properties", lambda _index: SimpleNamespace(
        uuid="GPU-bbb", pci_bus_id=101, pci_device_id=0, pci_domain_id=0,
    ))
    monkeypatch.setattr(module, "_nvidia_smi", lambda _command:
                        "GPU-bbb, 00000000:65:00.0, second model, 570.12\n")

    identity = module.runtime_identity("cuda:0")

    assert identity["torch_matmul_fp32_precision"] == "tf32"
    assert "torch_matmul_tf32" not in identity


def test_native_done_flags_match_storage_for_every_transition_including_final_row():
    module = importlib.import_module("scripts.cat_rollout_audit_schema")
    returned = torch.tensor([[[0], [1]], [[1], [0]], [[0], [0]]])
    storage = returned.clone()

    assert module.validate_native_done_agreement(returned, storage) is True
    storage[-1, 0, 0] = 1
    with pytest.raises(ValueError, match="returned native dones differ from CatPPO storage"):
        module.validate_native_done_agreement(returned, storage)


def test_runtime_reward_contract_captures_live_class_params_weight_and_dt():
    from types import SimpleNamespace

    module = audit()

    class RewardTerm:
        pass

    params = {"i_ref": 0.2799950838088989, "saturate": False}
    env = SimpleNamespace(num_envs=2, device="cpu", step_dt=.02)
    term_cfg = SimpleNamespace(func=RewardTerm(), params=params, weight=4.0)
    env.reward_manager = SimpleNamespace(
        active_terms=["delivered_impulse"], _term_cfgs=[term_cfg],
    )

    result = module.impact_reward_runtime_contract(env, 0)

    assert result == {
        "callable": f"{RewardTerm.__module__}.{RewardTerm.__qualname__}",
        "i_ref": 0.2799950838088989,
        "saturate": False,
        "weight": 4.0,
        "control_dt_s": .02,
    }


def test_rollout_manifest_rejects_wrong_live_delivered_reward_callable():
    module = importlib.import_module("scripts.cat_rollout_audit_schema")
    artifact = valid_manifest(.5)
    artifact["impact_reward_runtime"]["callable"] = "src.tasks.hammer.mdp.rewards.DeliveredImpulseTerm"

    with pytest.raises(ValueError, match="live delivered-impact reward contract"):
        module.validate_rollout_manifest(artifact)


def test_baseline_repeatability_requires_same_runtime_and_observed_rollout():
    module = importlib.import_module("scripts.cat_rollout_audit_schema")
    first, second = valid_manifest(.5), valid_manifest(.5)

    result = module.validate_baseline_repeatability(first, second)

    assert result["baseline_repeatable"] is True
    assert result["same_runtime_checkpoint_initialization_and_rollout"] is True
    second["contact_trace_tensors_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="baseline A/A mismatch in contact_trace_tensors_sha256"):
        module.validate_baseline_repeatability(first, second)


def test_dose_intervention_match_allows_expected_downstream_trajectory_changes():
    module = importlib.import_module("scripts.cat_rollout_audit_schema")
    baseline, target = valid_manifest(.5), valid_manifest(.75)
    target["action_rollout_sha256"] = "b" * 64
    target["rollout_tensors_sha256"] = "b" * 64
    target["contact_trace_tensors_sha256"] = "b" * 64
    target["episode_reset"]["native_dones_sha256"] = "b" * 64
    target["episode_reset"]["storage_dones_sha256"] = "b" * 64

    result = module.validate_dose_intervention_compatibility(baseline, target)

    assert result["matched_initial_conditions"] is True
    assert result["dose_pair"] == [.5, .75]
    with pytest.raises(ValueError, match="action_rollout_sha256"):
        module.validate_paired_rollout_manifests([baseline, target])


def test_sequential_gate_stops_before_target_if_baseline_repeat_fails(tmp_path):
    from scripts.vega_sequential_cat_rollout import run_sequential_gate

    calls = []

    def audit_runner(index, _training_campaign, _output, **_kwargs):
        calls.append(index)
        result = valid_manifest(.5)
        if len(calls) == 2:
            result["rollout_tensors_sha256"] = "b" * 64
        return result

    report = run_sequential_gate(
        tmp_path / "campaign", tmp_path / "training", audit_runner=audit_runner,
    )

    assert calls == [0, 0]
    assert report["status"] == "baseline_repeatability_failed"
    assert report["target_run_started"] is False


def test_sequential_gate_runs_target_only_after_baseline_repeat_passes(tmp_path):
    from scripts.vega_sequential_cat_rollout import run_sequential_gate

    calls = []

    def audit_runner(index, _training_campaign, _output, **_kwargs):
        calls.append(index)
        result = valid_manifest(.5 if index == 0 else .75)
        if index == 1:
            result["action_rollout_sha256"] = "b" * 64
            result["rollout_tensors_sha256"] = "b" * 64
            result["contact_trace_tensors_sha256"] = "b" * 64
            result["episode_reset"]["native_dones_sha256"] = "b" * 64
            result["episode_reset"]["storage_dones_sha256"] = "b" * 64
        return result

    report = run_sequential_gate(
        tmp_path / "campaign", tmp_path / "training", audit_runner=audit_runner,
    )

    assert calls == [0, 0, 1]
    assert report["baseline_repeatable"] is True
    assert report["target_run_started"] is True
    assert report["status"] == "matched_intervention_completed"
    assert report["matched_dose_comparison_allowed"] is True
    assert report["strict_identical_rollout_pair_status"] == "not_required_for_dose_intervention"


def test_sequential_gate_returns_nonzero_when_baseline_repeatability_fails(monkeypatch, tmp_path):
    import scripts.vega_sequential_cat_rollout as module

    monkeypatch.setattr(module, "run_sequential_gate", lambda *_args, **_kwargs: {
        "status": "baseline_repeatability_failed",
    })

    result = module.main([
        "--training-campaign", str(tmp_path / "training"),
        "--output", str(tmp_path / "output"),
    ])

    assert result == 2


def test_pair_validator_rejects_payout_before_contact_and_malformed_hashes():
    module = importlib.import_module("scripts.cat_rollout_audit_schema")
    baseline, target = valid_manifest(.5), valid_manifest(.75)
    invalid_event = dict(target["impact_payout_events"][0])
    invalid_event.update({
        "world": 1,
        "first_attempt": True,
        "positive_payout_steps": [2],
        "positive_payout_dt": [.1],
        "payout_total_dt": .1,
        "first_contact_step": 3,
        "contact_before_or_at_each_payout": [False],
        "all_payouts_follow_accepted_contact": False,
        "route_sign": 1,
    })
    target["impact_payout_events"].append(invalid_event)
    target["impact_payout_contact_linkage_observed"] = False
    target["impact_payout_positive_step_count"] = 2
    target["impact_payout_linkage_status"] = "inconsistent_positive_payout_without_prior_contact"
    with pytest.raises(ValueError, match="positive impact payout linked"):
        module.validate_paired_rollout_manifests([baseline, target])

    baseline, target = valid_manifest(.5), valid_manifest(.75)
    target["first_action_sha256"] = "not-a-sha"
    with pytest.raises(ValueError, match="SHA-256"):
        module.validate_paired_rollout_manifests([baseline, target])


def test_pair_cli_loads_explicit_completion_manifest_paths(tmp_path, capsys):
    from scripts.validate_cat_rollout_pairs import main

    paths = []
    for slot, manifest in enumerate((valid_manifest(.5), valid_manifest(.75))):
        path = tmp_path / f"qualification-slot-{slot}" / "completion.json"
        path.parent.mkdir()
        path.write_text(json.dumps(manifest))
        paths.append(str(path))

    main([*paths, "--expected-seeds", "10"])

    result = json.loads(capsys.readouterr().out)
    assert result["all_pairs_valid"] is True
    assert result["seeds"] == [10]


def test_slurm_audit_is_bounded_and_has_only_the_six_reviewed_no_learning_slots():
    from pathlib import Path

    script = Path("scripts/slurm/vega_cat_rollout_audit.sbatch").read_text()

    assert "#SBATCH --array=0-5%3" in script
    assert "#SBATCH --time=00:30:00" in script
    assert "--no-requeue" in script
    assert "scripts/vega_cat_rollout_audit.py" in script
    assert "sbatch" not in script
    assert "train_and_evaluate" not in script
    source = Path("scripts/vega_cat_rollout_audit.py").read_text()
    assert 'MeasurementProtocol(env, "native")' in source
    assert 'MeasurementProtocol(env, "common-window")' not in source
    assert source.index("import src.tasks") < source.index("env_cfg = load_env_cfg(")
    assert source.index("runner.load(str(checkpoint), strict=True") < source.index(
        "dose_override = apply_velocity_dose_override("
    )


def test_both_dose_qualification_is_separate_bounded_and_has_asset_integrity_check():
    from pathlib import Path

    script = Path("scripts/slurm/vega_cat_rollout_qualification.sbatch").read_text()

    assert "#SBATCH --array=0-1%2" in script
    assert "#SBATCH --time=00:30:00" in script
    assert "--num-worlds 96" in script
    assert "qualification-slot-${TASK_INDEX}" in script
    assert "2026-09-24-free-time-spline-external-assets.sha256" in script
    assert "train_and_evaluate" not in script
    assert "sbatch" not in script


def test_repeatability_dose_gate_uses_one_gpu_sequentially_and_never_trains():
    from pathlib import Path

    script = Path("scripts/slurm/vega_cat_rollout_repeatability.sbatch").read_text()

    assert "#SBATCH --gres=gpu:1" in script
    assert "#SBATCH --time=00:30:00" in script
    assert "#SBATCH --no-requeue" in script
    assert "#SBATCH --array" not in script
    assert "Z1_AUDIT_SOURCE_MANIFEST" in script
    assert "CUDA_DEVICE_ORDER=PCI_BUS_ID" in script
    assert "scripts/vega_sequential_cat_rollout.py" in script
    assert "train_and_evaluate" not in script
    assert "sbatch" not in script
