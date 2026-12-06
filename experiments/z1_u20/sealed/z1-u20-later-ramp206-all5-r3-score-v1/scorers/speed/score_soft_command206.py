"""Compare matched nominal and all-five panel results for the command CaT pair."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from score_wave import score


def read(path):
    return json.loads(path.read_text())


def checked_row(folder, expected_pmax, checkpoint, reference_xy_offset=None, gain_mode=None, training_seed=2026110206):
    protocol = read(folder / "evaluation-protocol.json")
    obj = read(folder / "objective.json")
    command = obj["command_rate_cat"]
    assert protocol["checkpoint_sha256"] == checkpoint and protocol["checkpoint_objective_preserved"]
    assert obj["domain_randomization"]["training_factor"] == "all5"
    assert command["threshold_rad_s"] == 2. and command["final_pmax"] == expected_pmax
    assert not command["hard_target_clamp"]
    row = score(folder, reference_xy_offset=reference_xy_offset)
    assert row["seed"] == training_seed and row["action_rate"] == .002 and row["effective_rtt"] == .001
    if gain_mode:
        assert obj["gain_mode"] == gain_mode
        row["executed_gains"] = read(folder / "executed-gains.json")
    return dict(**row, opening_command=read(folder / "opening-command-cat.json"))


def summarize(rows, speed_window=False):
    summary = dict(attempts=sum(row["frames"] for row in rows),
                opening_velocity_crossings=sum(row["first_speed_attempts"] for row in rows),
                velocity_crossings=sum(row["crossings"][0] for row in rows),
                impulse_crossings=sum(row["crossings"][1] for row in rows),
                torque_crossings=sum(row["crossings"][2] for row in rows),
                tracking=sum(row["tracking"] for row in rows),
                path_rmse_mm=sum(row["path_rmse_mm"] * row["frames"] for row in rows) / sum(row["frames"] for row in rows),
                productive=sum(row["productive"] for row in rows),
                full_passes=sum(row["simultaneous"] for row in rows),
                peak_velocity_rad_s=max(row["whole_speed_max_rad_s"] for row in rows),
                opening_command_crossings=sum(row["opening_command"]["threshold_crossings"] for row in rows),
                opening_command_increases_delta=sum(row["opening_command"]["strict_increase"] for row in rows),
                opening_max_command_rate_rad_s=max(row["opening_command"]["peak_rad_s"] for row in rows),
                opening_mean_delta_increase=sum(row["opening_command"]["mean_increase"] * row["frames"] for row in rows)
                / sum(row["frames"] for row in rows))
    if "executed_gains" in rows[0]:
        summary["executed_gains"] = {
            field: [min(row["executed_gains"][field][0] for row in rows),
                    max(row["executed_gains"][field][1] for row in rows)]
            for field in ("kp_range", "kd_range", "opening_kp_range")
        }
    if speed_window:
        summary.update({key: sum(row[key] for row in rows) for key in (
            "first_five_speed_controls", "after_first_five_speed_controls", "after_first_five_speed_attempts")})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("panel", type=Path)
    parser.add_argument("output", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dose", action="store_true", help="Score the 0.25 and 0.95 pair")
    group.add_argument("--impedance", action="store_true", help="Score fixed versus variable impedance")
    group.add_argument("--overspeed", action="store_true", help="Score soft CaT versus overspeed termination")
    group.add_argument("--command-aggregation", action="store_true", help="Score max versus command survival aggregation")
    group.add_argument("--velocity-normalization", action="store_true", help="Score EMA versus a fixed velocity excess scale")
    group.add_argument("--startup-command", action="store_true", help="Score the 20 versus 100 ms stronger command-rate pairs")
    group.add_argument("--warm-velocity-map", action="store_true", help="Score EMA versus smooth velocity scaling after low-LR continuation")
    group.add_argument("--localized-command-aggregation", action="store_true", help="Score max versus startup-only product from the fixed-scale parent")
    group.add_argument("--startup-replication", action="store_true", help="Score the fixed-scale and startup pair on each new training seed")
    args = parser.parse_args()
    arms = ("p25", "p95") if args.dose else ("off", "soft")
    pmaxes = (.25, .95) if args.dose else (0., .5)
    if args.impedance:
        arms, pmaxes = ("fixed", "variable"), (0., 0.)
    if args.overspeed:
        arms, pmaxes = ("soft", "terminate"), (.25, .25)
    if args.command_aggregation:
        arms, pmaxes = ("max", "survival"), (1., 1.)
    if args.velocity_normalization:
        arms, pmaxes = ("ema", "scale1"), (.25, .25)
    if args.startup_command:
        arms, pmaxes = ("focus1", "focus5"), (.25, .25)
    if args.warm_velocity_map:
        arms, pmaxes = ("ema", "rational"), (.25, .25)
    if args.localized_command_aggregation:
        arms = ("constant-206", "ramp-206")
        initials = [read(args.train / "runs" / arm / "train" / "fresh-initial.json") for arm in arms]
        assert initials[0] == initials[1] and initials[0]["normalizer_samples"] == [0, 0]
        pmaxes = (.25,) * len(arms)
    if args.startup_replication:
        arms = ("base-207", "focus5-207", "base-208", "focus5-208")
        pmaxes = (.25,) * len(arms)
    seeds = {arm: int(f"2026110{arm.rsplit('-', 1)[1]}") if args.startup_replication or args.localized_command_aggregation else 2026110206
             for arm in arms}

    def verify_velocity_mapping(folder, arm):
        objective = read(folder / "objective.json")
        scale = 1. if arm == "scale1" else None
        assert objective["velocity_cat_normalization"]["excess_scale_rad_s"] == scale
        assert objective["cat_family_ceiling_start"] == [.05, .50, .50]
        assert objective["cat_family_ceiling_final"] == [.90, .50, .50]

    def verify_startup(folder, arm):
        verify_velocity_mapping(folder, "scale1")
        command = read(folder / "objective.json")["command_rate_cat"]
        startup = command["startup"]
        assert startup["controls"] == int(arm.removeprefix("focus"))
        assert startup["start_pmax"] == .05 and startup["final_pmax"] == 1.
        assert startup["first_final_rollout"] == 159

    def verify_warm_map(folder, arm):
        objective = read(folder / "objective.json")
        assert objective["fresh_initial_learning_rate"] == 1e-5
        assert objective["velocity_cat_normalization"]["mode"] == arm
        assert objective["velocity_cat_normalization"]["excess_scale_rad_s"] == (1. if arm == "rational" else None)
        assert objective["cat_family_ceiling_start"] == objective["cat_family_ceiling_final"] == [.90, .50, .50]
        assert objective["overspeed_continuation"]["mode"] == "soft"

    def verify_localized_aggregation(folder, arm):
        objective = read(folder / "objective.json")
        command = objective["command_rate_cat"]
        assert command["startup"] == {"controls": 5, "start_pmax": .25, "final_pmax": .50,
                                      "first_final_rollout": 159, "combine": "survival"}
        expected = .95
        expected_start = {"constant": .90, "ramp": .05}[arm.rsplit("-", 1)[0]]
        assert objective["cat_family_ceiling_start"] == [expected_start, .50, .50]
        assert objective["cat_family_ceiling_final"] == [.90, .50, .50]
        assert objective["velocity_cat_normalization"]["startup"] == dict(controls=5, rational_scale_rad_s=expected, ceiling=1. if expected else .90)
        assert "speed_excess_penalty" not in objective
        assert command["start_pmax"] == command["final_pmax"] == .25
        assert objective["fresh_initial_learning_rate"] == 1e-5
        assert objective["velocity_cat_normalization"]["excess_scale_rad_s"] == 1.
        startup = objective["overspeed_continuation"]
        assert startup["initialization"] == "from_scratch"
        assert startup["parent_sha256"] is None and startup["parent_normalizer_samples"] == 0

    include_speed_window = any((args.startup_command, args.warm_velocity_map, args.localized_command_aggregation,
                                args.startup_replication))

    torch.set_num_threads(1)
    nominal, runs, hashes, training = {}, {}, {}, {}
    for arm, pmax in zip(arms, pmaxes, strict=True):
        special_pair = any((args.impedance, args.overspeed, args.command_aggregation, args.velocity_normalization,
                            args.startup_command, args.warm_velocity_map, args.localized_command_aggregation))
        prefix = "" if special_pair else "command-"
        name = arm if args.startup_replication or args.localized_command_aggregation else f"{prefix}{arm}-206"
        run = args.train / "runs" / name
        runs[arm] = folder = run / (run / "COMPLETE").read_text().strip()
        hashes[arm] = sha256((run / "train/model_199.pt").read_bytes()).hexdigest()
        nominal[arm] = summarize([checked_row(folder, pmax, hashes[arm], gain_mode=arm if args.impedance else None,
                                              training_seed=seeds[arm])],
                                 speed_window=include_speed_window)
        history = read(run / "train/constraint-training.json")
        training[arm] = {}
        if args.overspeed:
            obj = read(folder / "objective.json")["overspeed_continuation"]
            assert obj["mode"] == arm and not obj["evaluation_cutoff_enabled"]
            training[arm]["overspeed_by_update"] = read(run / "train/overspeed-training.json")
        if args.command_aggregation:
            command = read(folder / "objective.json")["command_rate_cat"]
            assert command["combine"] == arm and command["start_pmax"] == .05
            assert command["first_final_rollout"] == 159
        if args.velocity_normalization:
            verify_velocity_mapping(folder, arm)
        if args.startup_command:
            verify_startup(folder, arm)
        if args.warm_velocity_map:
            verify_warm_map(folder, arm)
        if args.localized_command_aggregation:
            verify_localized_aggregation(folder, arm)
        if args.startup_replication:
            verify_startup(folder, "focus0" if arm.startswith("base-") else "focus5")
        for label, indexes in (("first40", slice(0, 40)), ("last40", slice(-40, None))):
            entries = history["command_credit_by_rollout"][indexes]
            training[arm][label] = {
                name: dict(zip(history["command_columns"], map(sum, zip(*(e[i] for e in entries)))))
                for i, name in enumerate(history["command_bins"])
            }
            if args.velocity_normalization or args.warm_velocity_map:
                family = history["family_names"].index("velocity")
                values = [entry[family] for entry in history["family_by_rollout"][indexes]]
                training[arm][label]["velocity_cat"] = {
                    key: max(column) if key == "maximum" else sum(column)
                    for key, column in zip(history["family_columns"], zip(*values), strict=True)
                }
    nominal_context, = {sha256((folder / "initial-context.json").read_bytes()).hexdigest()
                        for folder in runs.values()}

    panel_bytes = (args.panel / "panel.json").read_bytes()
    assert sha256(panel_bytes).hexdigest() == "f3c372b2c8d898803b7f6ed10644afc6207efcb999aed65fbdf0762d36402ba4"
    cases = json.loads(panel_bytes)["cases"]
    rows = {arm: [] for arm in arms}
    contexts = {}
    for batch in range(4):
        base = args.panel / "results" / f"batch-{batch}"
        assert (base / "COMPLETE").stat().st_size
        batch_cases = [case for case in cases if case["batch"] == batch]
        assert [case["world_index"] for case in batch_cases] == list(range(32))
        xy = torch.tensor([case["nail_offset_xyz_m"][:2] + [0.] for case in batch_cases])
        for repeat in range(3):
            pair = base / f"repeat-{repeat}-slot-1"
            paths = [Path(path) for path in (pair / "VERIFIED").read_text().splitlines()]
            context, = {sha256((path / "initial-context.json").read_bytes()).hexdigest() for path in paths}
            draw, = {sha256((path / "domain-draws.json").read_bytes()).hexdigest() for path in paths}
            contexts[f"{batch}:{repeat}"] = dict(initial_context=context, domain_draws=draw)
            for arm, pmax, path in zip(arms, pmaxes, paths, strict=True):
                row = checked_row(path, pmax, hashes[arm], xy, gain_mode=arm if args.impedance else None,
                                  training_seed=seeds[arm])
                if args.command_aggregation:
                    assert read(path / "objective.json")["command_rate_cat"]["combine"] == arm
                if args.velocity_normalization:
                    verify_velocity_mapping(path, arm)
                if args.startup_command:
                    verify_startup(path, arm)
                if args.warm_velocity_map:
                    verify_warm_map(path, arm)
                if args.localized_command_aggregation:
                    verify_localized_aggregation(path, arm)
                if args.startup_replication:
                    verify_startup(path, "focus0" if arm.startswith("base-") else "focus5")
                rows[arm].append(dict(batch=batch, repeat=repeat, **row))
    robust = {arm: summarize(rows[arm], speed_window=include_speed_window) for arm in arms}
    assert all(r["attempts"] == 384 for r in robust.values())
    assert all(r["attempts"] == 32 for r in nominal.values())
    if "off" in arms:
        assert nominal["off"]["opening_command_increases_delta"] == robust["off"]["opening_command_increases_delta"] == 0
    seed_info = {"training_seeds": seeds} if args.startup_replication or args.localized_command_aggregation else {"seed": 2026110206}
    output = dict(**seed_info, checkpoint_sha256=hashes, nominal=nominal, robustness=robust,
                  nominal_context_sha256=nominal_context, robustness_contexts=contexts,
                  robustness_by_batch=rows, training_command_credit=training)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: output[key] for key in ("nominal", "robustness")}))


if __name__ == "__main__":
    main()
