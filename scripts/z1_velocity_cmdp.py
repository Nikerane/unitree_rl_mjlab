"""Select a velocity learner for the verified split-payout spline recipe."""
import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

from mjlab.rl.config import RslRlPpoAlgorithmCfg

from scripts.z1_reward_training037 import build_train_config, initial_state_gate, selected_checkpoint_saves
from src.tasks.hammer.rl.velocity_cmdp import METHODS


@dataclass
class VelocityCMDPConfig(RslRlPpoAlgorithmCfg):
    cmdp_method: str = "ppo-lagrangian"


def build_config(method, seed_index):
    if method not in METHODS or seed_index not in range(3):
        raise ValueError("expected a declared learner and seed index 0–2")
    index = 3 + seed_index  # split, vic_position_low, event critic
    task, config = build_train_config(index)
    if method != "cat":
        algorithm = asdict(config.agent.algorithm)
        algorithm["class_name"] = "src.tasks.hammer.rl.velocity_cmdp:VelocityCMDPPPO"
        config.agent.algorithm = VelocityCMDPConfig(**algorithm, cmdp_method=method)
    return index, task, config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--seed-index", type=int, choices=range(3), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    index, task, config = build_config(args.method, args.seed_index)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    from scripts.train import run_train
    with initial_state_gate(index, output), selected_checkpoint_saves(index, output):
        run_train(task, config, output / "train")


if __name__ == "__main__":
    main()
