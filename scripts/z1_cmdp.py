"""Matched two-cost learners on the productive reward037 spline recipe.

Configuration only: no training or evaluation is started by importing this module.
The velocity-only prototype is deliberately preserved in z1_velocity_cmdp.py.
"""
from dataclasses import asdict, dataclass

from mjlab.rl.config import RslRlPpoAlgorithmCfg
from scripts.z1_reward_training037 import build_train_config
from src.tasks.hammer.rl.cmdp import method_contract


METHODS = ("cat", "ppo-lagrangian")


@dataclass
class CMDPConfig(RslRlPpoAlgorithmCfg):
    cmdp_method: str = "ppo-lagrangian"
    dual_lr: float = .001


def configure_agent(agent, method):
    if method not in METHODS:
        raise ValueError("select cat or ppo-lagrangian for the reward037 launcher")
    values = asdict(agent.algorithm)
    values.pop("cmdp_method", None)
    values.pop("dual_lr", None)
    values["class_name"] = "src.tasks.hammer.rl.cmdp:HammerCMDPPPO"
    agent.algorithm = CMDPConfig(**values, cmdp_method=method)
    return agent


def build_config(method, seed_index):
    if type(seed_index) is not int or seed_index not in range(3):
        raise ValueError("seed index must be 0, 1 or 2")
    index = 3 + seed_index
    task, cfg = build_train_config(index)
    configure_agent(cfg.agent, method)
    return index, task, cfg


def configure_checkpoint_agent(agent, metadata):
    """Narrow method-aware seam for existing evaluator/play configuration builders."""
    safety = metadata.get("safety", {})
    contract = safety.get("hammer_cmdp")
    if contract is None:
        return agent
    if "velocity_cmdp" in safety:
        raise ValueError("mixed velocity-only and two-cost methods")
    method = contract.get("method")
    configure_agent(agent, method)
    if contract != method_contract(method, agent.algorithm.gamma, agent.algorithm.dual_lr, agent.algorithm.lam):
        raise ValueError("checkpoint CMDP contract differs from supported variant")
    return agent


def main(argv=None):
    import argparse
    from pathlib import Path
    from scripts.z1_reward_training037 import initial_state_gate, selected_checkpoint_saves
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--seed-index", type=int, choices=range(3), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    index, task, config = build_config(args.method, args.seed_index)
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    from scripts.train import run_train
    with initial_state_gate(index, output), selected_checkpoint_saves(index, output):
        run_train(task, config, output / "train")


if __name__ == "__main__":
    main()
