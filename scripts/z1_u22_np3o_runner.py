"""N-P3O bindings for the observation and checkpoint layout of timed Z1."""

from copy import deepcopy

import torch
from mjlab.rl.runner import MjlabOnPolicyRunner

from src.tasks.hammer.rl.cmdp import HammerCMDPPPO
from src.tasks.hammer.rl.reward_exploration032 import RewardExplorationPPO


class TimedNP3O(HammerCMDPPPO, RewardExplorationPPO):
    """Two-cost updates with the timed policy's existing exploration bookkeeping."""


class TimedNP3ORunner(MjlabOnPolicyRunner):
    """Validate the timed task contract and capture the actual rollout-start input."""

    def bind_checkpoint_metadata(self, objective, execution_timing, training_run=None):
        self._checkpoint_metadata = deepcopy(dict(
            optimized_objective=objective, execution_timing=execution_timing))
        if training_run is not None:
            self._checkpoint_metadata["training_run"] = deepcopy(training_run)

    def _completed_updates(self, clock):
        steps = self.cfg["num_steps_per_env"]
        if type(clock) is not int or clock < 0 or clock % steps or self.alg.storage.step:
            raise ValueError("Timed N-P3O requires a completed rollout boundary")
        return clock // steps

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        if self.alg._inference_only:
            raise ValueError("Inference checkpoint cannot start timed N-P3O learning")
        if init_at_random_ep_len:
            raise ValueError("Timed N-P3O starts with the native recorded-reference phase")
        self.current_learning_iteration = self._completed_updates(self.env.unwrapped.common_step_counter)
        if self.alg.np3o_reset_bank is not None:
            return super().learn(num_learning_iterations)

        get_observations = self.env.get_observations

        def capture_start():
            obs = get_observations()
            # Use exactly the post-adapter observations the base runner starts with.
            self.alg.capture_reset_bank(obs, self.env.episode_length_buf)
            return obs

        self.env.get_observations = capture_start
        try:
            return super().learn(num_learning_iterations)
        finally:
            self.env.get_observations = get_observations

    def save(self, path, infos=None):
        completed = self._completed_updates(self.env.unwrapped.common_step_counter)
        if completed == 0 or self.current_learning_iteration != completed - 1:
            raise ValueError("Timed N-P3O checkpoint label differs from completed updates")
        super().save(path, {**(infos or {}), **self._checkpoint_metadata})

    def load(self, path, load_cfg=None, strict=True, map_location=None):
        if strict is not True:
            raise ValueError("Timed N-P3O requires strict checkpoint loading")
        if load_cfg is None:
            load_cfg = dict(actor=True, critic=True, optimizer=True, iteration=True)
        inference = dict(actor=True, critic=True, optimizer=False, iteration=False)
        resume = dict(actor=True, critic=True, optimizer=True, iteration=True)
        scope = {key: load_cfg.get(key, False) for key in resume}
        if any(type(value) is not bool for value in scope.values()) or (
                scope != inference and scope != resume or set(load_cfg) - set(scope)):
            raise ValueError("Timed N-P3O requires actor/critic inference or a full training load")
        full_load = scope == resume

        checkpoint = torch.load(path, map_location=map_location or self.device, weights_only=False)
        infos = checkpoint.get("infos") or {}
        for key, expected in self._checkpoint_metadata.items():
            if infos.get(key) != expected:
                raise ValueError(f"Timed N-P3O checkpoint {key} differs from the live task")
        completed = self._completed_updates((infos.get("env_state") or {}).get("common_step_counter"))
        iteration = checkpoint.get("iter")
        if completed == 0 or type(iteration) is not int or iteration != completed - 1:
            raise ValueError("Timed N-P3O checkpoint label differs from completed updates")

        self.alg.load(checkpoint, scope, strict=True)
        if full_load:
            self.env.unwrapped.common_step_counter = completed * self.cfg["num_steps_per_env"]
            # Resume at a native reset, with the bank preserved by the algorithm.
            with torch.inference_mode():
                self.env.reset()
            self.alg.reset_cost_collection()
            self.current_learning_iteration = completed
        return infos
