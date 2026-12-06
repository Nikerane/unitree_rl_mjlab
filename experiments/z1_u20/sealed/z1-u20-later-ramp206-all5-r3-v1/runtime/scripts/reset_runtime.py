"""Install a pre-contact IK state after the ordinary U20 physical reset."""
import torch


class ReferenceStarts:
    def __init__(self, path, env, clock, controller, geometry, sampler):
        self.bank = torch.load(path, weights_only=True, map_location=env.device)
        self.env = env
        self.clock = clock
        self.controller = controller
        self.geometry = geometry
        self.sampler = sampler
        self.frame = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        assert len(geometry._readers) == 1 and clock.mode == "fixed1"
        assert len(self.bank["qpos"]) == sampler.frames

    def restore(self, ids, frames):
        data = self.env.sim.data
        # The physical episode's elapsed time and the first-strike tracker start at zero.
        for key in ("qpos", "qvel", "qacc_warmstart", "ctrl", "qfrc_applied",
                    "xfrc_applied", "mocap_pos", "mocap_quat", "eq_active", "act"):
            if self.bank[key].numel():
                getattr(data, key)[ids] = self.bank[key][frames]
        previous = self.bank["previous_target"][frames]
        self.controller.reset_joint_position[ids] = self.bank["qpos"][frames][:, self.controller.qids[self.controller.ids]]
        self.controller.requested_joint_position[ids] = previous
        self.controller.applied_joint_position[ids] = previous
        actions = self.bank["previous_action"][frames]
        self.env.action_manager.action[ids] = actions
        term = self.env.action_manager.get_term("joint_position")
        term.raw_action[ids] = actions[:, :6]
        reader = self.geometry._readers[0]
        for key in ("_distance", "_phi", "_anchored", "_last_head", "_head0", "_nail", "_target"):
            getattr(reader, key)[ids] = self.bank["reader" + key][frames]
        # The native spatial reader uses episode-age for update idempotence.
        reader._last_step[ids] = 0
        self.frame[ids] = frames
        self.clock.step[ids] = frames.float() / self.env.cfg.decimation
