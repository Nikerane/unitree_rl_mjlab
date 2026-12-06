from scripts.ladder import FACTORS
"""Episode-constant, per-world U20 placement and initial joint perturbations."""
import torch
from mjlab.managers.event_manager import EventTermCfg, RecomputeLevel, requires_model_fields


def draws(ids, episodes, seed, width, stream):
    """Integer counter RNG, independent of how world resets are grouped."""
    lane = torch.arange(width, device=ids.device)[None, :]
    key = ((seed % 2147483647) + ids[:, None] * 1000003
           + episodes[:, None] * 9176 + stream * 193939 + lane * 748799) & 0x7fffffff
    # Repeated reversible xor/multiply mixing on nonnegative 31-bit keys.
    for _ in range(3):
        key = ((key ^ (key >> 15)) * 0x45d9f3b) & 0x7fffffff
    return ((key >> 7).float() + .5) * (2. / 16777216) - 1.


@requires_model_fields("body_pos", recompute=RecomputeLevel.set_const_0)
def nail_reset(env, env_ids, seed):
    if not hasattr(env, "_u20_nail_draw"):
        model = env.sim.mj_model
        bodies = [model.body("nail_block/" + name).id for name in ("block","nail")]
        assert model.body_parentid[bodies[0]] == model.body_parentid[bodies[1]]
        env._u20_nail_bodies = torch.tensor(bodies,device=env.device)
        env._u20_nail_nominal = torch.tensor(model.body_pos[bodies],device=env.device,dtype=torch.float32)
        env._u20_nail_top = model.site("nail_block/nail_top").id
        env._u20_nail_draw = torch.zeros((env.num_envs,3),device=env.device)
        env._u20_nail_episode = torch.zeros(env.num_envs,device=env.device,dtype=torch.long)
    ids = torch.arange(env.num_envs,device=env.device) if env_ids is None else env_ids
    delta = draws(ids, env._u20_nail_episode[ids], seed,3,1) * env._u20_nail_draw.new_tensor((.002,.002,.005))
    env._u20_nail_episode[ids] += 1
    env._u20_nail_draw[ids] = delta
    env.sim.model.body_pos[ids[:,None],env._u20_nail_bodies] = env._u20_nail_nominal + delta[:,None,:]


def configure_pose_dr(cfg, factor, seed):
    if "nail" in FACTORS[factor]:
        cfg.events["u20_nail_placement"] = EventTermCfg(func=nail_reset,mode="reset",params={"seed":seed})


class PoseDraws:
    def __init__(self,env,controller,geometry,factor,seed,nominal_nail):
        self.env, self.controller, self.geometry = env,controller,geometry
        self.factor,self.seed=factor,seed
        self.nominal_nail=nominal_nail.to(device=env.device)
        self.nail_site=env.sim.mj_model.site("nail_block/nail_top").id
        self.draw_q=torch.zeros((env.num_envs,6),device=env.device)
        self.base_q=self.draw_q.clone()
        self.actual_q=self.draw_q.clone()
        self.episodes=torch.zeros(env.num_envs,device=env.device,dtype=torch.long)
        self.frames=torch.zeros_like(self.episodes)
        if "nail" in FACTORS[factor]:
            native_update=geometry.update
            geometry.update=lambda head,nail,step: native_update(head,self.reference(nail),step)

    def restore(self,ids,frames):
        if not len(ids):
            return
        cols=self.controller.qids[self.controller.ids]
        data=self.env.sim.data
        base=data.qpos[ids[:,None],cols]
        if "initial_q" in FACTORS[self.factor]:
            self.draw_q[ids]=.02*draws(ids,self.episodes[ids],self.seed,6,2)
            data.qpos[ids[:,None],cols]=base+self.draw_q[ids]
            # With no command history, hold the new physical starting position.
            fresh=ids[frames==0]
            self.controller.reset_joint_position[ids]=base+self.draw_q[ids]
            self.controller.applied_joint_position[fresh]=data.qpos[fresh[:,None],cols]
            self.controller.requested_joint_position[fresh]=data.qpos[fresh[:,None],cols]
        if "nail" in FACTORS[self.factor]:
            # The IK bank restores the reader's nominal world anchor for moving starts.
            for reader in self.geometry._readers:
                moving=ids[reader._anchored[ids]]
                anchor=self.reference(reader._nail)[moving]
                change=anchor-reader._nail[moving]
                reader._head0[moving]+=change
                reader._target[moving]+=change
                reader._nail[moving]=anchor
        self.actual_q[ids]=data.qpos[ids[:,None],cols]
        self.base_q[ids]=base
        self.frames[ids]=frames
        self.episodes[ids]+=1

    def reference(self, original):
        if "nail" not in FACTORS[self.factor]:
            return original
        anchor=self.nominal_nail.expand(self.env.num_envs,-1).clone()
        anchor[:,:2]+=self.env._u20_nail_draw[:,:2]
        return anchor

    def hide_height(self,obs):
        if "nail" in FACTORS[self.factor]:
            # 7q + 7qd + 4 three-vectors; nail XYZ occupies columns 26:29.
            for group in ("actor","critic"):
                mgr=self.env.observation_manager
                terms=mgr.active_terms[group]
                widths=mgr.group_obs_term_dim[group]
                start=sum(d[0] for d in widths[:terms.index("nail_top_pos")])
                assert start==26
                obs[group][:,start+2]-=self.env._u20_nail_draw[:,2]

    def receipt(self):
        env=self.env
        site=env.sim.data.site_xpos[:,self.nail_site]
        return dict(factor=self.factor, stream_seed=self.seed, frame=self.frames.tolist(),
                    episode=self.episodes.tolist(), q_base_rad=self.base_q.tolist(),
                    q_draw_rad=self.draw_q.tolist(), q_initial_rad=self.actual_q.tolist(),
                    actual_nail_site_m=site.tolist(), reference_anchor_m=self.reference(self.geometry._nail).tolist(),
                    nail_offset_m=(env._u20_nail_draw if "nail" in FACTORS[self.factor] else torch.zeros_like(site)).tolist())
