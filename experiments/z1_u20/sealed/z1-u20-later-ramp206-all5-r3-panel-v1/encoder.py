"""Shared encoder feedback and matched U20 frame-zero observation noise."""
import hashlib
import json
from pathlib import Path

import torch
from scripts.fixed_panel import noise_base


METADATA = dict(position='q_enc = q_true - d', sampling='once per simulator world',
                draw='original offsets stream, independent U[-.01,.01] rad per arm joint',
                observation='existing default-position shift in actor and critic relative joint positions',
                feedback='same d in fixed PD proportional position feedback at 2 ms',
                velocity='true qdot', reward_and_constraints='true physical state')


def bind(pd, env):
    info = env._u20_physics_dr['offsets']
    assert (info['ordinal'] == 1).all() and info['values'].shape == (env.num_envs,6)
    pd.encoder_bias = info['values']
    assert pd.encoder_bias.abs().max() <= .01 and pd._pd_substeps == 1 and pd.physics_dt_s == .002


class MatchedNoise:
    def __init__(self,env):
        self.control = 0
        self.hashes = {}
        for i,term in enumerate(env.observation_manager._group_obs_term_cfgs['actor']):
            if term.noise is None:
                continue
            assert term.noise.operation == 'add'
            def apply(data, fn=term.noise.apply, i=i):
                # Preserve native distribution; draw the complete 32-world tensor independent of reset order.
                assert data.shape[0] == 32
                seed = noise_base + self.control*100 + i
                with torch.random.fork_rng(devices=[]):
                    torch.random.default_generator.manual_seed(seed)
                    noise = fn(torch.zeros(data.shape,dtype=data.dtype,device='cpu'))
                key = f'{self.control}-{i}'
                signature = hashlib.sha256(noise.contiguous().numpy().tobytes()).hexdigest()
                assert self.hashes.setdefault(key,signature) == signature
                return data + noise.to(data.device)
            term.noise.apply = apply

    def write(self,path,condition,context,offset):
        assert self.hashes and self.control > 0
        path.write_text(json.dumps(dict(condition=condition,controls=self.control,base_seed=noise_base,
            initial_context_sha256=hashlib.sha256(context.read_bytes()).hexdigest(),
            draw_rad=offset.tolist(),per_control_term=self.hashes), sort_keys=True))


@torch.inference_mode()
def verify_probe(env, wrapped, starts, sampler, output):
    pd = env._sampled_pd500
    frames = torch.where(torch.arange(env.num_envs,device=env.device)<env.num_envs//2,0,85)
    sampler.sample = lambda n: frames.clone() if n==len(frames) else frames.new_zeros(n)
    wrapped.reset()
    assert torch.equal(starts.frame,frames)
    q = env.sim.data.qpos[:].clone()
    v = env.sim.data.qvel[:].clone()
    torch.testing.assert_close(q,starts.bank['qpos'][frames],atol=0,rtol=0)
    torch.testing.assert_close(v,starts.bank['qvel'][frames],atol=0,rtol=0)
    bias = pd.encoder_bias
    info = env._u20_physics_dr['offsets']
    names = [f'joint{i}' for i in range(1,7)]
    robot=env.scene['robot']
    ids,_=robot.find_joints(names,preserve_order=True)
    defaults=robot.data.default_joint_pos[:,ids]
    torch.testing.assert_close(defaults,info['nominal']+bias,rtol=0,atol=0)
    for group in ('actor','critic'):
        term=env.observation_manager.get_term_cfg(group,'joint_pos')
        actual=term.func(env,**term.params)
        assert actual.shape[1] in (6,7)
        torch.testing.assert_close(actual[:,:6],q[:,pd.qids[pd.ids]]-info['nominal']-bias,rtol=0,atol=3e-7)
    # Invoke the production PD update three times at one precisely held state/command.
    # The simulator advance is suppressed just for this counterfactual probe.
    pd.original_step=lambda:None
    pd.sim.data.ctrl[:]=q[:,pd.qids]+.003
    desired=pd.sim.data.ctrl[:].clone()
    def update(d):
        pd.encoder_bias=d
        pd.step()
        assert torch.equal(env.sim.data.qpos[:],q) and torch.equal(env.sim.data.qvel[:],v)
        return pd.requested_torque.clone(),pd.torque.clone()
    native,native_clipped=update(None)
    zero,zero_clipped=update(torch.zeros_like(bias))
    torch.testing.assert_close(zero,native,rtol=0,atol=0)
    torch.testing.assert_close(zero_clipped,native_clipped,rtol=0,atol=0)
    enc,clipped=update(bias)
    expected=torch.zeros_like(native); expected[:,pd.ids]=pd.arm_kp*bias
    residual=(enc-native-expected).abs()
    assert residual.max()<.0002
    torch.testing.assert_close(clipped,enc.clamp(min=pd.limits[:,0],max=pd.limits[:,1]))
    assert torch.equal(pd.sim.data.ctrl[:],desired)
    record=dict(frame=frames.tolist(),draw_rad=bias.tolist(),kp=pd.arm_kp.tolist(),
                native_requested_nm=native[:,pd.ids].tolist(),biased_requested_nm=enc[:,pd.ids].tolist(),
                zero_bias_native_identical=True,max_residual_nm=float(residual.max()),
                by_frame=[dict(frame=f,max_residual_nm=float(residual[frames==f].max()),
                     max_effect_nm=float(expected[frames==f].abs().max()),max_true_speed_rad_s=float(v[frames==f].abs().max())) for f in (0,85)])
    assert all(r['max_effect_nm']>.5 for r in record['by_frame'])
    output.write_text(json.dumps(record,allow_nan=False))
