"""Measure full-window J50 for five fresh passive releases from the U22 apex height."""
from __future__ import annotations

import argparse
import hashlib
from importlib import metadata
import json
import math
from pathlib import Path
import subprocess

import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.metrics_manager import MetricsTermCfg

from src.tasks.hammer.calibration import controlled_drop_env as fixture
from src.tasks.hammer.mdp.first_strike import REASON_WINDOW
from src.tasks.hammer.mdp.human_reference import reference_spec
from src.tasks.hammer.nail_block import NAIL_GOAL_DEPTH, _SCENE_XML


ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATHS = (
    Path(__file__).resolve(),
    Path(fixture.__file__),
    ROOT / 'src/tasks/hammer/mdp/first_strike.py',
    ROOT / 'src/tasks/hammer/mdp/human_reference.py',
    ROOT / 'src/tasks/hammer/nail_block.py',
    ROOT / 'src/tasks/hammer/config/z1/__init__.py',
)


def execution_identity():
    def revision(root):
        result = subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'],
                                check=False, capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None

    return dict(
        code_revision=revision(ROOT),
        asset_revision=revision(_SCENE_XML.resolve().parent),
        source_sha256={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in SOURCE_PATHS},
        asset_sha256={_SCENE_XML.name: hashlib.sha256(_SCENE_XML.read_bytes()).hexdigest()},
    )


def checked_geometry(env, raw, clearance):
    model, data = env.sim.mj_model, env.sim.mj_data
    drop = model.geom('robot/dropper_face')
    nail = model.geom('nail_block/nail_head')
    body = model.body('robot/dropper')
    joint = model.joint('robot/drop_axis')
    dof = joint.dofadr[0]
    is_cylinder = mujoco.mjtGeom.mjGEOM_CYLINDER
    if drop.type[0] != is_cylinder or nail.type[0] != is_cylinder:
        raise RuntimeError('Both contacting faces must belong to cylinders')
    axes = data.geom_xmat[[drop.id, nail.id]].reshape(2, 3, 3)[:, :, 2]
    np.testing.assert_allclose(np.abs(axes[:, 2]), 1., rtol=0., atol=1e-12)
    centers = data.geom_xpos[[drop.id, nail.id]]
    live_centers = env.sim.data.geom_xpos[0, [drop.id, nail.id]].cpu().numpy()
    np.testing.assert_allclose(centers[0, :2], centers[1, :2], rtol=0., atol=1e-12)
    np.testing.assert_allclose(live_centers, centers, rtol=0., atol=1e-7)
    face_offsets = drop.size[1] + nail.size[1]
    compiled_clearance = float(centers[0, 2] - centers[1, 2] - face_offsets)
    live_clearance = float(live_centers[0, 2] - live_centers[1, 2] - face_offsets)
    np.testing.assert_allclose([raw['clearance_m'], compiled_clearance],
                               clearance, rtol=0., atol=1e-12)
    np.testing.assert_allclose(live_clearance, clearance, rtol=0., atol=1e-7)
    np.testing.assert_allclose([body.mass[0], drop.size[0], drop.size[1]],
                               [raw['mass_kg'], raw['radius_m'], raw['half_height_m']],
                               rtol=0., atol=1e-12)
    np.testing.assert_allclose(drop.friction, fixture.PRIMARY_DROP_FRICTION, rtol=0., atol=1e-12)
    np.testing.assert_allclose(joint.axis, fixture.PRIMARY_AXIS, rtol=0., atol=1e-12)
    if model.nu or model.dof_damping[dof] or model.dof_frictionloss[dof] or model.body_gravcomp[body.id]:
        raise RuntimeError('Dropper must be passive, undamped and uncompensated')
    return dict(raw=raw, raw_clearance_m=raw['clearance_m'],
                compiled_clearance_m=compiled_clearance, live_clearance_m=live_clearance,
                mass_kg=float(body.mass[0]), radius_m=float(drop.size[0]), height_m=float(2 * drop.size[1]),
                compiled_geom_centers_m=centers.tolist(), live_geom_centers_m=live_centers.tolist(),
                friction=drop.friction.tolist(), slide_axis=joint.axis.tolist(),
                gravity_m_s2=model.opt.gravity.tolist(), nail_upper_surface_m=float(centers[1, 2] + nail.size[1]))


def run_drop(device, clearance, trial_index):
    cfg = fixture.make_controlled_drop_env_cfg()
    dropper = cfg.scene.entities['robot']
    spec_fn = dropper.spec_fn
    raw = {}
    substeps = []

    def apex_spec():
        spec = spec_fn()
        body, geom = spec.body('dropper'), spec.geom('dropper_face')
        body.pos[2] += clearance - fixture.PRIMARY_DROP_H0_M
        _, nail_upper_z = fixture._production_nail_head_geometry()
        lower_z = float(body.pos[2] + geom.pos[2] - geom.size[1])
        raw.update(clearance_m=lower_z - nail_upper_z, lower_face_z_m=lower_z,
                   nail_upper_surface_m=nail_upper_z, mass_kg=float(geom.mass),
                   radius_m=float(geom.size[0]), half_height_m=float(geom.size[1]))
        return spec

    def record_substep(env):
        # Read the same pre-forward contact samples the tracker just used.
        tracker = env._hammer_first_strike
        force = env.scene['hammer_nail_impulse'].data.force[0].sum(dim=0)
        contact = env.scene['hammer_nail_contact'].data.found[0] > 0
        depth = env.scene['nail_block'].data.joint_pos[0, 0]
        substeps.append(dict(step=len(substeps) + 1, contact=bool(contact.any()),
                             force_xyz_n=force.tolist(), raw_depth_m=float(depth),
                             finalized=bool(tracker.finalized[0])))
        return tracker.delivered

    dropper.spec_fn = apex_spec
    cfg.auto_reset = False
    cfg.metrics['first_strike'].params['finalize_on_depth'] = False
    cfg.metrics['raw_substeps'] = MetricsTermCfg(func=record_substep, per_substep=True)
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    try:
        if (env.num_envs != 1 or env.cfg.decimation != 1 or str(env.device) != device
                or env.physics_dt != fixture.PRIMARY_PHYSICS_DT_S
                or env.sim.mj_model.opt.timestep != fixture.PRIMARY_PHYSICS_DT_S):
            raise RuntimeError('Calibration requires one fresh 2 ms world on the requested device')
        env.reset()
        geometry = checked_geometry(env, raw, clearance)
        release = dict(qpos=env.sim.data.qpos[0].tolist(), qvel=env.sim.data.qvel[0].tolist(),
                       contact=bool((env.scene['hammer_nail_contact'].data.found[0] > 0).any()))
        if any(release['qpos']) or any(release['qvel']) or release['contact']:
            raise RuntimeError('Dropper and nail must start at rest with zero slide positions and no contact')

        tracker = env._hammer_first_strike
        action = torch.empty((1, 0), device=env.device)
        for _ in range(500):
            _, _, terminated, truncated, _ = env.step(action)
            if bool((terminated | truncated).any()):
                raise RuntimeError('Drop terminated before a complete J50 measurement')
            if substeps[-1]['finalized']:
                break
        else:
            raise RuntimeError(f'Drop {trial_index} did not complete within one second')

        onset = next(row['step'] for row in substeps if row['contact'])
        if int(tracker.reason[0]) != REASON_WINDOW or len(substeps) != onset + fixture.PRIMARY_WINDOW_SUBSTEPS - 1:
            raise RuntimeError('Expected onset-inclusive 25-sample finalization')
        impulse = float(tracker.delivered[0])
        integrated = env.physics_dt * math.fsum(max(-row['force_xyz_n'][2], 0.)
                                                for row in substeps if row['contact'])
        if not (math.isfinite(impulse) and impulse > 0. and math.isclose(impulse, integrated, rel_tol=1e-6)):
            raise RuntimeError('Full positive J50 must agree with the independent raw contact-force integral')

        return dict(trial_index=trial_index, geometry=geometry, release=release,
                    onset_step=onset, reason='window', contact_time_s=float(tracker.first_contact_time_s[0]),
                    precontact_speed_m_s=float(tracker.v_precontact[0]), J50_ns=impulse,
                    raw_integrated_J50_ns=integrated, depth_at_contact_m=float(tracker.depth_at_contact[0]),
                    peak_tracker_depth_m=float(tracker.peak_depth[0]),
                    peak_raw_depth_m=max(0., *(row['raw_depth_m'] for row in substeps)),
                    substeps=substeps)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'cuda:0'), default='cpu')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists')

    reference = reference_spec('U22')
    z = [point[2] for point in reference['points_m']]
    apex_z = max(z)
    clearance = apex_z - z[-1]
    identity = execution_identity()
    protocol = dict(
        device=args.device, backend='mujoco-warp',
        gpu_name=torch.cuda.get_device_name(args.device) if args.device.startswith('cuda:') else None,
        torch_cuda_version=torch.version.cuda,
        versions={name: metadata.version(name)
                  for name in ('mjlab', 'mujoco', 'mujoco-warp', 'warp-lang', 'torch')},
        physics_dt_s=fixture.PRIMARY_PHYSICS_DT_S, window_substeps=fixture.PRIMARY_WINDOW_SUBSTEPS,
        finalize_on_depth=False, reference_id='U22', reference_sha256=reference['data_sha256'],
        reference_apex_z_m=apex_z, reference_endpoint_z_m=z[-1], clearance_m=clearance,
        depth_stop_m=NAIL_GOAL_DEPTH, release_count=5, retry_count=0, filtered_count=0,
        **identity,
    )
    trials = [run_drop(args.device, clearance, index) for index in range(1, 6)]
    if execution_identity() != identity:
        raise RuntimeError('Calibration sources or assets changed during execution')
    mean_j50 = math.fsum(trial['J50_ns'] for trial in trials) / len(trials)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(dict(schema_version=1, protocol=protocol, trials=trials, mean_J50_ns=mean_j50),
                  stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(f'{args.device} full-window J50 mean over five fresh U22-apex drops: {mean_j50:.16g} N s')


if __name__ == '__main__':
    main()
