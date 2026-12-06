"""Independent episode-level U20 material, hammer-inertia and joint-default draws."""
import numpy as np
import torch
from scripts.fixed_panel import take
from mjlab.managers.event_manager import EventTermCfg, RecomputeLevel, requires_model_fields


FACE = 'robot/hammer_head_0'
NAIL = 'nail_block/nail_head'
TOOL = 'robot/hammer'
PAIR = 'u20_hammer_face_nail_head'
RANGES = {'mass': (.95, 1.05), 'friction': (.9, 1.1), 'offsets': (-.01, .01)}
STREAMS = {'mass': 1, 'friction': 2, 'offsets': 3}


def uniform_draw(worlds, ordinals, seed, factor):
    """Reproducible discrete uniform samples keyed by world, reset count and factor."""
    width = 6 if factor == 'offsets' else 1
    columns = torch.arange(width, device=worlds.device)
    bits = 0xffffffff
    x = (int(seed) + 2654435761 * worlds[:, None] + 668265263 * ordinals[:, None]
         + 374761393 * STREAMS[factor] + 1274126177 * columns) & bits
    for _ in range(2):
        x = (((x >> 16) ^ x) * 0x45d9f3b) & bits
    x = (x >> 16) ^ x
    unit = (x >> 8).to(torch.float32) * (1. / 16777216.)
    lo, hi = RANGES[factor]
    return lo + (hi - lo) * unit


def install_pair(spec):
    # Match the existing equal-priority, positive solref mixing exactly before scaling friction.
    model = spec.compile()
    face, nail = model.geom(FACE).id, model.geom(NAIL).id
    if model.npair or not (model.geom_contype[face] & model.geom_conaffinity[nail]):
        raise ValueError('Expected the original material-mixed hammer–nail collision')
    if model.geom_priority[face] != model.geom_priority[nail]:
        raise ValueError('Unexpected material priority at the hammer–nail interface')
    ids = [face, nail]
    weights = model.geom_solmix[ids]
    if (weights <= 0).any() or (model.geom_solref[ids, 0] <= 0).any():
        raise ValueError('Expected positive material mixing and solver reference values')
    f = model.geom_friction[ids].max(0)
    spec.add_pair(name=PAIR, geomname1=FACE, geomname2=NAIL,
                  condim=int(model.geom_condim[ids].max()), friction=f[[0, 0, 1, 2, 2]],
                  margin=model.geom_margin[ids].sum(), gap=model.geom_gap[ids].sum(),
                  solref=np.average(model.geom_solref[ids], axis=0, weights=weights),
                  solimp=np.average(model.geom_solimp[ids], axis=0, weights=weights),
                  solreffriction=[0., 0.])


def new_draw(env, ids, seed, factor):
    if not hasattr(env, '_u20_physics_dr'):
        env._u20_physics_dr = {}
    if factor not in env._u20_physics_dr:
        width = 6 if factor == 'offsets' else 1
        env._u20_physics_dr[factor] = {
            'seed': seed, 'ordinal': torch.zeros(env.num_envs, dtype=torch.long, device=env.device),
            'values': torch.zeros((env.num_envs, width), device=env.device),
        }
    entry = env._u20_physics_dr[factor]
    old = entry['ordinal'][ids]
    field = {"mass":"hammer_mass_and_inertia_multiplier", "friction":"effective_sliding_friction_multiplier", "offsets":"encoder_bias_j1_j6_rad"}[factor]
    sample = take(field, ids)
    entry['values'][ids] = sample
    entry['ordinal'][ids] = old + 1
    return sample


@requires_model_fields('body_mass', 'body_inertia', recompute=RecomputeLevel.set_const)
def hammer_mass(env, env_ids, seed):
    scale = new_draw(env, env_ids, seed, 'mass')
    body = env.sim.mj_model.body(TOOL).id
    mass = env.sim.get_default_field('body_mass')[body]
    inertia = env.sim.get_default_field('body_inertia')[body]
    env.sim.model.body_mass[env_ids, body] = scale[:, 0] * mass
    env.sim.model.body_inertia[env_ids, body] = scale * inertia


@requires_model_fields('pair_friction')
def nail_friction(env, env_ids, seed):
    scale = new_draw(env, env_ids, seed, 'friction')
    pair = env.sim.mj_model.pair(PAIR).id
    nominal = env.sim.get_default_field('pair_friction')[pair]
    env.sim.model.pair_friction[env_ids, pair, :2] = scale * nominal[:2]


def default_offsets(env, env_ids, seed):
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    offsets = new_draw(env, env_ids, seed, 'offsets')
    entity = env.scene['robot']
    entry = env._u20_physics_dr['offsets']
    if 'nominal' not in entry:
        joint_ids, names = entity.find_joints([f'joint{i}' for i in range(1, 7)], preserve_order=True)
        if names != [f'joint{i}' for i in range(1, 7)]:
            raise ValueError('Unrecognized robot joints for default offsets')
        entry['joints'] = torch.tensor(joint_ids, device=env.device)
        entry['nominal'] = entity.data.default_joint_pos[:, entry['joints']].clone()
    joints = entry['joints']
    entity.data.default_joint_pos[env_ids[:, None], joints] = entry['nominal'][env_ids] + offsets


def configure_physics_dr(cfg, factors, *, seed):
    names = set(factors)
    unknown = names.difference(RANGES)
    if unknown:
        raise ValueError(f'Unsupported U20 physics factors: {unknown}')
    if 'friction' in names:
        original = cfg.scene.spec_fn

        def add_contact_pair(spec):
            if original is not None:
                original(spec)
            install_pair(spec)
        cfg.scene.spec_fn = add_contact_pair
    functions = {'mass': hammer_mass, 'friction': nail_friction, 'offsets': default_offsets}
    for name in sorted(names):
        cfg.events[f'u20_dr_{name}'] = EventTermCfg(
            func=functions[name], mode='startup' if name == 'offsets' else 'reset', params={'seed': int(seed)})


def physics_receipt(env, ids=None):
    model = env.sim.mj_model
    if ids is None:
        ids = torch.arange(env.num_envs, device=env.device)
    active = getattr(env, '_u20_physics_dr', {})
    tool = model.body(TOOL).id
    pair_ids = [model.geom(FACE).id, model.geom(NAIL).id]
    mu = model.geom_friction[pair_ids].max(0)
    if 'offsets' in active:
        nominal_q = active['offsets']['nominal'][ids]
    else:
        robot = env.scene['robot']
        joints, _ = robot.find_joints([f'joint{i}' for i in range(1, 7)], preserve_order=True)
        nominal_q = robot.data.default_joint_pos[ids][:, joints]
    result = {'worlds': ids.tolist(), 'factors': {}, 'nominal': {
        'hammer_mass_kg': float(model.body_mass[tool]),
        'hammer_principal_inertia_kg_m2': model.body_inertia[tool].tolist(),
        'face_nail_friction': mu[[0, 0, 1, 2, 2]].tolist(),
        'default_joint_positions_rad': nominal_q.tolist(),
    }}
    for name, entry in active.items():
        samples = entry['values'][ids]
        item = {'seed': entry['seed'], 'range': list(RANGES[name]),
                'sampling': 'once_per_simulator_world' if name == 'offsets' else 'each_physical_reset',
                'sampled_value': samples.tolist(), 'draw_count': entry['ordinal'][ids].tolist()}
        if name == 'mass':
            b = model.body(TOOL).id
            item.update(body=TOOL, nominal_mass_kg=float(model.body_mass[b]),
                        nominal_inertia_kg_m2=model.body_inertia[b].tolist(),
                        effective_mass_kg=env.sim.model.body_mass[ids, b].tolist(),
                        effective_inertia_kg_m2=env.sim.model.body_inertia[ids, b].tolist())
        elif name == 'friction':
            p = model.pair(PAIR).id
            item.update(contact_geoms=[FACE, NAIL], contact_dimension=int(model.pair_dim[p]),
                        nominal_friction=model.pair_friction[p].tolist(),
                        effective_pair_friction=env.sim.model.pair_friction[ids, p].tolist())
        else:
            q = env.scene['robot'].data.default_joint_pos
            item.update(joints=[f'joint{i}' for i in range(1, 7)], units='rad',
                        nominal_default_rad=entry['nominal'][ids].tolist(),
                        effective_default_rad=q[ids[:, None], entry['joints']].tolist())
        result['factors'][name] = item
    return result
