"""Opt-in ordinary CaT normalizer checkpoints, independent of pressure schedules."""
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import torch

from .safety_factorial_campaign import identity,validate_identity,CAPS,MARKER

SCHEMA='z1_ordinary_cat_state_v1'
JOINTS=['joint'+str(i) for i in range(1,7)]


def _sources():
    from src.tasks.hammer.cat import hook, constraint_manager
    paths=(Path(hook.__file__),Path(constraint_manager.__file__),Path(__file__))
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def _definition(hook,profile,joints,counter):
    validate_identity(profile)
    if (type(counter) is not int or counter<0 or counter>4800 or counter%24
            or joints!=JOINTS):
        raise ValueError('ordinary CaT checkpoint clock or joint order differs')
    if (hook._velocity_pressure is not None or not hook._use_vel or not hook._use_impulse
            or hook._max_p!=.5 or hook._imp_max_p!=profile['load_max_p']
            or hook._limit!=3.1415 or hook._vel_detection!='substep'
            or hook._cat.tau!=.95 or hook._cat.min_p!=0. or hook._imp_seed!=.001
            or not torch.equal(hook._imp_limit,hook._imp_limit.new_tensor(CAPS))):
        raise ValueError('ordinary CaT checkpoint live pressure definition differs')


def export_state(hook,profile,joints,counter):
    _definition(hook,profile,joints,counter)
    state=dict(schema=SCHEMA,profile=deepcopy(profile),joint_names=list(joints),source_sha256=_sources(),
        common_step_counter=counter,
        running_maxes={key:value.detach().cpu().clone() for key,value in hook._cat.running_maxes.items()},
        impulse_cmax=hook._imp_cmax.detach().cpu().clone(),
        impulse_seeded=hook._imp_seeded.detach().cpu().clone(),
        scope='ordinary learning normalizers only; no physical state, episode-prefix or RNG resume')
    validate_state(hook,state,profile,joints,counter)
    return state


def validate_state(hook,state,profile,joints,counter):
    _definition(hook,profile,joints,counter)
    if (type(state) is not dict or state.get('schema')!=SCHEMA
            or state.get('profile')!=profile or state.get('joint_names')!=joints
            or type(state.get('common_step_counter')) is not int
            or state.get('common_step_counter')!=counter or state.get('source_sha256')!=_sources()):
        raise ValueError('ordinary CaT checkpoint identity/joints/clock missing or changed')
    validate_identity(state['profile'])
    values=state.get('running_maxes')
    allowed={'joint_velocity_excess'}
    if type(values) is not dict or (set(values)!=allowed and not (counter==0 and not values)):
        raise ValueError('ordinary CaT checkpoint velocity EMA missing or unexpected channel')
    for name,value in dict(values,impulse_cmax=state.get('impulse_cmax')).items():
        if (not isinstance(value,torch.Tensor) or value.shape!=(1,6) or value.dtype!=torch.float32
                or not bool(torch.isfinite(value).all() and (value>0).all())):
            raise ValueError('ordinary CaT checkpoint invalid raw EMA: '+name)
    seeded=state.get('impulse_seeded')
    if not isinstance(seeded,torch.Tensor) or seeded.shape!=(1,6) or seeded.dtype!=torch.bool:
        raise ValueError('ordinary CaT checkpoint invalid seed flags')
    if not bool((state['impulse_cmax'][~seeded]==hook._imp_seed).all()):
        raise ValueError('ordinary CaT unseeded columns must retain initial scale')


def restore_state(hook,state,profile,joints,counter):
    validate_state(hook,state,profile,joints,counter)
    # Validate everything before the first mutation. Preserve raw sub-floor EMA.
    hook._cat.running_maxes={key:value.to(hook.device).clone() for key,value in state['running_maxes'].items()}
    hook._imp_cmax=state['impulse_cmax'].to(hook.device).clone()
    hook._imp_seeded=state['impulse_seeded'].to(hook.device).clone()
    hook._cat.reset()


def state_digest(state):
    digest=hashlib.sha256()
    def consume(value):
        if isinstance(value,torch.Tensor):
            value=value.detach().cpu().contiguous()
            digest.update(str((tuple(value.shape),value.dtype)).encode());digest.update(value.numpy().tobytes())
        elif isinstance(value,dict):
            for key in sorted(value):digest.update(key.encode());consume(value[key])
        else:digest.update(json.dumps(value,sort_keys=True,allow_nan=False).encode())
    consume(state)
    return digest.hexdigest()


def _runner_parts(runner,cell):
    env=runner.env.unwrapped
    hook=env.metrics_manager.cfg['cat_soft'].func
    ids=hook._robot_cfg.joint_ids
    names=env.scene['robot'].joint_names
    joints=list(names[ids]) if isinstance(ids,slice) else [names[i] for i in ids]
    return env,hook,identity(cell),joints


@contextmanager
def checkpoint_state(runner,cell,*,evaluation_mode=None):
    """Require state on new checkpoints; validate before underlying model load."""
    if evaluation_mode not in (None,'restored','fresh'):
        raise ValueError('normalizer mode must be restored or explicitly fresh')
    env,hook,profile,joints=_runner_parts(runner,cell)
    original_save,original_load=runner.save,runner.load
    previous={name:runner.__dict__.get(name) for name in ('save','load')}
    def save(path,infos=None):
        state=export_state(hook,profile,joints,env.common_step_counter)
        return original_save(path,dict(infos or {},ordinary_cat_state=state,**{MARKER:profile}))
    def load(path,load_cfg=None,strict=True,map_location=None):
        if evaluation_mode is None:
            raise ValueError('factorial production supports fresh learning only')
        payload=torch.load(path,map_location='cpu',weights_only=False)
        infos=payload.get('infos') or {};state=infos.get('ordinary_cat_state')
        counter=(infos.get('env_state') or {}).get('common_step_counter')
        if infos.get(MARKER)!=profile or (infos.get('impact_speed_contract') or {}).get(MARKER)!=profile:
            raise ValueError('ordinary CaT checkpoint campaign identity differs')
        validate_state(hook,state,profile,joints,counter)
        if type(payload.get('iter')) is not int or payload['iter']!=max(0,counter//24-1):
            raise ValueError('ordinary CaT checkpoint iteration/transition clock differs')
        before=state_digest(export_state(hook,profile,joints,env.common_step_counter))
        result=original_load(path,load_cfg,strict,map_location)
        if env.common_step_counter!=counter:raise ValueError('loaded checkpoint clock differs')
        if evaluation_mode=='restored':restore_state(hook,state,profile,joints,counter)
        actual=export_state(hook,profile,joints,counter if evaluation_mode=='restored' else 0)
        runner.safety_factorial_state_evidence=dict(schema=SCHEMA,mode=evaluation_mode,
            checkpoint_state_sha256=state_digest(state),before_load_state_sha256=before,
            before_first_reset_state_sha256=state_digest(actual),common_step_counter=counter,
            restored_exact=evaluation_mode=='restored' and state_digest(actual)==state_digest(state),
            velocity_pressure_schedule_enabled=False,
            scope='learning normalizers restored; next evaluation uses native fresh physical reset')
        return result
    runner.save,runner.load=save,load
    try:yield runner
    finally:
        for name in ('save','load'):
            if previous[name] is None:runner.__dict__.pop(name,None)
            else:setattr(runner,name,previous[name])
