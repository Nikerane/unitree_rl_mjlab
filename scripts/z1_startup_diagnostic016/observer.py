"""Explicit pure lifecycle and native read-only callback attachment.

This is a recorder building block, not an admitted physics driver. Caller must
supply copied native channels, policy input and true pre-reset causes.
"""
from contextlib import contextmanager
from copy import deepcopy
import os
from .trace_contract import (need,check_channels,check_array,STATE_CHANNELS,
    PHYSICS_CHANNELS,validate_trace,serialized_bytes)

class Recorder:
    def __init__(self): self.trace=None; self.closed=False
    def reset(self,state):
        need(self.trace is None,'reset already recorded'); check_channels(state,STATE_CHANNELS)
        self.trace=dict(schema='z1_startup013',reset=dict(sample=0,command=None,command_valid=False,state=deepcopy(state)),physics=[],policy=[],causes=None,reason=None,censored=None,common={})
    def _open(self): need(self.trace is not None and not self.closed and self.trace['causes'] is None,'recorder not active')
    def policy(self,actor_input,raw_action,clipped_action):
        self._open(); t=self.trace; n=len(t['physics']); p=len(t['policy'])
        need(n==p*80 and p<10,'policy call out of order')
        for v,s in ((actor_input,(32,43)),(raw_action,(32,13)),(clipped_action,(32,13))): check_array(v,s)
        t['policy'].append(deepcopy(dict(sample=n,actor_input=actor_input,raw_action=raw_action,clipped_action=clipped_action)))
    def physics(self,channels):
        self._open(); t=self.trace; i=len(t['physics'])+1
        need(i<=800 and len(t['policy'])==(i-1)//80+1,'physics/policy order differs')
        check_channels(channels,PHYSICS_CHANNELS)
        t['physics'].append(dict(sample=i,time_s=i*.00025,pd_count=(i-1)//8+1,policy_count=(i-1)//80+1,site_lag=-1,channels=deepcopy(channels)))
    def pre_reset(self,causes):
        self._open(); self.trace['causes']=deepcopy(causes)
    def finish(self,reason,common=None):
        need(self.trace is not None and not self.closed,'recorder closed')
        t=deepcopy(self.trace); t.update(reason=reason,censored=len(t['physics'])<800)
        t['common']=deepcopy(common)
        validate_trace(t); self.trace=t; self.closed=True; return deepcopy(t)
    def write(self,path,max_bytes):
        need(type(max_bytes) is int and 0<max_bytes<=256*1024**2,'invalid byte cap')
        body=serialized_bytes(self.trace); need(len(body)<=max_bytes,'byte cap exceeded before creation')
        fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
        with os.fdopen(fd,'wb') as stream:
            stream.write(body); stream.flush(); os.fsync(stream.fileno())

@contextmanager
def attach_native_seams(env,before_integration,after_substep,pre_reset):
    """Compose native seams, preserving callback return values and lookup state.

    Integration callback sees newly sampled/held PD commands, pre-integration
    qpos/qvel. Substep callback sees integrated qpos and lagged native site view.
    Reset callback MUST latch termination-manager flags before reset clears them.
    No observation manager, getter, forward or RNG operation occurs here.
    """
    need(env.num_envs==32,'all32 worlds required')
    seams=((env._sampled_pd500,'original_step',before_integration,False),
           (env.metrics_manager,'compute_substep',after_substep,True),
           (env,'_reset_idx',pre_reset,False))
    saved=[]; missing=object()
    try:
        for obj,name,callback,after in seams:
            original=getattr(obj,name); need(callable(original) and callable(callback),'invalid callback seam')
            saved.append((obj,name,obj.__dict__.get(name,missing)))
            def wrapped(*args,_original=original,_callback=callback,_after=after,_name=name,**kwargs):
                if not _after:
                    if _name=='_reset_idx': _callback(env,args[0] if args else kwargs.get('env_ids'))
                    else: _callback(env)
                result=_original(*args,**kwargs)
                if _after: _callback(env)
                return result
            setattr(obj,name,wrapped)
        yield
    finally:
        for obj,name,previous in reversed(saved):
            if previous is missing: obj.__dict__.pop(name,None)
            else: setattr(obj,name,previous)
