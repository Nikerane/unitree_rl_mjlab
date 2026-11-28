"""Bounded actual-training tranche exposure; no reward or constraint mutation."""
from contextlib import contextmanager
import json
from pathlib import Path
import torch

SCHEMA='z1_safety_factorial_tranche_v1'
TELEMETRY=('load_delta','velocity_delta','load_margin','velocity_margin','load_cmax','velocity_cmax')


def _stats(value):
    if not value.numel():return dict(min=None,mean=None,max=None)
    return dict(min=float(value.min()),mean=float(value.double().mean()),max=float(value.max()))


def _joint_stats(value):
    if not value.numel():return dict(min=None,mean=None,max=None)
    return dict(min=value.amin(0).cpu().tolist(),mean=value.double().mean(0).cpu().tolist(),max=value.amax(0).cpu().tolist())


class TrancheLedger:
    def __init__(self,worlds,device,*,gamma):
        if type(worlds) is not int or worlds<=0 or not 0<gamma<=1:
            raise ValueError('invalid tranche ledger dimensions or gamma')
        self.worlds,self.gamma=worlds,gamma
        self.survival=torch.ones(worlds,dtype=torch.float64,device=device)
        self.age=torch.zeros(worlds,dtype=torch.long,device=device)
        self.episode=torch.zeros(worlds,dtype=torch.long,device=device)
        self.clock=0
        self.rows=[]

    def push(self,*,early,reserve,delta,done,raw_payout,post_payout,unpaid,telemetry):
        for value in (early,reserve,delta,raw_payout,post_payout,unpaid):
            if value.shape!=(self.worlds,) or not bool(torch.isfinite(value).all()):
                raise ValueError('invalid tranche transition shape or finite values')
        if (done.shape!=(self.worlds,) or done.dtype!=torch.bool
                or not bool(((delta>=0)&(delta<=1)).all())
                or not bool((early>=0).all() and (reserve>=0).all())
                or not torch.allclose(raw_payout,early+reserve,rtol=1e-6,atol=1e-7)
                or not torch.allclose(post_payout,raw_payout*(1-delta),rtol=1e-6,atol=1e-7)):
            raise ValueError('current-step tranche/CaT accounting mismatch')
        if set(telemetry)!=set(TELEMETRY) or any(v.shape!=(self.worlds,6) or not bool(torch.isfinite(v).all()) for v in telemetry.values()):
            raise ValueError('tranche pressure telemetry differs')
        load=telemetry['load_delta'].amax(-1);velocity=telemetry['velocity_delta'].amax(-1)
        if not torch.equal(delta,torch.maximum(load,velocity)):
            raise ValueError('tranche aggregate delta differs from max of recorded arms')
        # Preserve the authoritative observed float32 total. For simultaneous
        # tranches allocate early at current precision and reserve the residual.
        early_post=torch.where(reserve==0,post_payout,early*(1-delta))
        reserve_post=post_payout-early_post
        row={key:value.detach().clone() for key,value in dict(early=early,reserve=reserve,
            early_post=early_post,reserve_post=reserve_post,observed_post=post_payout,
            unpaid=unpaid,delta=delta,done=done,**telemetry).items()}
        row.update(prior_survival=self.survival.clone(),episode_age=self.age.clone(),
                   episode_id=self.episode.clone(),global_policy_step=self.clock+1)
        self.rows.append(row)
        self.survival*=1-delta.double()
        self.age+=1
        self.survival[done]=1.
        self.age[done]=0
        self.episode[done]+=1
        self.clock+=1

    def flush(self,update):
        if not self.rows:raise ValueError('empty tranche rollout')
        stack=lambda key:torch.stack([r[key] for r in self.rows])
        delta,prior,age,done=(stack(k) for k in ('delta','prior_survival','episode_age','done'))
        result=dict(schema=SCHEMA,update=update,worlds=self.worlds,rollout_steps=len(self.rows),
            samples=self.worlds*len(self.rows),gamma=self.gamma,
            carried_prefix_worlds_at_start=int((self.rows[0]['episode_age']>0).sum()),
            native_resets=int(done.sum()),tranches={},bounded_world_ids=list(range(min(8,self.worlds))),
            bounded_events=[],bounded_event_limit=32,bounded_events_omitted=0,observed_post_payout_sum=float(stack('observed_post').double().sum()),
            allocation='observed float32 total; sole tranche exact; simultaneous early=float32(early*(1-delta)), reserve=observed-total minus early allocation',
            prefix_semantics='product of prior(1-delta) since native reset; excludes current delta and gamma; never reset at rollout flush')
        for tranche in ('early','reserve'):
            raw=stack(tranche);paid=raw>0;post=stack(tranche+'_post').double()
            load=stack('load_delta').amax(-1);velocity=stack('velocity_delta').amax(-1)
            positive=delta>0
            winner_counts=dict(load=int((paid&positive&(load>velocity)).sum()),
                velocity=int((paid&positive&(velocity>load)).sum()),
                tie=int((paid&positive&(load==velocity)).sum()),none=int((paid&~positive).sum()))
            raw_sum=float(raw.double().sum());post_sum=float(post.sum())
            result['tranches'][tranche]=dict(payment_count=int(paid.sum()),
                terminal_payment_count=int((paid&done).sum()),raw_sum=raw_sum,post_cat_sum=post_sum,
                payout_weighted_delta=None if raw_sum==0 else 1-post_sum/raw_sum,
                winner_counts=winner_counts,
                joint_global_winner_counts={key:((stack(key)==delta[:,:,None])&positive[:,:,None]&paid[:,:,None]).sum((0,1)).cpu().tolist() for key in ('load_delta','velocity_delta')},
                prior_weighted_raw_sum=float((raw.double()*prior).sum()),
                prior_weighted_post_cat_sum=float((post*prior).sum()),
                current_delta=_stats(delta[paid]),prior_survival=_stats(prior[paid]),
                prior_gamma_discount=_stats((self.gamma**age)[paid]),
                discounted_to_episode_start_sum=float((post*prior*(self.gamma**age)).sum()),
                pressure={key:_joint_stats(stack(key)[paid]) for key in TELEMETRY})
        for row in self.rows:
            for world in range(min(8,self.worlds)):
                if not bool(row['early'][world]>0 or row['reserve'][world]>0 or row['done'][world]):continue
                if len(result['bounded_events'])>=32:
                    result['bounded_events_omitted']+=1
                    continue
                event=dict(world=world,episode_id=int(row['episode_id'][world]),
                    event_id=int(row['episode_id'][world]),
                    event_id_semantics='one native event per episode under this frozen owner',
                    global_policy_step=row['global_policy_step'],
                    episode_policy_step=int(row['episode_age'][world])+1,
                    prior_survival=float(row['prior_survival'][world]),current_delta=float(row['delta'][world]),
                    early=float(row['early'][world]),reserve=float(row['reserve'][world]),
                    unpaid=float(row['unpaid'][world]),reset=bool(row['done'][world]))
                result['bounded_events'].append(event)
        self.rows.clear()
        return result


@contextmanager
def attach_tranche_trace(runner,path,*,max_updates,max_bytes=8*1024*1024):
    env,alg=runner.env.unwrapped,runner.alg
    if max_updates not in (1,200) or not 0<max_bytes<=8*1024*1024 or alg.storage.num_transitions_per_env!=24:
        raise ValueError('tranche trace requires bounded factorial rollout budget')
    path=Path(path)
    if not path.is_absolute():raise ValueError('tranche trace path must be absolute')
    stream=path.open('xb');ledger=TrancheLedger(env.num_envs,env.device,gamma=alg.gamma)
    hook=env.metrics_manager.cfg['cat_soft'].func
    old_metrics,old_returns=env.metrics_manager.compute,alg.compute_returns
    previous_metrics=env.metrics_manager.__dict__.get('compute')
    previous_returns=alg.__dict__.get('compute_returns')
    counters=dict(update=0,bytes=0)
    def metrics(*args,**kwargs):
        result=old_metrics(*args,**kwargs)
        if counters['update']>=max_updates or len(ledger.rows)!=alg.storage.step or len(ledger.rows)>=24:
            raise ValueError('tranche trace/storage collection clock differs')
        owner=env._split_impulse
        cfg=env.reward_manager.get_term_cfg('delivered_impulse')
        index=env.reward_manager.active_terms.index('delivered_impulse')
        actual=env.reward_manager._step_reward[:,index]*env.step_dt
        if cfg.weight!=1. or not torch.allclose(actual,owner.step['raw_impulse_payout'],rtol=1e-6,atol=1e-7):
            raise ValueError('tranche reward producer does not equal optimized unit-weight payment')
        cm=hook._cat
        ledger.push(early=owner.step['early_paid'],reserve=owner.step['reserve_paid'],
            delta=env.extras['cat_delta'],done=env.reset_buf,
            raw_payout=owner.step['raw_impulse_payout'],post_payout=owner.step['post_cat_impulse_payout'],
            unpaid=owner.step['unpaid'],
            telemetry=dict(load_delta=cm.probs['joint_impulse_excess'],velocity_delta=cm.probs['joint_velocity_excess'],
                load_margin=cm.raw_constraints['joint_impulse_excess'],velocity_margin=cm.raw_constraints['joint_velocity_excess'],
                load_cmax=hook._imp_cmax.expand(env.num_envs,-1),
                velocity_cmax=cm.running_maxes['joint_velocity_excess'].expand(env.num_envs,-1)))
        return result
    def returns(*args,**kwargs):
        result=old_returns(*args,**kwargs)
        if len(ledger.rows)!=24 or alg.storage.step!=24:
            raise ValueError('tranche trace requires complete native rollout')
        delta=torch.stack([r['delta'] for r in ledger.rows]);done=torch.stack([r['done'] for r in ledger.rows])
        if not torch.equal(alg.storage.soft_dones.reshape_as(delta),delta) or not torch.equal(alg.storage.dones.reshape_as(done).bool(),done):
            raise ValueError('tranche current delta/native reset storage join differs')
        row=ledger.flush(counters['update']);row['storage_join_verified']=True
        body=(json.dumps(row,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()
        if counters['bytes']+len(body)>max_bytes:raise ValueError('tranche trace byte cap exceeded')
        stream.write(body);stream.flush();counters['bytes']+=len(body);counters['update']+=1
        return result
    env.metrics_manager.compute,alg.compute_returns=metrics,returns
    try:
        yield ledger
        if ledger.rows or counters['update']!=max_updates:raise ValueError('incomplete tranche training trace')
    finally:
        for obj,key,value in ((env.metrics_manager,'compute',previous_metrics),(alg,'compute_returns',previous_returns)):
            if value is None:obj.__dict__.pop(key,None)
            else:setattr(obj,key,value)
        stream.close()


def validate_trace(path,expected_updates):
    rows=[json.loads(line) for line in Path(path).read_text().splitlines()]
    if len(rows)!=expected_updates:raise ValueError('tranche trace update count differs')
    def finite(value):
        import math
        if isinstance(value,float):return math.isfinite(value)
        if isinstance(value,dict):return all(finite(v) for v in value.values())
        if isinstance(value,list):return all(finite(v) for v in value)
        return True
    for i,row in enumerate(rows):
        if not finite(row):raise ValueError('nonfinite tranche trace evidence')
        if (row['schema']!=SCHEMA or row['update']!=i or row['rollout_steps']!=24
                or row['samples']!=24*row['worlds'] or row.get('storage_join_verified') is not True
                or set(row['tranches'])!={'early','reserve'}
                or row.get('bounded_event_limit')!=32
                or row.get('bounded_world_ids')!=list(range(min(8,row['worlds'])))
                or len(row.get('bounded_events',[]))>32
                or type(row.get('bounded_events_omitted')) is not int or row['bounded_events_omitted']<0):
            raise ValueError('tranche trace schema or storage accounting differs')
        for value in row['tranches'].values():
            winners=value.get('winner_counts',{})
            if (set(winners)!={'load','velocity','tie','none'}
                    or any(type(v) is not int or v<0 for v in winners.values())
                    or sum(winners.values())!=value['payment_count']
                    or not 0<=value['terminal_payment_count']<=value['payment_count']<=row['samples']
                    or set(value.get('pressure',{}))!=set(TELEMETRY)
                    or set(value.get('joint_global_winner_counts',{}))!={'load_delta','velocity_delta'}):
                raise ValueError('tranche winner or pressure evidence differs')
            for counts in value['joint_global_winner_counts'].values():
                if len(counts)!=6 or any(type(v) is not int or not 0<=v<=value['payment_count'] for v in counts):
                    raise ValueError('tranche joint winner counts differ')
            if not 0<=value['post_cat_sum']<=value['raw_sum']+1e-6:
                raise ValueError('tranche trace positive payment accounting differs')
    return len(rows)
