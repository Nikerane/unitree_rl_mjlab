"""Controlled native graded-family, signed-reward and dual-mask return qualification."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from tensordict import TensorDict
from scripts.speed_families import ARMS, COLUMNS, NAMES, FamilyLedger, select_delta
from scripts.u20_constraint_screen import apply_constraint, ceiling
from src.tasks.hammer.cat.constraint_manager import CaT
from src.tasks.hammer.rl.cat_ppo import CatPPO
from src.tasks.hammer.rl.cat_storage import CatRolloutStorage


def verify_returns(delta, device):
    n = len(delta)
    obs = TensorDict({'policy':torch.zeros(n,3,device=device)},batch_size=[n])
    st = CatRolloutStorage('rl',n,1,obs,[2],device=device)
    t = st.Transition()
    t.observations = obs
    t.actions = torch.zeros(n,2,device=device)
    t.dones = torch.zeros(n,device=device)
    t.dones[0] = 1.
    t.dones[-1] = 1.
    t.values = torch.zeros(n,1,device=device)
    positive = torch.full((n,),2.,device=device)
    penalty = torch.full_like(positive,.3)
    t.rewards = CatPPO._cat_scale_reward(positive-penalty,delta,positive)
    t.actions_log_prob = torch.zeros(n,device=device)
    t.distribution_params = (t.actions,t.actions)
    t.soft_dones = delta
    st.add_transition(t)
    torch.testing.assert_close(st.soft_dones[0,:,0],delta)
    expected_reward = (1-delta)*positive-penalty
    torch.testing.assert_close(st.rewards[0,:,0],expected_reward)
    last_value = torch.ones(n,1,device=device)*3
    alg = SimpleNamespace(critic=lambda _:last_value,storage=st,gamma=.99,lam=.95,normalize_advantage_per_mini_batch=True)
    CatPPO.compute_returns(alg,obs)
    expected_return = expected_reward + (1-delta)*.99*(1-t.dones)*3.
    torch.testing.assert_close(st.returns[0,:,0],expected_return,rtol=1e-6,atol=1e-6)


def check(device):
    records=[]
    for arm in ARMS:
        schedule=[ceiling(arm,i) for i in range(200)]
        end = 1. if arm.endswith("100") else .90
        ramp = arm.startswith("speedramp")
        assert schedule[0] == (.05 if ramp else end) and schedule.index(end) == (159 if ramp else 0)
        assert all(x == end for x in schedule[159:])
        for i in (0,79,159,199):
            v=schedule[i]
            # Three isolated fractional/saturated pairs followed by simultaneous, tied and discordant winners.
            severity=torch.tensor([[0,0,0],[.25,0,0],[1,0,0],[0,.25,0],[0,1,0],[0,0,.25],[0,0,1],
                                   [.4,.4,.4],[.25,1,1],[1,.25,.25],[1,1,1],[.5,v,0],[.5,v,v]],device=device)
            manager=CaT(device=device)
            for k,name in enumerate(NAMES):
                margin=severity.new_full((len(severity),6),-.2)
                margin[:,2*k]=severity[:,k]
                manager.add('joint_'+name+'_excess',margin,max_p=.5)
            expected=severity*severity.new_tensor([v,.5,.5]); true_delta=expected.amax(-1)
            c=apply_constraint(arm,manager.probs,manager.raw_constraints,v)
            for k,name in enumerate(NAMES): torch.testing.assert_close(c[name],expected[:,k],rtol=1e-6,atol=1e-7)
            extras={CatPPO.DELTA_KEY:manager.get_probs()}
            actual=select_delta(extras,CatPPO.DELTA_KEY,c,v)
            torch.testing.assert_close(true_delta,actual)
            verify_returns(actual,device)
            ledger=FamilyLedger(device);ledger.add(c,v);ledger.finish_rollout()
            for k,rec in enumerate(ledger.history[0]):
                data=dict(zip(COLUMNS,rec)); positive=expected[:,k]>0; winner=(expected[:,k]==true_delta)&positive
                ties=(expected==true_delta[:,None]).sum(-1)>1
                assert data['strict_winner']==int((winner & ~ties).sum())
                assert data['positive_tied_winner']==int((winner & ties).sum())
                assert data['positive_masked']==int((positive & ~winner).sum())
            records.append(dict(arm=arm,index=i,caps=[v,.5,.5],normalized_physical_excess=severity.tolist(),family_candidates=expected.tolist(),selected_delta=actual.tolist(),signed_reward_and_bootstrap_verified=True))
    return dict(device=device,native_base_ceiling=.5,cases=records)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.write_text(json.dumps(check(a.device),indent=2,allow_nan=False)+'\n')
