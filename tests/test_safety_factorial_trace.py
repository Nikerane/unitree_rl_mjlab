"""Payout exposure is current-step aligned and survives rollout flushes."""
from pathlib import Path
import importlib
import pytest
import torch


def api():
    path=Path(__file__).parents[1]/'src/tasks/hammer/rl/safety_factorial_trace.py'
    assert path.is_file(), 'factorial tranche accounting is not implemented'
    return importlib.import_module('src.tasks.hammer.rl.safety_factorial_trace')


def push(ledger,delta,early,reserve,done):
    t=lambda x:torch.tensor(x,dtype=torch.float32)
    d,e,r=t(delta),t(early),t(reserve)
    ledger.push(early=e,reserve=r,delta=d,done=torch.tensor(done),
        raw_payout=e+r,post_payout=(e+r)*(1-d),unpaid=torch.zeros(2),
        telemetry={'load_delta':d[:,None].expand(-1,6),'load_margin':torch.ones(2,6),
                   'velocity_delta':torch.zeros(2,6),'velocity_margin':-torch.ones(2,6),
                   'load_cmax':torch.ones(2,6),'velocity_cmax':torch.ones(2,6)})


def test_terminal_reserve_records_prior_survival_across_rollouts_and_independent_resets():
    m=api();ledger=m.TrancheLedger(2,'cpu',gamma=.99)
    push(ledger,[.2,.1],[0,0],[0,0],[False,False])
    push(ledger,[.1,.2],[2,0],[0,0],[False,False])
    first=ledger.flush(0)
    assert first['tranches']['early']['raw_sum']==2.
    assert first['tranches']['early']['post_cat_sum']==pytest.approx(1.8)
    assert first['tranches']['early']['prior_survival']['mean']==pytest.approx(.8)
    push(ledger,[0.,.1],[0,0],[2,0],[True,False])
    second=ledger.flush(1)
    assert second['carried_prefix_worlds_at_start']==2
    assert second['tranches']['reserve']['terminal_payment_count']==1
    assert second['tranches']['reserve']['winner_counts']==dict(load=0,velocity=0,tie=0,none=1)
    event=second['bounded_events'][0]
    assert event['world']==0 and event['episode_id']==0 and event['episode_policy_step']==3
    assert event['prior_survival']==pytest.approx(.72) and event['reset'] is True
    assert second['tranches']['reserve']['prior_survival']['mean']==pytest.approx(.72)
    assert second['tranches']['reserve']['discounted_to_episode_start_sum']==pytest.approx(2*.72*.99**2)
    push(ledger,[0,0],[1,1],[0,0],[False,False])
    third=ledger.flush(2)
    assert third['tranches']['early']['prior_survival']['min']==pytest.approx(.9*.8*.9)
    assert third['tranches']['early']['prior_survival']['max']==1.


def test_bad_tranche_reward_accounting_rejected_without_advancing_prefix():
    m=api();ledger=m.TrancheLedger(2,'cpu',gamma=.99)
    with pytest.raises(ValueError,match='accounting'):
        ledger.push(early=torch.ones(2),reserve=torch.zeros(2),delta=torch.full((2,),.2),
            done=torch.zeros(2,dtype=torch.bool),raw_payout=torch.ones(2),post_payout=torch.ones(2),unpaid=torch.zeros(2),telemetry={})
    assert torch.equal(ledger.survival,torch.ones(2,dtype=torch.float64))


def test_actual_observed_post_payment_is_not_recomputed_in_double():
    m=api();ledger=m.TrancheLedger(2,'cpu',gamma=.99)
    d=torch.full((2,),.2);observed=torch.nextafter(1-d,torch.ones(2))
    ledger.push(early=torch.ones(2),reserve=torch.zeros(2),delta=d,done=torch.zeros(2,dtype=torch.bool),
        raw_payout=torch.ones(2),post_payout=observed,unpaid=torch.zeros(2),
        telemetry={k:(d[:,None].expand(-1,6) if k=='load_delta' else torch.zeros(2,6)) for k in m.TELEMETRY})
    row=ledger.flush(0)
    assert row['tranches']['early']['post_cat_sum']==float(observed.double().sum())
    assert row['observed_post_payout_sum']==float(observed.double().sum())


def test_max_arm_winner_ties_and_aggregate_mismatch():
    m=api();ledger=m.TrancheLedger(4,'cpu',gamma=.99)
    load=torch.tensor([.2,.1,.3,0.]);vel=torch.tensor([.1,.2,.3,0.]);delta=torch.maximum(load,vel)
    telemetry={key:torch.zeros(4,6) for key in m.TELEMETRY}
    telemetry['load_delta'][:,1]=load;telemetry['velocity_delta'][:,2]=vel
    kwargs=dict(early=torch.ones(4),reserve=torch.zeros(4),done=torch.zeros(4,dtype=torch.bool),
        raw_payout=torch.ones(4),post_payout=1-delta,unpaid=torch.zeros(4),telemetry=telemetry)
    with pytest.raises(ValueError,match='max of recorded arms'):
        ledger.push(delta=delta*.5,**dict(kwargs,post_payout=1-delta*.5))
    assert not ledger.rows and ledger.clock==0
    ledger.push(delta=delta,**kwargs)
    row=ledger.flush(0)['tranches']['early']
    assert row['winner_counts']==dict(load=1,velocity=1,tie=1,none=1)
    assert row['joint_global_winner_counts']['load_delta']==[0,2,0,0,0,0]
    assert row['joint_global_winner_counts']['velocity_delta']==[0,0,2,0,0,0]


def test_event_detail_cap_keeps_allworld_aggregates():
    m=api();ledger=m.TrancheLedger(9,'cpu',gamma=.99)
    for _ in range(24):
        zeros=torch.zeros(9)
        ledger.push(early=torch.ones(9),reserve=zeros,delta=zeros,done=torch.ones(9,dtype=torch.bool),
            raw_payout=torch.ones(9),post_payout=torch.ones(9),unpaid=zeros,
            telemetry={key:torch.zeros(9,6) for key in m.TELEMETRY})
    row=ledger.flush(0)
    assert len(row['bounded_events'])==32 and row['bounded_events_omitted']==24*8-32
    assert row['tranches']['early']['payment_count']==24*9 and row['native_resets']==24*9
    assert row['bounded_world_ids']==list(range(8))


def test_trace_validator_rejects_missing_winner_and_nonfinite_evidence(tmp_path):
    import json
    from copy import deepcopy
    m=api();ledger=m.TrancheLedger(2,'cpu',gamma=.99)
    for _ in range(24):push(ledger,[.2,0],[1,0],[0,0],[False,False])
    row=ledger.flush(0);row['storage_join_verified']=True
    path=tmp_path/'trace.jsonl';path.write_text(json.dumps(row)+'\n')
    assert m.validate_trace(path,1)==1
    for mutation in ('winner','nonfinite','event_cap'):
        changed=deepcopy(row)
        if mutation=='winner':changed['tranches']['early']['winner_counts']['load']=0
        elif mutation=='nonfinite':changed['tranches']['early']['prior_weighted_raw_sum']=float('nan')
        else:changed['bounded_events']*=2
        path.write_text(json.dumps(changed)+'\n')
        with pytest.raises(ValueError):m.validate_trace(path,1)
