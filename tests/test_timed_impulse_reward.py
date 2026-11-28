from types import SimpleNamespace as NS
import pytest
import torch
from scripts import z1_u22_timed_pair as timed
from src.tasks.hammer.rl.recovery_budget_campaign import configured


def test_inactive_recovery_profile_does_not_require_optional_source():
    assert configured(NS()) is None


def clock(t, steps, started=None, finalized=None):
    n=len(t);onset=torch.full((n,),.413)
    return NS(num_envs=n,device='cpu',step_dt=.02,physics_dt=.00025,
              cfg=NS(episode_length_s=5.),episode_length_buf=torch.tensor(steps),
              _hammer_first_strike=NS(started=torch.ones(n,dtype=torch.bool) if started is None else torch.tensor(started),
               finalized=torch.ones(n,dtype=torch.bool) if finalized is None else torch.tensor(finalized),
               first_contact_time_s=onset,_substep_count=torch.tensor([round(x/.00025) for x in t]),
               delivered=torch.full((n,),.1)))


@pytest.mark.parametrize('shape',['exponential','tanh'])
@pytest.mark.parametrize('delay',[50,200])
def test_deadline_once_and_partial_reset_preserve_captured_reward(shape,delay):
    owner=timed.TimedImpulseReward(2,'cpu',shape=shape,delay_ms=delay,reference_ns=.1,k=1.,weight=.5)
    before=.46 if delay==50 else .6;due=.48 if delay==50 else .62
    env=clock([before,due],[23,31])
    result=owner(env,torch.zeros(2,3),clip_steps=21,coefficient=100.)
    assert result['impulse_due'].tolist()==[False,True]
    expected=.5*(1-torch.exp(torch.tensor(-1.))) if shape=='exponential' else .5*torch.tanh(torch.tensor(1.))
    torch.testing.assert_close(result['reward'],torch.tensor([0.,float(expected)]))
    captured=result['reward'].clone();owner.reset(torch.tensor([0]))
    assert owner.paid.tolist()==[False,True]
    assert not owner(env,torch.zeros(2,3),clip_steps=21,coefficient=100.)['impulse_due'].any()
    owner.reset(torch.tensor([1]));assert captured[1]==expected
    assert not owner.paid.any()


def test_tracking_keeps_contact_endpoint_and_stops_after_it():
    owner=timed.TimedImpulseReward(2,'cpu',shape='exponential',delay_ms=200,reference_ns=.1,k=1.,weight=.5)
    env=clock([.42,.44],[21,22],finalized=[False,False])
    result=owner(env,torch.zeros(2,3),clip_steps=21,coefficient=100.)
    torch.testing.assert_close(result['tracking_reward'],torch.tensor([.01,0.]))
    assert not result['impulse_due'].any()


@pytest.mark.parametrize(
    "saved_objective, expected_after_clip",
    [
        pytest.param(None, 0., id="new-training"),
        pytest.param(
            {"tracking_horizon": "through_inclusive_reference_step_regardless_of_contact"},
            0., id="matched-control-checkpoint",
        ),
        pytest.param(
            {"termination": {"mode": "contact", "reward_after_reference": "clamped_endpoint_tracking"}},
            .01, id="legacy-contact-checkpoint",
        ),
        pytest.param({}, .01, id="legacy-reference-checkpoint"),
    ],
)
def test_tracking_only_reward_uses_checkpoint_horizon(saved_objective, expected_after_clip):
    env = clock([.4, .42, .44, .62, 5.], [20, 21, 22, 31, 250],
                started=[False, True, True, True, False])
    error = torch.tensor([[.1, 0., 0.], [.1, 0., 0.], [0., 0., 0.], [0., 0., 0.], [0., 0., 0.]])
    reward = timed.tracking_reward(
        error, env.step_dt, 100., step=env.episode_length_buf,
        clip_steps=timed.reference_reward_cutoff(21, saved_objective),
    )
    torch.testing.assert_close(reward, torch.tensor([.0036787944, .0036787944] + [expected_after_clip] * 3))


def test_no_contact_or_incomplete_window_never_pays():
    owner=timed.TimedImpulseReward(2,'cpu',shape='tanh',delay_ms=50,reference_ns=.1,k=1.,weight=.5)
    env=clock([5.,.48],[250,24],started=[False,True],finalized=[False,False])
    assert not owner(env,torch.zeros(2,3),clip_steps=21,coefficient=100.)['reward'].any()


@pytest.mark.parametrize('name,value',[('reference_ns',0.),('k',0.),('weight',-1.),('delay_ms',100),('shape','other')])
def test_invalid_protocol_rejected(name,value):
    args=dict(shape='exponential',delay_ms=50,reference_ns=.1,k=1.,weight=.5);args[name]=value
    with pytest.raises(ValueError):timed.TimedImpulseReward(1,'cpu',**args)


def test_inactive_exploration_metadata_does_not_import_recovery_observer():
    from src.tasks.hammer.rl.exploration038_contract import metadata038
    assert metadata038(NS(cfg=NS())) is None


@pytest.mark.parametrize('physics_dt',[.00025,.002])
@pytest.mark.parametrize('delay',[50,200])
def test_every_contact_tick_pays_once_at_deadline_or_is_censored_at_cap(physics_dt,delay):
    total=round(5/physics_dt);period=round(.02/physics_dt)
    onset=torch.arange(1,total+1)
    owner=timed.TimedImpulseReward(total,'cpu',shape='exponential',delay_ms=delay,reference_ns=.1,k=1.,weight=.5)
    tr=NS(started=torch.zeros(total,dtype=torch.bool),finalized=torch.zeros(total,dtype=torch.bool),
          first_contact_time_s=onset.float()*physics_dt,_substep_count=torch.zeros(total,dtype=torch.long),delivered=torch.full((total,),.1))
    env=NS(num_envs=total,device='cpu',physics_dt=physics_dt,step_dt=.02,cfg=NS(episode_length_s=5.),
           episode_length_buf=torch.zeros(total,dtype=torch.long),_hammer_first_strike=tr)
    count=torch.zeros(total,dtype=torch.long);at=torch.zeros_like(count)
    for step in range(1,251):
        tick=step*period;tr._substep_count.fill_(tick);tr.started=onset<=tick
        tr.finalized=tick-onset>=round(.05/physics_dt)-1;env.episode_length_buf.fill_(step)
        result=owner(env,torch.zeros(total,3),clip_steps=21,coefficient=100.)
        due=result['impulse_due'];count+=due;at[due]=tick
    expected=((onset+round(delay/1000/physics_dt)+period-1)//period)*period
    valid=expected<=total
    assert torch.equal(count,valid.long())
    assert torch.equal(at[valid],expected[valid])


@pytest.mark.parametrize("shape", ["exponential", "tanh"])
def test_direct_beta_matches_legacy_reward_and_payment_timing(shape):
    reference_ns = .13708606362342834
    beta = .6931471805599453
    common = dict(shape=shape, delay_ms=200, weight=.01)
    legacy = timed.TimedImpulseReward(4, "cpu", reference_ns=reference_ns, k=beta * reference_ns, **common)
    direct = timed.TimedImpulseReward(4, "cpu", beta=beta, **common)
    env = clock([.62, .62, .62, .60], [31, 31, 31, 30])
    env._hammer_first_strike.delivered = torch.tensor([0., .2, 1., 2.])
    kwargs = dict(clip_steps=21, coefficient=100.)
    error = torch.zeros(4, 3)
    expected = legacy(env, error, **kwargs)
    measured = direct(env, error, **kwargs)
    torch.testing.assert_close(measured["reward"], expected["reward"])
    assert measured["impulse_due"].tolist() == [True, True, True, False]
    if shape == "exponential":
        assert measured["impulse_reward"][2].item() == pytest.approx(.005)
    assert not direct(env, error, **kwargs)["impulse_due"].any()


def test_direct_beta_is_stored_without_reference_scale():
    config = timed.resolve_impulse_config(beta=.6931471805599453, delay_ms=200, weight=.01)
    assert config == dict(shape="exponential", delay_ms=200, weight=.01, beta=.6931471805599453)
    assert timed.resolve_impulse_config(saved_objective={"impulse_reward": config}) == config
    assert timed.resolve_impulse_config(saved_objective={}) is None


def test_checkpoint_keeps_legacy_impulse_metadata_with_equivalent_beta():
    config = dict(shape="exponential", delay_ms=200, weight=.01, k=.1, reference_ns=.2)
    objective = {"impulse_reward": config}
    assert timed.resolve_impulse_config(saved_objective=objective) == config
    assert timed.resolve_impulse_config(beta=.5, saved_objective=objective) == config
    with pytest.raises(ValueError, match="match"):
        timed.resolve_impulse_config(beta=.6, saved_objective=objective)


@pytest.mark.parametrize("overrides", [
    {"beta": 0.}, {"beta": -1.}, {"beta": float("inf")}, {"beta": float("nan")},
    {"beta": .5, "k": .1}, {"beta": .5, "reference_ns": .2}, {"beta": .5, "shape": "none"},
])
def test_invalid_or_ambiguous_beta_is_rejected(overrides):
    with pytest.raises(ValueError):
        timed.resolve_impulse_config(**overrides)
