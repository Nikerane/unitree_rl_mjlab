from types import SimpleNamespace
import numpy as np
import pytest
import torch

from scripts.z1_safety_diagnostics import (PairedGaussianNoise, DiagnosticHorizon,
    check_tail_ledger, contact_masks, diagnostic_identity)
from src.tasks.hammer.mdp.spline_horizon import horizon_window_complete


def test_private_paired_noise_scales_only_positions_and_does_not_consume_global_rng():
    mean = torch.full((32, 13), .9)
    std = torch.arange(1, 14).float().expand(32, -1) / 20
    mask = torch.ones_like(mean)
    mask[:, 12] = 0
    before = torch.random.get_rng_state().clone()
    full = PairedGaussianNoise('full', 2026111701)
    half = PairedGaussianNoise('half_position', 2026111701)
    for _ in range(3):
        a, av = full.sample(mean, std, mask, 1.)
        b, bv = half.sample(mean, std, mask, 1.)
        assert torch.equal(av['z'], bv['z'])
        assert torch.equal(av['effective_std'][:, 6:], bv['effective_std'][:, 6:])
        assert torch.equal(av['effective_std'][:, :6] / 2, bv['effective_std'][:, :6])
        assert torch.equal(a[:, 6:], b[:, 6:])
        assert torch.equal(av['wrapper_clipped'], a.clamp(-1, 1))
        expected = (torch.distributions.Normal(mean, std).log_prob(a) * mask).sum(-1)
        assert torch.equal(av['original_raw_log_density'], expected)
    assert torch.equal(before, torch.random.get_rng_state())


def test_mean_does_not_draw_or_modify_std():
    sampler = PairedGaussianNoise('mean', 4)
    before = sampler.generator.get_state().clone()
    mean, std = torch.zeros(32, 13), torch.ones(32, 13)
    raw, values = sampler.sample(mean, std, torch.ones_like(mean), 1.)
    assert torch.equal(raw, mean)
    assert torch.equal(values['effective_std'], std)
    assert torch.equal(before, sampler.generator.get_state())


def fake_env():
    tracker = SimpleNamespace(first_contact_time_s=torch.tensor([.1, .1]),
        _substep_count=torch.tensor([1200, 2399]), started=torch.tensor([True, True]))
    term = SimpleNamespace(func=horizon_window_complete, params={'window_s': .2}, time_out=False)
    latches = []
    env = SimpleNamespace(physics_dt=.00025, step_dt=.02, cfg=SimpleNamespace(episode_length_s=5.),
        _hammer_first_strike=tracker, termination_manager=SimpleNamespace(_term_names=['nail_driven'], _term_cfgs=[term]),
        _strike_evaluation=SimpleNamespace(success_termination=lambda v:latches.append(v.clone())))
    from src.tasks.hammer.config.z1.spline_exploration038_cfg import ExplorationDepthObserver038
    from src.tasks.hammer.mdp.depth_credit031 import DepthCreditLedger031
    from src.tasks.hammer.mdp.depth_reward031 import depth_progress_reward031,depth_completion_reward031
    owner=ExplorationDepthObserver038.__new__(ExplorationDepthObserver038)
    owner._env=env;owner.ledger=DepthCreditLedger031(2,'cpu',progress_enabled=True,completion_enabled=True)
    env._z1_depth_credit031=owner;env.num_envs=2;env.reset_buf=torch.zeros(2,dtype=torch.bool)
    env.cfg.rewards={name:SimpleNamespace(weight=0.,func=func) for name,func in
        [('native_depth_progress031',depth_progress_reward031),('native_depth_completion031',depth_completion_reward031)]}
    env.reward_manager=SimpleNamespace(get_term_cfg=lambda name:env.cfg.rewards[name])
    return env, term, latches


def test_explicit_500_horizon_restores_original_and_preserves_original_latch():
    env, term, latches = fake_env()
    with pytest.raises(RuntimeError, match='fixture'):
        with DiagnosticHorizon(env, 'recovery500_mean_v1'):
            assert term.params == {'window_s': .2}
            assert term.func(env, **term.params).tolist() == [False, False]
            env._hammer_first_strike._substep_count[1] = 2400
            assert term.func(env, **term.params).tolist() == [False, True]
            assert latches[-1].tolist() == [True, True]
            raise RuntimeError('fixture')
    assert term.func is horizon_window_complete
    assert 'collect' not in env._z1_depth_credit031.ledger.__dict__


def test_diagnostic_does_not_relax_old_horizon_or_accept_changed_profile():
    env, term, _ = fake_env()
    with pytest.raises(ValueError):
        horizon_window_complete(env, .5)
    term.params = {'window_s': .5}
    with pytest.raises(ValueError, match='original'):
        with DiagnosticHorizon(env, 'recovery500_mean_v1'):
            pass


def test_native_protocol_retains_200_predicate():
    env, term, _ = fake_env()
    with DiagnosticHorizon(env, 'exploration200_paired_v1'):
        assert 'collect' not in env._z1_depth_credit031.ledger.__dict__
        assert term.func(env, **term.params).tolist() == [True, True]
    assert term.func is horizon_window_complete


def test_tail_ledger_allows_due_reserve_but_rejects_new_future_budget():
    seen = torch.tensor([False, True])
    values = {name: torch.zeros(2) for name in ('earned','early_paid','reserve_paid','discarded','unpaid','raw_impulse_payout')}
    values['reserve_paid'][0] = 2.
    check_tail_ledger(seen, values, torch.tensor([True, True]))
    values['earned'][1] = .01
    with pytest.raises(ValueError, match='tail'):
        check_tail_ledger(seen, values, torch.tensor([True, True]))


def test_contact_masks_use_current_active_constraint_pairs_only():
    pairs = [(0, 2, 3, 3), (1, 1, 3, 3)]
    names = {1:'terrain', 2:'nail_head', 3:'robot/hammer_head_0'}
    masks = contact_masks(pairs, names, 3)
    assert masks['ground_contact'].tolist() == [False, True, False]
    assert masks['any_constraint_contact'].tolist() == [True, True, False]


def test_protocol_identity_limits_cells_and_seed_scope():
    assert diagnostic_identity('S04', 0, 'mean')['horizon_s'] == .5
    assert diagnostic_identity('S05', 2, 'half_position')['action_noise_seed'] == 2026111703
    with pytest.raises(ValueError): diagnostic_identity('S04', 0, 'full')
    with pytest.raises(ValueError): diagnostic_identity('S05', 3, 'full')


def test_phase_count_keeps_gaps_and_late_contact_marks500_unknown():
    from scripts.z1_safety_diagnostics_metrics import threshold_stats, trace_summary
    values = np.ones((4,6))*2
    stats = threshold_stats(values,np.array([1,0,1,0],bool),np.ones(6),.00025)
    assert stats['events_per_joint'] == [2]*6
    n, onset = 20000, 18599
    started = np.arange(n)>=onset
    trace = dict(tick=np.arange(1,n+1),started=started,contact=started,
        qvel=np.zeros((n,6)),load=np.zeros((n,6)),force_world=np.ones((n,3)),
        axis=np.tile([0,0,1.],(n,1)),ground_contact=np.zeros(n,bool),
        other_constraint_contact=np.zeros(n,bool),head=np.zeros((n,3)),
        raw_depth=np.zeros(n),nearest_path_error=np.zeros(n),apex_distance=np.ones(n),
        committed_progress=np.zeros(n))
    summary = trace_summary(trace,dt=.00025,horizon_s=.5,velocity_cap=3.,load_caps=[1.]*6,native_boundary_tick=19440)
    assert summary['original_200ms_window_complete']
    assert not summary['requested_window_complete']
    assert summary['windows']['500ms']['observed_samples'] == 1401
    assert summary['windows']['500ms']['axial_impulse_ns'] is None
    assert summary['requested_safety_status'] == 'UNKNOWN_INCOMPLETE_REQUESTED_WINDOW'


def test_recorder_reset_keyword_tracks_only_first_episodes():
    from scripts.z1_safety_diagnostics import make_recorder
    class Base:
        def __init__(self,cfg,env): pass
        def reset(self,env_ids): pass
    called=[]
    state=dict(observer=SimpleNamespace(reset=lambda ids:called.append(ids)),finished=None)
    recorder=make_recorder(Base,state,None)(None,None)
    recorder.reset(env_ids=torch.tensor([0]))
    state['finished']=torch.zeros(32,dtype=torch.bool)
    recorder.reset(env_ids=torch.tensor([1,3]))
    assert state['finished'].nonzero().flatten().tolist()==[1,3]
    assert len(called)==2


def test_runner_uses_original_independent_gaussian_and_restores_factory_on_error():
    from scripts.z1_safety_diagnostics import diagnostic_runner, tensor_state_digest
    from src.tasks.hammer.rl.reward_exploration038 import ExplorationGaussian038
    class Actor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.distribution=ExplorationGaussian038(13,mode='independent',feature_dim=4)
        def forward(self,obs):
            self.distribution.activity_mask=torch.ones(32,13)
            self.distribution.activity_mask[:,12]=0
            return obs['actor']
    actor=Actor()
    class Runner:
        def get_inference_policy(self,device=None): return actor.eval()
    original=lambda *a,**kw:Runner
    registry=SimpleNamespace(load_runner_cls=original)
    state=dict(context={'exact':True},finished=torch.zeros(32,dtype=torch.bool),clip_actions=1.,
        env=SimpleNamespace(_hammer_first_strike=SimpleNamespace(_substep_count=torch.zeros(32,dtype=torch.long))),action_samples=[])
    with pytest.raises(RuntimeError,match='fixture'):
        with diagnostic_runner(registry,state,diagnostic_identity('S05',0,'full')):
            policy=registry.load_runner_cls('task')().get_inference_policy()
            before=tensor_state_digest(actor)
            rng=torch.random.get_rng_state().clone()
            policy({'actor':torch.zeros(32,13)})
            assert torch.equal(rng,torch.random.get_rng_state())
            assert tensor_state_digest(actor)==before
            assert len(state['action_samples'])==1
            raise RuntimeError('fixture')
    assert registry.load_runner_cls is original
    actor.distribution.mode='dependent'
    with diagnostic_runner(registry,state,diagnostic_identity('S05',0,'full')):
        with pytest.raises(ValueError,match='Gaussian'):
            registry.load_runner_cls('task')().get_inference_policy()


@pytest.mark.parametrize('corruption',['z','both_effective_scales'])
def test_pair_audit_rejects_wrong_noise_despite_matching_receipts(tmp_path,corruption):
    from scripts.z1_safety_diagnostics_metrics import audit_pair
    from scripts.z1_nail_load_replay import digest
    import json
    dirs=[tmp_path/'full',tmp_path/'half']
    for mode,path in zip(('full','half_position'),dirs):
        path.mkdir()
        sampler=PairedGaussianNoise(mode,2026111701)
        _,sample=sampler.sample(torch.zeros(32,13),torch.ones(32,13),torch.ones(32,13),1.)
        sample['global_policy_step']=torch.zeros(32,dtype=torch.long)
        np.savez(path/'action-evidence.npz',**{k:v.detach().numpy()[None] for k,v in sample.items()})
        receipt=dict(identity=diagnostic_identity('S05',0,mode),input_sha256={'checkpoint':'same','bank':'same'},
            actor_state_sha256='same',action_evidence_sha256=digest(path/'action-evidence.npz'))
        (path/'complete.json').write_text(json.dumps(receipt))
    assert audit_pair(*dirs)['status']=='PASS'
    for directory in (dirs if corruption=='both_effective_scales' else [dirs[1]]):
        path=directory/'action-evidence.npz'
        with np.load(path) as saved: values={k:saved[k] for k in saved.files}
        if corruption=='z': values['z'][0,0,0]+=1
        else:
            values['effective_std']*=2
            values['additive_noise']=values['effective_std']*values['z']
            values['raw_action']=values['mean']+values['additive_noise']
            values['wrapper_clipped']=np.clip(values['raw_action'],-1,1)
        np.savez(path,**values)
        receipt=json.loads((directory/'complete.json').read_text())
        receipt['action_evidence_sha256']=digest(path)
        (directory/'complete.json').write_text(json.dumps(receipt))
    with pytest.raises(ValueError,match='paired'):audit_pair(*dirs)


def test_prefix_sample_count_includes_terminal_tick_but_excludes_reset():
    from scripts.z1_safety_diagnostics_metrics import prefix_sample_count
    assert prefix_sample_count(np.arange(1,10),3)==3
    assert prefix_sample_count(np.arange(1,10),9)==9
    assert prefix_sample_count(np.arange(1,10),None)==9
    with pytest.raises(ValueError):prefix_sample_count(np.array([1,2,0]),2)


def test_physical_first50_window_is_distinct_from_accepted_window():
    from scripts.z1_safety_diagnostics_metrics import trace_summary
    n=1000
    physical=np.arange(n)>=10
    trace=dict(tick=np.arange(1,n+1),started=np.arange(n)>=20,contact=physical,
        qvel=np.zeros((n,6)),load=np.zeros((n,6)),force_world=np.zeros((n,3)),
        axis=np.tile([0,0,1.],(n,1)),ground_contact=np.zeros(n,bool),
        other_constraint_contact=np.zeros(n,bool),head=np.zeros((n,3)),raw_depth=np.zeros(n),
        nearest_path_error=np.zeros(n),apex_distance=np.ones(n),committed_progress=np.zeros(n))
    trace['force_world'][10:20,2]=100.
    result=trace_summary(trace,dt=.00025,horizon_s=.2,velocity_cap=3.,load_caps=np.ones(6),native_boundary_tick=880)
    assert result['physical_windows']['50ms']['complete']
    assert result['physical_windows']['50ms']['axial_impulse_ns']==pytest.approx(.25)
    assert result['windows']['50ms']['axial_impulse_ns']==0.
    assert result['physical_to_accepted_delay_s']==pytest.approx(.0025)


def test_recovery_zero_weight_depth_ledger_waits_for_actual500_reset_and_restores():
    env,term,_=fake_env()
    ledger=env._z1_depth_credit031.ledger
    ledger.observe(torch.tensor([.031,.031]))
    # Reproduce the actual failure before installing the diagnostic context.
    with pytest.raises(ValueError,match='horizon_complete requires native_reset'):
        ledger.collect(horizon_complete=torch.ones(2,dtype=torch.bool),native_reset=env.reset_buf)
    assert 'collect' not in ledger.__dict__
    with DiagnosticHorizon(env,'recovery500_mean_v1'):
        snap=ledger.collect(horizon_complete=torch.ones(2,dtype=torch.bool),native_reset=env.reset_buf)
        assert snap['horizon_complete'].tolist()==[False,False]
        assert snap['completion_paid'].tolist()==[0.,0.]
        ledger.observe(torch.tensor([.031,.031]))
        env._hammer_first_strike._substep_count[1]=2400
        env.reset_buf[1]=True
        snap=ledger.collect(horizon_complete=torch.ones(2,dtype=torch.bool),native_reset=env.reset_buf)
        assert snap['horizon_complete'].tolist()==[False,True]
        assert snap['completion_paid'].tolist()==[0.,1.]
    assert 'collect' not in ledger.__dict__
    ledger.observe(torch.tensor([.031,.031]))
    with pytest.raises(ValueError,match='horizon_complete requires native_reset'):
        ledger.collect(horizon_complete=torch.ones(2,dtype=torch.bool),native_reset=env.reset_buf)


def test_recovery_depth_adapter_rejects_nonzero_reward_and_wrong_original_mask():
    env,term,_=fake_env()
    env.cfg.rewards['native_depth_completion031'].weight=1.
    with pytest.raises(ValueError,match='zero-weight'):
        with DiagnosticHorizon(env,'recovery500_mean_v1'):pass
    assert term.func is horizon_window_complete
    env.cfg.rewards['native_depth_completion031'].weight=0.
    with DiagnosticHorizon(env,'recovery500_mean_v1'):
        with pytest.raises(ValueError,match='original200'):
            env._z1_depth_credit031.ledger.collect(horizon_complete=torch.zeros(2,dtype=torch.bool),native_reset=env.reset_buf)
    assert 'collect' not in env._z1_depth_credit031.ledger.__dict__
