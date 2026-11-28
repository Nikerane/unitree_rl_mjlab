"""CPU-only entry, checkpoint and shared evaluator wiring for opt-in 038."""
from contextlib import contextmanager
from copy import deepcopy
import importlib
import json
from pathlib import Path
from types import SimpleNamespace, MethodType

import pytest
import torch


def entry():
    return importlib.import_module('scripts.z1_exploration038')


def evaluator():
    return importlib.import_module('scripts.z1_event_critic036_eval')


@pytest.fixture(autouse=True)
def forbid_physics(monkeypatch):
    from mjlab.envs import ManagerBasedRlEnv
    def forbidden(*args, **kwargs):
        raise AssertionError('038 CPU wiring checks must not construct a simulator')
    monkeypatch.setattr(ManagerBasedRlEnv, '__init__', forbidden)


def test_twelve_cells_use_four_settings_and_identical_three_seed_clock():
    m = entry()
    for index in range(12):
        assert m.cell_for_index(index) == dict(
            index=index, payout='split',
            setting=('independent','dependent','gsde','fixed_nominal')[index//3],
            seed=(2026110201,2026110202,2026110203)[index%3], critic_mode='event',
            updates=500, worlds=1024, rollout_steps=24,
            early_fraction=.5, early_deadline_ms=50, reserve_deadline_ms=200)
    assert m.SAVE_INDICES == (0,24,49,99,249,499)
    for value in (True, -1, 12, 0., '0', None):
        with pytest.raises(ValueError):
            m.cell_for_index(value)


def test_shared_cli_dispatches_038_without_creating_an_environment(monkeypatch, tmp_path):
    m = evaluator()
    assert m._study_module('exploration038') is entry()
    calls = []
    monkeypatch.setattr(m, 'evaluate', lambda *a, **kw: calls.append((a,kw)) or 'evaluated')
    assert m.main(['--study','exploration038','--index','11','--checkpoint','/test/model_499.pt',
                   '--initial-state','/test/initial-state.json','--output',str(tmp_path/'eval'),
                   '--deadline-epoch','1234']) == 'evaluated'
    assert calls[-1][1] == dict(study='exploration038', deadline_epoch=1234., max_output_bytes=128*1024**2)
    check = importlib.import_module('scripts.z1_event_critic036_check')
    monkeypatch.setattr(check, 'run_check', lambda *a, **kw: calls.append((a,kw)) or 'checked')
    assert check.main(['--study','exploration038','--index','9','--output',str(tmp_path/'check')]) == 'checked'
    assert calls[-1] == ((9,tmp_path/'check'), {'study':'exploration038'})


def policy(index=0, label=99, *, technical=False):
    from src.tasks.hammer.config.z1.spline_exploration038_cfg import task_id
    from src.tasks.hammer.rl.exploration038_contract import identity
    cell = entry().cell_for_index(index)
    if technical:
        cell['updates'] = 1
    fixed = cell['setting'] == 'fixed_nominal'
    contract = dict(schema_version='impact_speed_v1', observation_widths={'actor':43,'critic':47},
        physics_dt_s=.00025, control_decimation=80, speed_bounds_mps=[1.,1.5], speed_mode='policy',
        action_dim=13, action_type=('joint_position_fixed_sampled_pd' if fixed else
            'joint_position_variable_impedance_sampled_pd'),
        controller_identity='sampled_pd500_v1' if fixed else 'sampled_vic500_v1',
        spline_exploration038=identity(cell['setting']))
    return dict(schema='z1_exploration038_technical_policy_v1' if technical else 'z1_exploration038_policy_v1',
        policy_id=('technical-' if technical else '') + f'cell-{index:02d}-model-{label}',
        training_cell=cell, checkpoint_label=label, completed_updates=label+1, common_step_counter=(label+1)*24,
        task=task_id(cell['setting']), checkpoint_path=f'/test/exploration038-{index}/train/model_{label}.pt',
        checkpoint_sha256='a'*64, initial_state_sha256='b'*64, impact_speed_contract=contract)


def test_038_admits_exact_new_identity_including_fixed_controller_and_rejects_old_markers():
    m = evaluator()
    for index in range(12):
        row = policy(index)
        assert m.validate_record(row, study='exploration038') is row
        with pytest.raises(ValueError):
            m.validate_record(row, study='reward037')
        for marker in ('spline_reward037','spline_reward_exploration032','spline_split_event036'):
            bad = deepcopy(row)
            bad['impact_speed_contract'][marker] = {}
            with pytest.raises(ValueError):
                m.validate_record(bad, study='exploration038')
        bad = deepcopy(row)
        bad['impact_speed_contract']['action_type'] = ('joint_position_variable_impedance_sampled_pd'
            if index >= 9 else 'joint_position_fixed_sampled_pd')
        with pytest.raises(ValueError):
            m.validate_record(bad, study='exploration038')
    technical = policy(9,0,technical=True)
    assert m.validate_record(technical, technical=True, study='exploration038') is technical
    with pytest.raises(ValueError):
        m.validate_record(technical, study='exploration038')


def test_build_config_changes_only_038_task_models_and_fourth_controller():
    from dataclasses import asdict
    from scripts import z1_reward_training037
    from tests.test_spline_speed_variants import config_value
    from src.tasks.hammer.config.z1.spline_exploration038_cfg import reward_env_cfg, task_id
    for index in (0,4,8,11):
        cell = entry().cell_for_index(index)
        task,cfg = entry().build_train_config(index)
        _,baseline = z1_reward_training037.build_train_config(index%3)
        expected = reward_env_cfg(play=False, setting=cell['setting'])
        expected.scene.num_envs = 1024
        expected.seed = cell['seed']
        assert task == task_id(cell['setting'])
        assert config_value(asdict(cfg.env)) == config_value(asdict(expected))
        for name in ('sampled_pd500','speed_bounds','speed_cost','speed_mode',
                     'qualification_checkpoint','enable_nan_guard'):
            assert getattr(cfg,name) == getattr(baseline,name)
        assert cfg.sampled_pd500_gain_mode == ('fixed' if index >= 9 else 'variable')
        assert cfg.agent.seed == cell['seed'] and cfg.agent.max_iterations == 500
        assert cfg.agent.actor.class_name.endswith(':ExplorationActor038')


def models(setting):
    from tensordict import TensorDict
    from src.tasks.hammer.rl.reward_exploration038 import ExplorationActor038
    from src.tasks.hammer.rl.spline_credit_critic import CreditEventCritic
    obs = TensorDict({'actor':torch.zeros(2,43),'critic':torch.zeros(2,47)}, batch_size=[2])
    groups = {'actor':['actor'],'critic':['critic']}
    actor = ExplorationActor038(obs,groups,'actor',13,hidden_dims=(256,128,64),
        distribution_cfg={'class_name':'src.tasks.hammer.rl.reward_exploration038:ExplorationGaussian038',
            'mode':'independent' if setting == 'fixed_nominal' else setting,
            'fixed_nominal':setting == 'fixed_nominal','feature_dim':64})
    critic = CreditEventCritic(obs,groups,'critic',1,hidden_dims=(256,128,64))
    return actor,critic


@pytest.mark.parametrize('index', [0,3,6,9])
def test_payload_strict_load_is_deterministic_and_reports_actual_statewise_noise(index):
    from tensordict import TensorDict
    from scripts.z1_credit_critic_training import tensor_state_digest
    row = policy(index)
    actor,critic = models(row['training_cell']['setting'])
    observations = torch.linspace(-1.,1.,172).reshape(4,43)
    observations[:,-1] = torch.tensor([0.,1.,0.,1.])
    obs = TensorDict({'actor':observations}, batch_size=[4])
    with torch.no_grad():
        if actor.distribution.mode == 'dependent':
            actor.std_head.weight[:,0] = .7
            actor.std_head.bias[:] = -.5
        if actor.distribution.mode == 'gsde':
            actor.distribution.sde_log_std.fill_(-2.)
        # This parameter is unused for dependent/gSDE position exploration.
        actor.distribution.std_param[:6] = .91
    payload = dict(iter=99,infos={'env_state':{'common_step_counter':2400},
        'impact_speed_contract':row['impact_speed_contract']},
        actor_state_dict=deepcopy(actor.state_dict()),critic_state_dict=deepcopy(critic.state_dict()))
    rng = torch.random.get_rng_state().clone()
    without_obs = evaluator().validate_payload(payload,row,study='exploration038')
    assert torch.equal(rng,torch.random.get_rng_state())
    assert 'effective_gaussian_std_after_clamp' not in without_obs
    if actor.distribution.mode != 'independent':
        assert without_obs['exploration_diagnostics']['status'] == 'REQUIRES_ACTOR_OBSERVATIONS'
    audit = evaluator().validate_payload(payload,row,study='exploration038',actor_observations=obs)
    assert torch.equal(rng,torch.random.get_rng_state())
    expected = actor.exploration_diagnostics(obs)
    assert audit['exploration_diagnostics']['statewise'] == expected
    assert audit['deterministic_actor_mean_sha256'] == tensor_state_digest({'mean':actor(obs)})
    assert evaluator().validate_payload(payload,row,study='exploration038',actor_observations=obs) == audit
    if actor.distribution.mode != 'independent':
        assert expected['position_std_mean'] != pytest.approx([.91]*6)
        assert expected['position_std_min'] != expected['position_std_max']
    bad = deepcopy(payload)
    bad['actor_state_dict']['distribution.sde_log_std' if index == 6 else 'unexpected'] = torch.ones(1)
    with pytest.raises(ValueError):
        evaluator().validate_payload(bad,row,study='exploration038')
    bad = deepcopy(payload)
    bad['actor_state_dict']['mlp.0.weight'] = bad['actor_state_dict']['mlp.0.weight'].double()
    with pytest.raises(ValueError):
        evaluator().validate_payload(bad,row,study='exploration038')


def _technical_checker_fixture038(monkeypatch,tmp_path,*,index=6,update_kind='both'):
    from tensordict import TensorDict
    from scripts import train
    from src.tasks.hammer.rl.runner import HammerOnPolicyRunner
    from src.tasks.hammer.rl import impact_speed_contract, reward_exploration038 as core
    row = policy(index,0,technical=True)
    actor,critic = models(row['training_cell']['setting'])
    obs = TensorDict({'actor':torch.zeros(1024,43),'critic':torch.zeros(1024,47)},batch_size=[1024])
    r = core.ExplorationRunner038.__new__(core.ExplorationRunner038)
    r.alg = core.ExplorationPPO038.__new__(core.ExplorationPPO038)
    r.alg.actor,r.alg.critic = actor,critic
    r.alg.optimizer = torch.optim.Adam([*actor.parameters(),*critic.parameters()],lr=.001)
    _,cfg = entry().build_train_config(index)
    r.alg.num_learning_epochs = cfg.agent.algorithm.num_learning_epochs
    r.alg.num_mini_batches = cfg.agent.algorithm.num_mini_batches
    if update_kind == 'undeclared_optimizer':
        r.alg.num_learning_epochs,r.alg.num_mini_batches = 1,1
    r.alg.normalization_primed = False
    r.alg.pending_normalization = []
    r.alg.initial_exploration = None
    r.alg.on_prime = None
    r.env = SimpleNamespace(unwrapped=SimpleNamespace(common_step_counter=0),clip_actions=1.)
    r.device = 'cpu'
    r.current_learning_iteration = 0
    r.logger = SimpleNamespace(log_dir=str(tmp_path/'check/train'))
    r.cfg = dict(seed=2026110201,resume=False,actor=dict(hidden_dims=[256,128,64],
        activation='elu',obs_normalization=True),critic=dict(hidden_dims=[256,128,64],
        activation='elu',obs_normalization=True))
    metadata = row['impact_speed_contract']
    monkeypatch.setattr(entry(),'_live_recipe',lambda *a: metadata)
    monkeypatch.setattr(impact_speed_contract,'build_impact_speed_metadata',lambda *a: metadata)
    payload = {}
    primes = []
    calibrate = actor.calibrate_exploration
    def tracked_calibrate(observations):
        primes.append(True)
        return calibrate(observations)
    monkeypatch.setattr(actor,'calibrate_exploration',tracked_calibrate)
    def technical_update(actual,n,init_at_random_ep_len=False):
        assert actual is r and n == 1
        with torch.inference_mode():
            r.alg.prime(obs)
        initial_path = tmp_path/'check/initial-state.json'
        assert initial_path.is_file() and r.env.unwrapped.common_step_counter == 0
        assert json.loads(initial_path.read_text())['cell']['updates'] == 1
        if update_kind in ('both','actor_only','critic_only','short_optimizer','stale_checkpoint','nonfinite','undeclared_optimizer'):
            selected = (actor,) if update_kind == 'actor_only' else ((critic,) if update_kind == 'critic_only' else (actor,critic))
            if update_kind == 'stale_checkpoint':
                stale = dict(actor_state_dict=deepcopy(actor.state_dict()),critic_state_dict=deepcopy(critic.state_dict()))
            count = 1 if update_kind == 'short_optimizer' else r.alg.num_learning_epochs*r.alg.num_mini_batches
            for _ in range(count):
                r.alg.optimizer.zero_grad()
                loss = sum(p.square().mean() for model in selected for p in model.parameters())
                loss.backward()
                r.alg.optimizer.step()
        elif update_kind in ('buffers_only','manual_edit'):
            with torch.no_grad():
                if update_kind == 'buffers_only':
                    actor.obs_normalizer.physical._mean.add_(.125)
                    critic.obs_normalizer.physical._mean.add_(.125)
                else:
                    next(actor.parameters()).add_(.125)
                    next(critic.parameters()).add_(.125)
        r.env.unwrapped.common_step_counter = 24
        payload.update(iter=0,infos={'impact_speed_contract':metadata,'env_state':{'common_step_counter':24}},
            actor_state_dict=deepcopy(actor.state_dict()),critic_state_dict=deepcopy(critic.state_dict()),
            optimizer_state_dict=deepcopy(r.alg.optimizer.state_dict()))
        if update_kind == 'stale_checkpoint':
            payload.update(stale)
        if update_kind == 'nonfinite':
            payload['optimizer_state_dict']['state'][0]['exp_avg'].fill_(float('inf'))
        (tmp_path/'check/train/model_0.pt').write_bytes(b'synthetic checkpoint; never deserialized')
    monkeypatch.setattr(HammerOnPolicyRunner,'learn',technical_update)
    def load(actual,path,*,load_cfg,strict):
        assert load_cfg == {'actor':True,'critic':True} and strict
        actor.load_state_dict(payload['actor_state_dict'],strict=True)
        critic.load_state_dict(payload['critic_state_dict'],strict=True)
        r.env.unwrapped.common_step_counter = 24
    r.load = MethodType(load,r)
    monkeypatch.setattr(torch,'load',lambda *a,**kw: payload)
    def trainer(task,cfg,output):
        assert cfg.agent.max_iterations == 1 and cfg.agent.save_interval == 1
        output.mkdir()
        r.learn(1)
    monkeypatch.setattr(train,'run_train',trainer)
    result = importlib.import_module('scripts.z1_event_critic036_check').run_check(index,tmp_path/'check',study='exploration038')
    return result,r,payload,primes


@pytest.mark.parametrize('index',[0,3,6,9])
def test_technical_checker_reuses_core_prime_once_and_reloads_learned_calibration(monkeypatch,tmp_path,index):
    result,r,payload,primes = _technical_checker_fixture038(monkeypatch,tmp_path,index=index)
    assert primes == [True]
    assert result['schema'] == 'z1_exploration038_technical_result_v1'
    assert result['loaded_model_components'] == ['actor','critic'] and result['study_trials'] == 0
    assert result['initial_hashes'] == r.initial_state_record['hashes']
    proof = result['optimizer_update_proof']
    assert proof['trainable_parameters_changed'] == {'actor':True,'critic':True}
    assert proof['expected_optimizer_steps'] == 20
    assert set(proof['live_optimizer_steps']) == {20}
    assert proof['saved_optimizer_steps'] == proof['live_optimizer_steps']
    if index == 6:
        assert torch.equal(r.alg.actor.distribution.sde_log_std,payload['actor_state_dict']['distribution.sde_log_std'])
    record = evaluator().record_for_checkpoint(index,tmp_path/'check/train/model_0.pt',
        tmp_path/'check/initial-state.json',technical=True,study='exploration038')
    assert evaluator().validate_payload(payload,record,technical=True,study='exploration038')['common_step_counter'] == 24


@pytest.mark.parametrize('update_kind',[
    'no_op','buffers_only','actor_only','critic_only','manual_edit',
    'short_optimizer','stale_checkpoint','nonfinite','undeclared_optimizer',
])
def test_technical_checker_rejects_false_optimizer_update_receipts(monkeypatch,tmp_path,update_kind):
    with pytest.raises(ValueError):
        _technical_checker_fixture038(monkeypatch,tmp_path,update_kind=update_kind)
    assert not (tmp_path/'check/technical-result.json').exists()


@pytest.mark.parametrize('technical',[False,True])
def test_038_checkpoint_receipt_requires_same_run_new_initial_seal_and_current_scope(tmp_path,technical):
    m = evaluator()
    label = 0 if technical else 499
    row = policy(9,label,technical=technical)
    initial = dict(schema='z1_exploration038_initial_v1',cell=row['training_cell'],
        phase='BEFORE_UPDATE_0_AND_FIRST_ROLLOUT',actual_counter=0,critic_width=47,
        model_initialization_seed=2026110201,collection_seed=2026110201,
        hashes={name:'c'*64 for name in ('actor','critic',*entry().COMMON_INITIAL_HASHES)},
        initial_observations=dict(actor_shape=[1024,43],critic_shape=[1024,47],
            actor_sha256='d'*64,critic_sha256='e'*64,critic_shared43_sha256='f'*64),
        initial_std=[.3]*12+[1.],exploration_diagnostics={'mode':'independent','fixed_nominal':True},
        initial_trainable_parameter_hashes={'actor':'a'*64,'critic':'b'*64},
        contract=row['impact_speed_contract'])
    initial_path = tmp_path/'initial-state.json'
    initial_path.write_text(json.dumps(initial))
    checkpoint = tmp_path/'train'/f'model_{label}.pt'
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b'CPU test evidence; not serialized tensors')
    receipt = dict(common_step_counter=(label+1)*24,checkpoint_sha256=m._sha(checkpoint))
    if technical:
        receipt.update(schema='z1_exploration038_technical_result_v1',status='PASS_UPDATE_SAVE_FULL_RELOAD_ONLY',
            cell=row['training_cell'],completed_updates=1,checkpoint_label=0,
            optimizer_update_proof=dict(schema='z1_exploration038_optimizer_update_proof_v1',
                initial_trainable_parameter_hashes=initial['initial_trainable_parameter_hashes'],
                post_trainable_parameter_hashes={'actor':'c'*64,'critic':'d'*64},
                saved_trainable_parameter_hashes={'actor':'c'*64,'critic':'d'*64},
                trainable_parameters_changed={'actor':True,'critic':True},
                expected_optimizer_steps=20,live_optimizer_steps=[20,20],saved_optimizer_steps=[20,20]))
        receipt_path = tmp_path/'technical-result.json'
    else:
        receipt['iteration'] = label
        receipt_path = tmp_path/f'checkpoint-{label}-live.json'
    receipt_path.write_text(json.dumps(receipt))
    def record(path=checkpoint):
        return m.record_for_checkpoint(9,path,initial_path,technical=technical,study='exploration038')
    assert record()['impact_speed_contract'] == initial['contract']
    other = tmp_path/'other/train'/checkpoint.name
    other.parent.mkdir(parents=True)
    other.write_bytes(checkpoint.read_bytes())
    with pytest.raises(ValueError,match='run'):
        record(other)
    for key,value in (('schema','z1_reward037_initial_v1'),('initial_std',[.1]*6+[.3]*6+[1.]),
                      ('exploration_diagnostics',{'mode':'gsde','fixed_nominal':True}),
                      ('initial_observations',dict(initial['initial_observations'],critic_sha256=None))):
        initial_path.write_text(json.dumps(dict(initial,**{key:value})))
        with pytest.raises(ValueError):
            record()
    initial_path.write_text(json.dumps(initial))
    bad_receipt = dict(receipt,checkpoint_sha256='0'*64)
    if technical:
        bad_receipt.update(schema='z1_reward037_technical_result_v1')
    receipt_path.write_text(json.dumps(bad_receipt))
    with pytest.raises(ValueError,match='receipt'):
        record()


def test_shared_adapter_binds_actual_038_actor_and_reports_its_loaded_state_without_sampling():
    m = evaluator()
    class Qualified:
        def bind(self,*args):
            self.bound = True
    class Legacy(Qualified):
        def bind(self,*args):
            raise AssertionError('historical pilot identity must not be used for038')
    pilot = SimpleNamespace(make_adapter_class=lambda base:Legacy)
    row = policy(3,499)
    actor,critic = models('dependent')
    values = torch.zeros(32,43)
    values[:,0] = torch.linspace(-1,1,32)
    with torch.no_grad():
        actor.std_head.weight[:,0] = .7
    env = SimpleNamespace(num_envs=32,device='cpu',common_step_counter=12000,obs_buf={'actor':values})
    runner = SimpleNamespace(alg=SimpleNamespace(actor=actor,critic=critic))
    adapter = m.make_adapter_class(Qualified,pilot,study='exploration038')()
    adapter.pilot_record = row
    state = deepcopy(actor.state_dict())
    rng = torch.random.get_rng_state().clone()
    adapter.bind(env,runner,row['impact_speed_contract'],row['impact_speed_contract'])
    assert adapter.bound and torch.equal(rng,torch.random.get_rng_state())
    assert adapter.loaded_actor_exploration_diagnostics['status'] == 'ACTUAL_LOADED_ACTOR_STATEWISE'
    stats = adapter.loaded_actor_exploration_diagnostics['statewise']
    assert stats['position_std_min'] != stats['position_std_max']
    assert all(torch.equal(state[key],value) for key,value in actor.state_dict().items())
    env.common_step_counter = 0
    with pytest.raises(ValueError,match='clock'):
        adapter.bind(env,runner,row['impact_speed_contract'],row['impact_speed_contract'])


def test_entry_delegates_one_policy_to_existing_trainer_and_gates(monkeypatch,tmp_path):
    from scripts import train
    m = entry()
    task,cfg = object(),object()
    monkeypatch.setattr(m,'build_train_config',lambda index:(task,cfg))
    entered = []
    @contextmanager
    def gate(index,output):
        assert index == 11 and output == tmp_path/'run'
        entered.append(True)
        yield
    monkeypatch.setattr(m,'initial_state_gate',gate)
    monkeypatch.setattr(m,'selected_checkpoint_saves',gate)
    calls = []
    monkeypatch.setattr(train,'run_train',lambda *args:calls.append(args))
    m.main(['--index','11','--output',str(tmp_path/'run')])
    assert entered == [True,True] and calls == [(task,cfg,tmp_path/'run/train')]
    with pytest.raises(FileExistsError):
        m.main(['--index','11','--output',str(tmp_path/'run')])


def test_038_retains_existing_six_checkpoint_filter_and_deduplicates_final_save(monkeypatch,tmp_path):
    from src.tasks.hammer.rl.runner import HammerOnPolicyRunner
    from src.tasks.hammer.rl.reward_exploration038 import ExplorationRunner038
    actor,critic = models('gsde')
    runner = ExplorationRunner038.__new__(ExplorationRunner038)
    runner.alg = SimpleNamespace(actor=actor,critic=critic)
    runner.env = SimpleNamespace(unwrapped=SimpleNamespace(common_step_counter=2400))
    runner.current_learning_iteration = 99
    output = tmp_path/'run'
    (output/'train').mkdir(parents=True)
    metadata = policy(6)['impact_speed_contract']
    def recipe(actual,cell):
        assert actual is runner and cell == entry().cell_for_index(6)
        return metadata
    monkeypatch.setattr(entry(),'_live_recipe',recipe)
    calls = []
    def save(actual,path,infos=None):
        assert actual is runner and infos['impact_speed_contract'] == metadata
        calls.append(Path(path).name)
        Path(path).write_bytes(b'unmodified synthetic checkpoint')
    monkeypatch.setattr(HammerOnPolicyRunner,'save',save)
    with entry().selected_checkpoint_saves(6,output) as evidence:
        runner.save(str(output/'train/model_100.pt'))
        assert not (output/'train/model_100.pt').exists()
        runner.save(str(output/'train/model_99.pt'))
        runner.current_learning_iteration = 499
        runner.env.unwrapped.common_step_counter = 12000
        runner.save(str(output/'train/model_499.pt'))
        runner.save(str(output/'train/model_499.pt'))
    assert calls == ['model_99.pt','model_499.pt']
    assert [item['iteration'] for item in evidence] == [99,499,499]
    assert json.loads((output/'checkpoint-499-final-save-deduplicated.json').read_text())['deduplicated_final_save']
