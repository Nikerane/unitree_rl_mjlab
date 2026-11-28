"""Pure contract tests; only the import-isolation check starts a stdlib child."""
import ast
import copy
import importlib
import json
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch

# Direct file execution needs the repository import root, just as unittest -m does.
if __package__ in (None,''):sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

PKG='scripts.z1_timing_noise020'

class AdmissionTests(unittest.TestCase):
    def module(self):
        try: return importlib.import_module(PKG+'.admission')
        except ModuleNotFoundError: self.fail('finite thirty-policy admission is not implemented')
    def test_exact_thirty_cells_nine_slots_and_reference_pairs(self):
        a=self.module(); cells=a.expected_cells()
        self.assertEqual(len(cells),30)
        self.assertEqual([sum(c['slot']==s for c in cells) for s in range(9)],[4]*6+[2]*3)
        self.assertEqual([c['index'] for c in cells],list(range(30)))
        for c in cells:
            self.assertEqual(c['training_cell']['updates'],500)
            self.assertEqual(c['training_cell']['seed'],2026103101+c['slot']%3)
        self.assertEqual([a.reference_index(c) for c in cells[24:]],[0,1,4,5,8,9])
        self.assertEqual(cells[12]['training_cell']['credit_deadline_ms'],100)
        self.assertEqual(cells[14]['training_cell']['critic_mode'],'event')
        self.assertEqual(cells[24]['training_cell']['early_fraction'],.5)
    def test_aggregate_reservation_and_consumed_bytes(self):
        a=self.module()
        self.assertEqual(a.LIMITS['total_bytes'],7936*a.MIB)
        self.assertLessEqual(30*(a.LIMITS['output_bytes']+a.LIMITS['private_bytes'])+sum(a.LIMITS[k] for k in ('control_bytes','qualification_bytes','reserve_bytes')),a.LIMITS['total_bytes'])
        self.assertEqual(a.required_free(2*1024**3),6912*a.MIB)
        with self.assertRaises(ValueError):a.required_free(9*1024**3)
    def test_root_authority_binding_expiry_and_maximum_lifetime(self):
        a=self.module(); release={'x':1}; now=100
        approval=dict(schema='z1_thirty_training_approval020',owner='root',scope='training30_500',manifest_sha256=a.digest(release),issued_epoch=90,expires_epoch=110)
        a.validate_approval(release,approval,now)
        for key,value in [('owner','worker'),('scope','qualification'),('expires_epoch',99),('issued_epoch',101),('manifest_sha256','0'*64),('expires_epoch',300000)]:
            bad=dict(approval);bad[key]=value
            with self.assertRaises(ValueError):a.validate_approval(release,bad,now)
    def test_inventory_detects_hash_drift_and_symlinks(self):
        a=self.module()
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp).resolve()/'source.py';p.write_text('original')
            refs={'file':dict(path=str(p),sha256=a.sha_file(p),size=8)}
            a.verify_inventory(refs);p.write_text('tampered')
            with self.assertRaises(ValueError):a.verify_inventory(refs)
            link=Path(temp).resolve()/'link';link.symlink_to(p)
            with self.assertRaises(ValueError):a.regular_path(link)
    def test_process_definitions_are_byte_identical(self):
        self.module(); base=Path(__file__).parents[1]/'scripts'
        old=(base/'z1_startup_diagnostic016/worker.py').read_text();new=(base/'z1_timing_noise020/processes.py').read_text()
        def defs(text):return {n.name:ast.get_source_segment(text,n) for n in ast.parse(text).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
        for name in ('process_identity','_LinuxProcesses','OwnedTree','_Child','_Runner','_cleanup','tree_bytes'):
            self.assertEqual(defs(old)[name],defs(new)[name])
    def test_exact_child_flags_and_closed_adapter_routes(self):
        a=self.module();w=importlib.import_module(PKG+'.worker')
        cmd=w.case_command({'source_root':'/frozen'},'/intent','abc')
        self.assertEqual(cmd,[a.PYTHON,'-B','-I','-S','/frozen/scripts/z1_timing_noise020/__main__.py','--intent','/intent','--intent-sha','abc'])
        with self.assertRaises(ValueError):w.adapter_module('arbitrary.module')


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        from scripts.z1_timing_noise020 import admission as a,worker as w
        self.a,self.w=a,w
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name).resolve()/'campaign';self.root.mkdir()
        p=patch.object(a,'ROOT',str(self.root));p.start();self.addCleanup(p.stop)
        self.metadata=json.loads((Path(__file__).parent/'fixtures/timing_noise_base_metadata020.json').read_text())
        self.sources=dict(self.metadata['manifest']['source_files'])
        for n in ('__init__.py','admission.py','processes.py','worker.py','artifacts.py','compiler.py','__main__.py','long_credit_trace.py','training.sbatch','qualification.sbatch','split_contract.py'):
            self.sources['scripts/z1_timing_noise020/'+n]='1'*64
        for name in a.FAMILIES.values():self.sources[name.replace('.','/')+'.py']='1'*64
        self.assets={str(self.root/Path(p).relative_to(a.BASE_ROOT)):h for p,h in self.metadata['manifest']['asset_files'].items()}
        self.recipe=dict(path=str(self.root/'recipe.json'),size=1,sha256='2'*64)
        self.equivalence=dict(path=str(self.root/'equivalence.json'),size=1,sha256='3'*64)
        self.release=a.build_proposal(self.metadata,self.sources,self.assets,self.recipe,self.equivalence)
        self.approval=dict(schema='z1_thirty_training_approval020',owner='root',scope='training30_500',manifest_sha256=a.digest(self.release),issued_epoch=100,expires_epoch=200000)
    def test_release_rejects_any_base_drift_except_named_contract(self):
        self.assertTrue(self.a.validate_release(self.release,110,self.approval).authorized)
        sources=dict(self.sources);sources['src/tasks/hammer/rl/runner.py']='9'*64
        with self.assertRaises(ValueError):self.a.build_proposal(self.metadata,sources,self.assets,self.recipe,self.equivalence)
        sources=dict(self.sources);sources['src/tasks/hammer/rl/impact_speed_contract.py']='9'*64
        release=self.a.build_proposal(self.metadata,sources,self.assets,self.recipe,self.equivalence)
        self.assertEqual(release['base_overlay'],{'src/tasks/hammer/rl/impact_speed_contract.py':'9'*64})
    def test_no_authority_or_missing_split_evidence_cannot_launch(self):
        proposal=self.a.build_proposal(self.metadata,self.sources,self.assets,self.recipe)
        with self.assertRaises(ValueError):self.a.validate_release(proposal,110,dict(self.approval,manifest_sha256=self.a.digest(proposal)))
        result,runner=self.run_supervisor(approval=None)
        self.assertEqual(runner.starts,0)
        self.assertEqual(result['status'],'ADMISSION_REFUSED_NO_CLAIM')
        self.assertFalse((self.root/'claims/slot-0.json').exists())
        self.assertFalse((self.root/'slots/slot-0').exists())
    def test_aggregate_quota_counts_siblings_source_and_external_preparation_once(self):
        prep=self.root.parent/'prep';prep.mkdir();(prep/'archive').write_bytes(b'a'*17)
        source=self.root/'source';source.mkdir();(source/'source.py').write_bytes(b'a'*19)
        out=Path(self.release['cells'][4]['output']);out.mkdir(parents=True);(out/'stdout.log').write_bytes(b'a'*23)
        with patch.object(self.w,'PREPARATION',str(prep)):
            self.assertEqual(self.w.budget(self.release,lambda:self.a.required_free(59)),59)
            with self.assertRaises(ValueError):self.w.budget(self.release,lambda:self.a.required_free(59)-1)
    def test_private_cache_freshness_is_at_creation_not_after_imports(self):
        private=self.root/'private-cache';env=self.w.private_environment(private,{})
        (private/'cache'/'compiled').write_text('legitimate freshly compiled cache')
        self.w.verify_private(private,env)
        with self.assertRaises(ValueError):self.w.private_environment(private,{})
        env['TMPDIR']='/foreign'
        with self.assertRaises(ValueError):self.w.verify_private(private,env)
    def run_supervisor(self,*,approval='default',timeout=False,preflight_fault=None,qualification=False):
        from contextlib import ExitStack
        a,w=self.a,self.w
        class Child:
            stopped=False
            def poll(self):return None if timeout else 7
            def terminate_group(self):self.stopped=True
            def kill_group(self):self.stopped=True
            def wait(self,timeout=None):return 7
            def group_alive(self):return False
            def close_ownership(self):pass
        class Runner:
            starts=0
            child=Child()
            def start(self,*args):self.starts+=1;return self.child
        runner=Runner();ticks=[0]
        def clock():
            ticks[0]+=4000 if timeout and runner.starts else 0
            return ticks[0]
        original=Path.read_bytes
        def read(path):return b'\0'.join(x.encode() for x in [a.PYTHON,'-B','-I','-S','parent.py'])+b'\0' if str(path)=='/proc/self/cmdline' else original(path)
        with ExitStack() as stack:
            for target,name,value in [(a,'verify_inventory',lambda _:True),(a,'verify_source_closure',lambda _:True),(a,'validate_allocation',lambda **_:True),(w,'budget',lambda *_:0),(w,'qualification_proof',lambda _:True)]:stack.enter_context(patch.object(target,name,value))
            def refused(*args,**kwargs):raise ValueError('fixture '+str(preflight_fault))
            if preflight_fault:
                target,name=(a,'validate_release') if preflight_fault=='invalidrelease' else (w,{'missingQ':'qualification_proof','missingA':'predecessor_proof','lowquota':'budget'}[preflight_fault])
                stack.enter_context(patch.object(target,name,refused))
            if qualification:stack.enter_context(patch.object(w,'read_recipe',return_value={'gates':[]}))
            stack.enter_context(patch.object(Path,'read_bytes',read))
            for name,value in [('getitimer',lambda *_:(0.,0.)),('setitimer',lambda *_:None),('signal',lambda *_:None),('pthread_sigmask',lambda *_:set())]:stack.enter_context(patch.object(w.signal,name,value))
            result=w._supervise(self.release,self.approval if approval=='default' else approval,slot=None if qualification else 0,now=110,quota_free=lambda:10**12,
                allocation=dict(facts={'environ':{}},identity={'slurm_job_id':'123'}),runner=runner,clock=clock,poll_interval=0,parent_identity={'pid':123,'startticks':'4'})
        return result,runner
    def test_failed_child_is_cleaned_and_never_retried_or_followed(self):
        result,runner=self.run_supervisor()
        self.assertEqual(result['status'],'FAILED_NO_RETRY');self.assertEqual(runner.starts,1)
        self.assertTrue(runner.child.stopped);self.assertEqual(result['completed'],[])
        self.assertFalse(Path(self.release['cells'][1]['output']).exists())
        refused,again=self.run_supervisor()
        self.assertEqual(refused['status'],'ADMISSION_REFUSED_NO_CLAIM');self.assertEqual(again.starts,0)
    def test_timeout_cleans_owned_child_and_stops_slot(self):
        result,runner=self.run_supervisor(timeout=True)
        self.assertIn('timeout',result['error']);self.assertEqual(runner.starts,1);self.assertTrue(runner.child.stopped)
    def test_child_binding_requires_exact_parent_flags_startticks_and_allocation(self):
        a,w=self.a,self.w;case=self.release['cells'][0];(self.root/'claims').mkdir()
        parent={'pid':45,'startticks':'6'};command=[a.PYTHON,'-B','-I','-S','parent.py']
        intent=dict(schema='z1_thirty_intent020',release=self.release,approval=self.approval,slot=0,case=case,output=case['output'],private=case['private'],parent=parent,parent_command=command,allocation={'slurm_job_id':'123','gpu_uuid':'one'})
        child=w.case_command(self.release,self.root/'intents/cell-00.json',a.digest(intent))
        a.claim_once(self.root/'claims/cell-00.json',dict(intent_sha256=a.digest(intent),command=child,parent=parent))
        values=dict(actual_parent=parent,actual_parent_command=command,actual_argv=child[4:],identity=intent['allocation'])
        self.assertEqual(w.verify_child_binding(intent,**values),'cell-00')
        for key,bad in [('actual_parent',dict(parent,startticks='7')),('actual_parent_command',[a.PYTHON,'-B','-I','parent.py']),('actual_argv',child[3:]),('identity',{'slurm_job_id':'999','gpu_uuid':'one'})]:
            with self.assertRaises(ValueError):w.verify_child_binding(intent,**(values|{key:bad}))

class ArtifactTests(unittest.TestCase):
    def test_population_500_clock_and_expanded_episode_count_bounds(self):
        from scripts.z1_timing_noise020 import artifacts as r
        counts={key:0 for key in r._EPISODE_KEYS};counts.update(all_episode_starts=3001024,native_no_contact_episodes=3000000)
        r._episode_counts(counts)
        with self.assertRaises(ValueError):r.validate_population([{}]*101,threshold=1.)
    def test_sealer_refuses_100_rows_extra_checkpoint_and_499_clock_or_hash_drift(self):
        from scripts.z1_timing_noise020 import admission as a,artifacts as r
        with tempfile.TemporaryDirectory() as temp,patch.object(a,'ROOT',str(Path(temp).resolve())):
            release=dict(cells=a.expected_cells(),limits=a.LIMITS);cell=release['cells'][0];output=Path(cell['output']);train=output/'train';train.mkdir(parents=True)
            marker=r.expected_pilot_identity('vic_baseline',credit_deadline_ms=50,critic_mode='current');sha='1'*64
            initial=dict(cell=cell['training_cell'],actual_counter=0,phase='BEFORE_UPDATE_0_AND_FIRST_ROLLOUT',contract=dict(spline_exploration_pilot=marker,safety={'cat_soft':{'limit':1.}}),initial_std=[.3]*12+[1.],hashes={key:sha for key in (*r.COMMON_INITIAL_HASHES,'actor','critic')},initial_observations=dict(actor_sha256=sha,critic_shared43_sha256=sha,actor_shape=[1024,43],critic_shape=[1024,43]))
            def put(path,v):path.write_bytes(a.canonical(v))
            put(output/'initial-state.json',initial)
            for label in (0,24,49,99,249,499):
                p=train/f'model_{label}.pt';p.write_bytes(b'opaque checkpoint never deserialized')
                put(output/f'checkpoint-{label}-live.json',dict(iteration=label,common_step_counter=(label+1)*24,checkpoint_sha256=a.sha_file(p),hashes={'actor':sha,'critic':sha}))
            (output/'training-trace.jsonl').write_text('{}\n'*100)
            with self.assertRaisesRegex(ValueError,'500'):r.seal_cell(release,0)
            live=output/'checkpoint-499-live.json';original=live.read_bytes();v=json.loads(original)
            for key,value in [('common_step_counter',2400),('checkpoint_sha256','2'*64)]:
                put(live,v|{key:value})
                with self.assertRaisesRegex(ValueError,'clock/hash'):r.seal_cell(release,0)
            live.write_bytes(original);(train/'model_extra.pt').write_text('extra')
            with self.assertRaisesRegex(ValueError,'six'):r.seal_cell(release,0)
            (train/'model_extra.pt').unlink()
            with (output/'training-trace.jsonl').open('wb') as stream:
                for update in range(500):stream.write(a.canonical(trace_row(update))+b'\n')
            with (output/'velocity-population.jsonl').open('wb') as stream:
                for row in population_fixture():stream.write(a.canonical(row)+b'\n')
            put(output/'gpu-runtime.json',dict(logical_device=0,gpu_uuid='GPU-fixture'))
            from scripts.z1_timing_noise020 import compiler
            from types import SimpleNamespace
            release['compiler_policy']=compiler.policy()
            with self.assertRaises(FileNotFoundError):r.seal_cell(release,0)
            config_path=next(p for p in compiler.RUNTIME_FILES if p.endswith('/config.py'))
            modules={'warp':SimpleNamespace(config=SimpleNamespace(__file__=config_path,version='1.14.0',use_precompiled_headers=True)),
                     'warp._src.context':SimpleNamespace(__file__=config_path.replace('config.py','_src/context.py'),runtime=None),
                     'warp._src.build':SimpleNamespace(__file__=config_path.replace('config.py','_src/build.py'))}
            compiler.configure(release,Path(cell['private']),output,'cell-00',modules=modules,importer=lambda n:modules[n])
            result=r.seal_cell(release,0)
            self.assertEqual(result['updates'],500);self.assertEqual(result['common_step_counter'],12000)
            self.assertEqual(set(result['checkpoints']),{'0','24','49','99','249','499'})


# Existing pure synthetic trace fixture, copied without importing scientific tests.
def trace_row(update):
    zero=[0.,0.]; action=[[0.]*13 for _ in range(2)]; joints=[[0.]*6 for _ in range(2)]
    constraints=dict(delta_velocity_per_joint=joints,delta_impulse_per_joint=joints,
        delta_velocity=zero,delta_impulse=zero,delta=zero,winner_constraint=[0,0],winner_joint=[-1,-1],
        lambda_per_joint=joints,active_limit_per_joint=[.2]*6,cap_utilization_per_joint=joints,
        raw_margin_per_joint=[[-.2]*6 for _ in range(2)],positive_margin_per_joint=joints)
    pre=dict(raw_reward=zero,reward_components={'accepted_spline_strike':zero,'cost':zero},
        accepted_credit_paid=zero,r_neg_raw_minus_positive=zero,
        r_neg_semantics='RAW_MINUS_POSITIVE_NOT_UNROUNDED_PRODUCER_LEDGER',r_pos=zero,delta=zero,
        native_reset=[False,False],timeout=[False,False],started=[False,False],contact_age_s=zero,
        unpaid_credit=zero,value_at_action=zero,latent_actions=action,executed_actions=action,
        distribution_mean=action,distribution_std=[[1.]*13 for _ in range(2)],constraints=constraints,
        constraint_status='OBSERVED_LIVE_PRE_RESET')
    stored=dict(values=zero,rewards_after_cat_and_bootstrap=zero,soft_dones=zero,hard_dones=[0,0],
        returns=zero,next_values=zero,raw_advantage=zero,td_residual=zero)
    return dict(schema='z1_credit_training_trace_v1',update=update,world_ids=[0,1],
        scope='FIXED_TWO_WORLDS_NOT_POPULATION_STATISTICS',gamma=.99,lam=.95,
        steps=[dict(step=i,pre_reset=pre,stored=stored) for i in range(24)],final_values=zero,
        executed_action_semantics='ACTION_MANAGER_INPUT_AFTER_WRAPPER_CLIP_NOT_MOTOR_TORQUE',
        storage_reward_semantics='ACTUAL_ALREADY_CAT_SCALED_AND_TIMEOUT_BOOTSTRAPPED',
        raw_advantage_semantics='RETURNS_MINUS_VALUES_BEFORE_ADVANTAGE_NORMALIZATION')

def population_fixture():
    from scripts.z1_timing_noise020 import artifacts as r
    counts={key:0 for key in r._EPISODE_KEYS};counts['all_episode_starts']=1024
    velocity={key:[0.]*6 for key in ('peak_rad_s_max_per_joint','peak_rad_s_mean_per_joint','raw_margin_max_per_joint','exceedance_policy_step_fraction_per_joint','probability_mean_per_joint','probability_max_per_joint','ema_min_per_joint','ema_max_per_joint')}
    velocity.update(exceedance_policy_steps_per_joint=[0]*6,raw_margin_max_per_joint=[-1.]*6,threshold_rad_s=1.,joint_names=[f'joint{i}' for i in range(1,7)])
    rows=[dict(schema='z1_velocity_population_v1',kind='update',update=i,scope='ALL_WORLDS_POLICY_STEP_ENVELOPE',worlds=1024,world_transitions=24576,common_step_counter=24*(i+1),exact_200ms_contact_window_safety=None,envelope_caveat='ONSET_STEP_MAY_INCLUDE_PRECONTACT_FINAL_STEP_MAY_EXCEED_200MS',velocity=velocity,pressure_winner_policy_steps=dict(none=24576,velocity=0,impulse=0,tie=0),episodes_cumulative=counts) for i in range(500)]
    rows.append(dict(schema='z1_velocity_population_v1',kind='final',scope='ALL_WORLDS_POLICY_STEP_ENVELOPE',status='COMPLETE_OBSERVATION_NOT_SAFETY_CERTIFICATION',updates=500,partial_policy_steps=0,exact_200ms_contact_window_safety=None,**counts,active_at_stop_right_censored=0,active_contact_at_stop=0,unobserved_episode_starts_at_stop=1024,active_observed_productive_at_stop=0))
    return rows

class PositiveArtifactTests(unittest.TestCase):
    def test_full_500_native_trace_and_population_clock(self):
        from scripts.z1_timing_noise020 import artifacts as r
        rows=population_fixture();r.validate_population(rows,threshold=1.)
        for update in range(500):r.validate_trace(trace_row(update),update)
        rows[-2]['common_step_counter']=2400
        with self.assertRaises(ValueError):r.validate_population(rows,threshold=1.)
        bad=trace_row(499);bad['update']=99
        with self.assertRaises(ValueError):r.validate_trace(bad,499)
    def test_source_closure_rejects_unknown_members_and_io_uncertainty(self):
        from scripts.z1_timing_noise020 import admission as a
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve();(root/'a.py').write_text('source')
            release=dict(source_root=str(root),source_files={'a.py':'1'*64})
            a.verify_source_closure(release)
            (root/'extra.py').write_text('unexpected')
            with self.assertRaises(ValueError):a.verify_source_closure(release)
            with patch.object(a.os,'walk',side_effect=PermissionError('denied')):
                with self.assertRaises(PermissionError):a.verify_source_closure(release)
    def test_owned_tree_includes_detached_descendants_and_requires_echild(self):
        from scripts.z1_timing_noise020 import processes as p
        from tests.test_startup_diagnostic_admission import Processes,process
        import signal
        api=Processes([process(200,100),process(201,200,pgid=201,sid=201),process(202,201,pgid=202,sid=202)])
        tree=p.OwnedTree(api,200);tree.signal_all(signal.SIGTERM)
        self.assertEqual({ident[0] for ident,sig in api.sent},{200,201,202})
        api.rows={};api.no_children=lambda:False
        self.assertTrue(tree.pending())
        api.no_children=lambda:True
        self.assertFalse(tree.pending());tree.close()
    def test_read_only_import_graph_contains_no_scientific_modules(self):
        # Inspect the adapter's imports in a fresh interpreter, not modules
        # already loaded by unrelated physics tests in the pytest process.
        import subprocess
        script = ("import sys; sys.path.insert(0, sys.argv[1]); "
                  "from scripts.z1_timing_noise020 import admission, worker, artifacts, processes; "
                  "assert not any(n.split('.')[0] in "
                  "{'torch','numpy','mujoco','mujoco_warp','mjlab','src'} for n in sys.modules)")
        subprocess.run([sys.executable, '-I', '-S', '-c', script,
                        str(Path(__file__).resolve().parents[1])], check=True)

class DeviceReceiptTests(unittest.TestCase):
    def test_parent_independently_rejects_wrong_actual_gpu(self):
        from scripts.z1_timing_noise020 import admission as a,worker as w
        self.assertTrue(hasattr(w,'verify_gpu_record'),'parent must independently bind actual GPU receipt')
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp).resolve()/'gpu.json';identity={'gpu_uuid':'GPU-12345678-1234-1234-1234-123456789abc'}
            path.write_bytes(a.canonical(dict(logical_device=0,**identity)));w.verify_gpu_record(path,identity)
            path.write_bytes(a.canonical(dict(logical_device=0,gpu_uuid='GPU-00000000-1234-1234-1234-123456789abc')))
            with self.assertRaises(ValueError):w.verify_gpu_record(path,identity)

class FixRoundAdmissionTests(unittest.TestCase):
    setUp=ReleaseTests.setUp
    run_supervisor=ReleaseTests.run_supervisor
    def test_readonly_refusals_leave_slot_unconsumed_and_new_admission_possible(self):
        for fault in ('missingQ','missingA','lowquota','invalidrelease'):
            with self.subTest(fault=fault):
                result,runner=self.run_supervisor(preflight_fault=fault)
                self.assertEqual(result['status'],'ADMISSION_REFUSED_NO_CLAIM')
                self.assertEqual(runner.starts,0)
                self.assertFalse((self.root/'slots/slot-0').exists())
                self.assertFalse((self.root/'claims/slot-0.json').exists())
                self.assertEqual(list(self.root.iterdir()),[])
        result,runner=self.run_supervisor()
        self.assertEqual(runner.starts,1)
        self.assertEqual(result['status'],'FAILED_NO_RETRY')
        self.assertTrue((self.root/'claims/slot-0.json').exists())
        self.assertTrue((self.root/'slots/slot-0/final.json').exists())
    def test_qualification_quota_refusal_leaves_gate_paths_unconsumed(self):
        result,runner=self.run_supervisor(qualification=True,preflight_fault='lowquota')
        self.assertEqual(result['status'],'ADMISSION_REFUSED_NO_CLAIM')
        self.assertEqual(runner.starts,0)
        self.assertFalse((self.root/'qualification').exists())
        self.assertFalse((self.root/'claims/qualification.json').exists())
    def test_C_has_no_A_predecessor_and_B_needs_only_matching_A(self):
        from scripts.z1_timing_noise020 import artifacts as r
        for slot in range(3,6):self.w.predecessor_proof(self.release,slot)
        self.assertEqual(self.release['allocation']['max_active_slots'],6)
        a_result=dict(status='COMPLETE',slot=0,cells=[dict(index=c['index'],training_cell=c['training_cell']) for c in self.release['cells'][:4]])
        path=self.root/'slots/slot-0/final.json';path.parent.mkdir(parents=True)
        path.write_bytes(self.a.canonical(dict(status='COMPLETE',manifest_sha256=self.a.digest(self.release),artifacts=a_result)))
        Path(self.equivalence['path']).write_bytes(self.a.canonical(dict(status='PASS',scope='split_alpha1_matches_A50',source_files_sha256=self.a.digest(self.release['source_files']))))
        with patch.object(r,'seal_slot',return_value=a_result) as seal:
            self.w.predecessor_proof(self.release,6)
            self.assertEqual([call.args[1] for call in seal.call_args_list],[0])
        self.assertFalse((self.root/'slots/slot-3').exists())
        for key,value in [('status','FAILED_NO_RETRY'),('manifest_sha256','wrong')]:
            receipt=dict(status='COMPLETE',manifest_sha256=self.a.digest(self.release),artifacts=a_result);receipt[key]=value;path.write_bytes(self.a.canonical(receipt))
            with self.assertRaises(ValueError):self.w.predecessor_proof(self.release,6)
        path.unlink()
        with self.assertRaises(FileNotFoundError):self.w.predecessor_proof(self.release,6)
    def test_B_preflight_rejects_wrong_control_setting_seed_or_cell(self):
        from scripts.z1_timing_noise020 import artifacts as r
        path=self.root/'slots/slot-0/final.json';path.parent.mkdir(parents=True)
        Path(self.equivalence['path']).write_bytes(self.a.canonical(dict(status='PASS',scope='split_alpha1_matches_A50',source_files_sha256=self.a.digest(self.release['source_files']))))
        for key,value in [('setting','vic_baseline'),('seed',2026103102),('index',0),('credit_deadline_ms',200)]:
            result=dict(status='COMPLETE',slot=0,cells=[dict(index=c['index'],training_cell=copy.deepcopy(c['training_cell'])) for c in self.release['cells'][:4]])
            result['cells'][1]['training_cell'][key]=value
            path.write_bytes(self.a.canonical(dict(status='COMPLETE',manifest_sha256=self.a.digest(self.release),artifacts=result)))
            with patch.object(r,'seal_slot',return_value=result),self.assertRaises(ValueError):self.w.predecessor_proof(self.release,6)
            self.assertFalse((self.root/'claims/slot-6.json').exists())
    def test_same_setting_B_seals_use_full_matching_A_hashes(self):
        from scripts.z1_timing_noise020 import artifacts as r
        results={}
        for index in (0,1,24,25):
            cell=self.release['cells'][index];h=str(index%2+1)*64
            results[index]=dict(index=index,training_cell=cell['training_cell'],initial_hashes={k:h if k in ('actor','critic') else '3'*64 for k in (*r.COMMON_INITIAL_HASHES,'actor','critic')},initial_observations={k:'4'*64 for k in ('actor_sha256','critic_shared43_sha256')})
        with patch.object(r,'seal_cell',side_effect=lambda release,index:results[index]):
            self.assertEqual(r.seal_slot(self.release,6)['status'],'COMPLETE')
            results[25]['initial_hashes']['actor']='9'*64
            with self.assertRaises(ValueError):r.seal_slot(self.release,6)
    def test_maximum_DAG_antichain_is_six_and_B_replaces_only_A(self):
        import itertools
        starts=set(range(6));self.assertEqual(len(starts),self.release['allocation']['max_active_slots'])
        for finished in itertools.product((False,True),repeat=3):
            active={3,4,5}|{seed+6 if done else seed for seed,done in enumerate(finished)}
            self.assertEqual(len(active),6)
            self.assertTrue(all(not ({seed,seed+6}<=active) for seed in range(3)))

class FixRoundQualificationTests(unittest.TestCase):
    def test_origin_rejection_precedes_main_and_success_calls_main_once(self):
        from scripts.z1_timing_noise020 import worker as w
        self.assertTrue(hasattr(w,'run_qualification_gate'))
        release={'source_root':'/frozen'};gate={'script':'docs/verify.py','argv':['--frozen']};events=[]
        def load(path,*,run_name):
            self.assertEqual(path,'/frozen/docs/verify.py');self.assertNotEqual(run_name,'__main__')
            events.append('loaded');return {'main':lambda:events.append('main')}
        def reject(*args):events.append('origins');raise ValueError('wrong origin')
        with self.assertRaises(ValueError):w.run_qualification_gate(release,gate,loader=load,origin_verifier=reject)
        self.assertEqual(events,['loaded','origins']);events.clear()
        w.run_qualification_gate(release,gate,loader=load,origin_verifier=lambda *args:events.append('origins'))
        self.assertEqual(events,['loaded','origins','main'])
    def test_gate_systemexit_and_return_failure_propagate_without_retry(self):
        from scripts.z1_timing_noise020 import worker as w
        self.assertTrue(hasattr(w,'run_qualification_gate'))
        for code in (None,0,7):
            called=[]
            def main():called.append(1);raise SystemExit(code)
            kwargs=dict(loader=lambda *args,**kw:{'main':main},origin_verifier=lambda *args:None)
            if code in (None,0):w.run_qualification_gate({'source_root':'/frozen'},{'script':'gate.py','argv':[]},**kwargs)
            else:
                with self.assertRaises(ValueError):w.run_qualification_gate({'source_root':'/frozen'},{'script':'gate.py','argv':[]},**kwargs)
            self.assertEqual(called,[1])
    def test_batch_launches_bound_step_with_explicit_account_and_partition(self):
        import shlex
        root=Path(__file__).parents[1]/'scripts/z1_timing_noise020'
        for name,wall in [('training','09:00:00'),('qualification','00:45:00')]:
            body=(root/(name+'.sbatch')).read_text()
            for line in ('#SBATCH --account=d2026d06-166-users','#SBATCH --partition=gpu','#SBATCH --gres=gpu:1','#SBATCH --mem=32768M','#SBATCH --cpus-per-task=4','#SBATCH --time='+wall,'#SBATCH --no-requeue'):
                self.assertIn(line,body)
            self.assertIn('umask 077',body)
            environment='export GIT_PYTHON_REFRESH=quiet PYTHONUNBUFFERED=1 TZ=UTC'
            threads='export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4'
            self.assertIn(environment,body);self.assertIn(threads,body)
            self.assertLess(body.index('umask 077'),body.index(environment))
            self.assertLess(body.index(environment),body.index(threads))
            command=shlex.split(next(line for line in body.splitlines() if line.startswith('exec ')))
            self.assertEqual(command[:6],['exec','srun','--ntasks=1','--cpus-per-task=4','--cpu-bind=threads','/cephhome/eunikhilr/repos/unitree_rl_mjlab/.venv/bin/python'])
            self.assertEqual(command[6:9],['-B','-I','-S']);self.assertNotIn('--nodelist',body)
    def test_direct_unittest_entrypoint_is_last_statement(self):
        tree=ast.parse(Path(__file__).read_text())
        self.assertIsInstance(tree.body[-1],ast.If)
        self.assertIn('unittest.main()',ast.get_source_segment(Path(__file__).read_text(),tree.body[-1]))


class FixRoundClaimAndTraceTests(unittest.TestCase):
    setUp=ReleaseTests.setUp
    run_supervisor=ReleaseTests.run_supervisor
    def test_created_slot_claim_stays_consumed_when_fsync_fails(self):
        original=self.a.os.fsync;calls=[]
        def fail_once(fd):
            calls.append(fd)
            if len(calls)==1:raise OSError('claim fsync failed')
            return original(fd)
        with patch.object(self.a.os,'fsync',side_effect=fail_once):result,runner=self.run_supervisor()
        self.assertTrue((self.root/'claims/slot-0.json').exists())
        self.assertEqual(result['status'],'FAILED_NO_RETRY');self.assertEqual(runner.starts,0)
        refused,runner=self.run_supervisor()
        self.assertEqual(refused['status'],'ADMISSION_REFUSED_NO_CLAIM');self.assertEqual(runner.starts,0)
    def test_B_trace_threads_each_returned_state_across_all_updates(self):
        from scripts.z1_timing_noise020 import artifacts as r
        from types import SimpleNamespace
        self.assertTrue(hasattr(r,'validate_trace_rows'))
        seen=[]
        def validate(row,update,*,previous=None):
            self.assertEqual(previous,None if update==0 else {'last_update':update-1})
            seen.append(update);return {'last_update':update}
        with patch.object(r.importlib,'import_module',return_value=SimpleNamespace(validate_trace_row=validate)):
            r.validate_trace_rows([{} for _ in range(500)],split=True)
        self.assertEqual(seen,list(range(500)))
        with patch.object(r.importlib,'import_module',return_value=SimpleNamespace(validate_trace_row=lambda *args,**kwargs:None)):
            with self.assertRaises(ValueError):r.validate_trace_rows([{} for _ in range(500)],split=True)


if __name__=='__main__':unittest.main()
