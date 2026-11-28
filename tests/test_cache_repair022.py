"""Stdlib-only compiler/resource regressions; no Warp import or OS children."""
import ast
import copy
import importlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__ in (None,''):sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.z1_timing_noise020 import admission as a,worker as w

ROOT=Path(__file__).resolve().parents[1]
CONFIG='/cephhome/eunikhilr/repos/unitree_rl_mjlab/.venv/lib/python3.12/site-packages/warp/config.py'
PINS={CONFIG:'ab11c753eec21886ef3979f2ea0fba12b800dbb04361c460a829167c0eabae38',
 CONFIG.replace('config.py','_src/context.py'):'84b81f6fdf4c56bd2884d9b1a13a05de4bbf9394c309aac3ed87e41e84d9b4c7',
 CONFIG.replace('config.py','_src/build.py'):'c359106daff6771cf0ca7dbe690122c846fc4daddaaf1659686fe5157bb1a5d5'}

def compiler(test):
    try:return importlib.import_module('scripts.z1_timing_noise020.compiler')
    except ModuleNotFoundError:test.fail('shared closed Warp compiler policy is absent')

def proposal():
    metadata=json.loads((ROOT/'tests/fixtures/timing_noise_base_metadata020.json').read_text())
    source=dict(metadata['manifest']['source_files'])
    for name in ('__init__.py','admission.py','processes.py','worker.py','artifacts.py','compiler.py','__main__.py','long_credit_trace.py','training.sbatch','qualification.sbatch','split_contract.py'):
        source['scripts/z1_timing_noise020/'+name]='1'*64
    for name in a.FAMILIES.values():source[name.replace('.','/')+'.py']='1'*64
    assets={str(Path(a.ROOT)/Path(p).relative_to(a.BASE_ROOT)):h for p,h in metadata['manifest']['asset_files'].items()}
    return a.build_proposal(metadata,source,assets,dict(path=a.ROOT+'/recipe.json',size=1,sha256='2'*64))

class PolicyTests(unittest.TestCase):
    def test_release_closes_compiler_policy_and_additional_inventory(self):
        release=proposal()
        self.assertTrue('compiler_policy' in release,'compiler policy must be part of manifest authority')
        policy=release['compiler_policy'];self.assertIs(policy['use_precompiled_headers'],False)
        self.assertEqual(policy['runtime_files'],PINS)
        self.assertEqual(policy['kernel_cache_version'],'1.14.0')
        self.assertEqual(release['runtime_files'],release['metadata']['manifest']['runtime_files'])
        self.assertEqual(len(release['runtime_files']),375)
        refs=a.inventory_for(release)
        for path,sha in PINS.items():self.assertEqual(refs['compiler:'+path],dict(path=path,sha256=sha))
        for change in ({'use_precompiled_headers':True},{'use_precompiled_headers':'False'},{'extra':False},{'runtime_files':{}},{'kernel_cache_version':'1.14.1'}):
            bad=copy.deepcopy(release);bad['compiler_policy'].update(change)
            with self.assertRaises(ValueError):a.validate_release(bad,0)
    def test_new_namespace_and_full_thirty_budget(self):
        self.assertEqual(a.ROOT,'/cephhome/eunikhilr/campaigns/z1-training-thirty-20261030-v2')
        self.assertEqual(w.PREPARATION,'/cephhome/eunikhilr/campaigns/z1-training-thirty-20261030-preparation022')
        self.assertEqual(a.LIMITS['total_bytes'],7936*a.MIB);self.assertEqual(a.LIMITS['reserve_bytes'],256*a.MIB)
        total=30*(128+96)+384+512+256
        self.assertEqual(total,7872);self.assertLessEqual(total*a.MIB,a.LIMITS['total_bytes'])
        self.assertEqual(a.required_free(2*1024**3),6912*a.MIB)
        for name in ('qualification','training'):
            body=(ROOT/'scripts/z1_timing_noise020'/f'{name}.sbatch').read_text()
            self.assertNotIn('20261030-v1',body);self.assertIn(a.ROOT+'/source/',body)
            self.assertIn(a.ROOT+'/batchlogs/',body)

class ConfigureTests(unittest.TestCase):
    def setUp(self):
        self.c=compiler(self);self.release=proposal()
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.private=Path(self.temp.name).resolve()/'private';self.private.mkdir()
        self.output=Path(self.temp.name).resolve()/'output';self.output.mkdir()
        self.config=SimpleNamespace(__file__=CONFIG,version='1.14.0',use_precompiled_headers=True,kernel_cache_dir=None)
        self.context=SimpleNamespace(__file__=CONFIG.replace('config.py','_src/context.py'),runtime=None)
        self.build=SimpleNamespace(__file__=CONFIG.replace('config.py','_src/build.py'))
        self.warp=SimpleNamespace(config=self.config)
        self.modules={'warp':self.warp,'warp._src.context':self.context,'warp._src.build':self.build}
    def apply(self):
        return self.c.configure(self.release,self.private,self.output,'case',modules=self.modules,importer=lambda name:self.modules[name])
    def test_configure_applies_exact_false_before_receipt_and_binds_origins(self):
        receipt=self.apply()
        self.assertIs(self.config.use_precompiled_headers,False)
        self.assertEqual(self.config.kernel_cache_dir,str(self.private/'cache/warp'))
        self.assertIs(receipt['use_precompiled_headers'],False)
        self.assertEqual(receipt['runtime_origins'],{path:path for path in PINS})
        self.assertEqual(receipt['manifest_sha256'],a.digest(self.release))
        self.c.verify_receipt(self.release,'case',self.output,self.private)
        self.c.verify_configured(self.release,self.private,modules=self.modules)
    def test_initialized_runtime_uses_exact_pinned_version_cache_and_early_receipt_stays_bound(self):
        self.config.version='1.14.0'
        receipt=self.apply();before=(self.output/'compiler-options.json').read_bytes()
        self.context.runtime=object()
        self.config.kernel_cache_dir=str(self.private/'cache/warp/1.14.0')
        self.c.verify_configured(self.release,self.private,modules=self.modules)
        self.c.verify_receipt(self.release,'case',self.output,self.private)
        self.assertEqual(receipt['kernel_cache_version'],'1.14.0')
        self.assertEqual(receipt['kernel_cache_dir'],str(self.private/'cache/warp'))
        self.assertEqual((self.output/'compiler-options.json').read_bytes(),before)
    def test_cache_path_requires_exact_phase_version_and_private_root(self):
        self.config.version='1.14.0';self.apply()
        base=self.private/'cache/warp'
        self.config.kernel_cache_dir=str(base/'1.14.0')
        with self.assertRaises(ValueError):self.c.verify_configured(self.release,self.private,modules=self.modules)
        self.context.runtime=object()
        for path in (base,base/'1.14.1',base/'1.14.0'/'nested',self.private/'cache/foreign/1.14.0',Path('/foreign/warp/1.14.0')):
            self.config.kernel_cache_dir=str(path)
            with self.subTest(path=path),self.assertRaises(ValueError):
                self.c.verify_configured(self.release,self.private,modules=self.modules)
    def test_unsupported_or_drifted_warp_version_is_refused(self):
        for version in (None,1,'1.14.1','../1.14.0'):
            self.config.version=version
            with self.subTest(version=version),self.assertRaises(ValueError):self.apply()
            self.assertFalse((self.output/'compiler-options.json').exists())
        self.config.version='1.14.0';self.apply()
        self.config.version='1.14.1'
        with self.assertRaises(ValueError):self.c.verify_configured(self.release,self.private,modules=self.modules)
    def test_unsupported_or_non_bool_api_fails_before_receipt(self):
        for value in (None,0,1,'True','False'):
            with self.subTest(value=value):
                if value is None:self.config.__dict__.pop('use_precompiled_headers',None)
                else:self.config.use_precompiled_headers=value
                with self.assertRaises(ValueError):self.apply()
                self.assertFalse((self.output/'compiler-options.json').exists())
    def test_different_runtime_origin_or_already_initialized_runtime_fails(self):
        for obj in (self.config,self.context,self.build):
            original=obj.__file__;obj.__file__='/foreign/'+Path(original).name
            with self.assertRaises(ValueError):self.apply()
            obj.__file__=original
        self.context.runtime=object()
        with self.assertRaises(ValueError):self.apply()
        self.assertFalse((self.output/'compiler-options.json').exists())
    def test_late_scientific_import_is_rejected_before_warp_import(self):
        self.modules['src.tasks']=object();called=[]
        with self.assertRaises(ValueError):
            self.c.configure(self.release,self.private,self.output,'case',modules=self.modules,importer=lambda name:called.append(name))
        self.assertEqual(called,[])
    def test_readback_refuses_ineffective_setter_and_drift(self):
        class Ignores:
            __file__=CONFIG
            version='1.14.0'
            kernel_cache_dir=None
            @property
            def use_precompiled_headers(self):return True
            @use_precompiled_headers.setter
            def use_precompiled_headers(self,value):pass
        self.warp.config=Ignores()
        with self.assertRaises(ValueError):self.apply()
        self.warp.config=self.config;self.apply()
        for value in (True,'False'):
            self.config.use_precompiled_headers=value
            with self.assertRaises(ValueError):self.c.verify_configured(self.release,self.private,modules=self.modules)
    def test_missing_or_tampered_receipt_never_qualifies(self):
        with self.assertRaises(FileNotFoundError):self.c.verify_receipt(self.release,'case',self.output,self.private)
        original=self.apply();path=self.output/'compiler-options.json'
        for key,value in [('use_precompiled_headers',True),('use_precompiled_headers','False'),('manifest_sha256','0'*64),('case','other'),('runtime_origins',{}),('kernel_cache_version','1.14.1')]:
            path.write_bytes(a.canonical(original|{key:value}))
            with self.assertRaises(ValueError):self.c.verify_receipt(self.release,'case',self.output,self.private)
    def test_gate_import_drift_is_rejected_before_main(self):
        self.apply();events=[]
        def load(*args,**kwargs):
            self.config.use_precompiled_headers=True
            return {'main':lambda:events.append('main')}
        with patch.object(self.c,'sys',SimpleNamespace(modules=self.modules)):
            with self.assertRaises(ValueError):
                w.run_qualification_gate(self.release,{'script':'gate.py','argv':[]},loader=load,
                                         origin_verifier=lambda *args:None,compiler_private=self.private)
        self.assertEqual(events,[])
    def test_common_configuration_precedes_both_gate_and_training_factories(self):
        source=(ROOT/'scripts/z1_timing_noise020/worker.py').read_text();tree=ast.parse(source)
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='child_main')
        calls=[n for n in ast.walk(fn) if isinstance(n,ast.Call)]
        configs=[n for n in calls if ast.unparse(n.func)=='compiler.configure']
        self.assertEqual(len(configs),1,'both branches must share one compiler application')
        branch=next(n for n in fn.body if isinstance(n,ast.If) and ast.unparse(n.test)=="intent['slot'] is None")
        self.assertLess(configs[0].lineno,branch.lineno)
        for node in ast.walk(fn):
            if isinstance(node,ast.Import):
                for alias in node.names:
                    if alias.name=='src.tasks':self.assertLess(configs[0].lineno,node.lineno)
        self.assertNotIn('enable_precompiled_headers',source)

class QualificationReceiptTests(unittest.TestCase):
    def test_successful_bound_proof_requires_each_real_compiler_receipt(self):
        c=compiler(self)
        from scripts.z1_timing_noise020.artifacts import file_ref
        with tempfile.TemporaryDirectory() as temp,patch.object(a,'ROOT',str(Path(temp).resolve())):
            release=proposal();root=Path(release['root']);gates=[];evidence=[]
            for name in ('validate_rewards','verify_contact_sensor','verify_reward_setup'):
                gate=dict(name=name,declared_contexts=['fixture'],pass_markers=['GENUINE_TEST_PASS'])
                output=root/'qualification'/name;output.mkdir(parents=True)
                private=root/'qualification'/(name+'-private');private.mkdir()
                modules={'warp':SimpleNamespace(config=SimpleNamespace(__file__=CONFIG,version='1.14.0',use_precompiled_headers=True)),
                         'warp._src.context':SimpleNamespace(__file__=CONFIG.replace('config.py','_src/context.py'),runtime=None),
                         'warp._src.build':SimpleNamespace(__file__=CONFIG.replace('config.py','_src/build.py'))}
                c.configure(release,private,output,name,modules=modules,importer=lambda n:modules[n])
                (output/'stdout.log').write_text('GENUINE_TEST_PASS');(output/'stderr.log').write_text('')
                gates.append(gate)
                evidence.append(dict(name=name,exit_code=0,declared_contexts=['fixture'],
                                     stdout=file_ref(output/'stdout.log'),stderr=file_ref(output/'stderr.log'),
                                     compiler=file_ref(output/'compiler-options.json')))
            final=dict(status='PASS',manifest_sha256=a.digest(release),recipe_sha256=release['qualification_recipe_ref']['sha256'],job_id='123',gates=evidence)
            path=root/'qualification/final.json';path.write_bytes(a.canonical(final))
            with patch.object(w,'read_recipe',return_value={'gates':gates}):
                self.assertEqual(w.qualification_proof(release)['status'],'PASS')
                original=path.read_bytes();final['gates'][0]['compiler']['sha256']='0'*64;path.write_bytes(a.canonical(final))
                with self.assertRaises(ValueError):w.qualification_proof(release)
                path.write_bytes(original)
                receipt=root/'qualification/verify_contact_sensor/compiler-options.json';receipt.unlink()
                with self.assertRaises(FileNotFoundError):w.qualification_proof(release)

class CapStopTests(unittest.TestCase):
    def test_private_cap_failure_cleans_child_preserves_claim_and_stops_next_cell(self):
        from tests.test_timing_noise_campaign020 import ReleaseTests
        fixture=ReleaseTests('test_failed_child_is_cleaned_and_never_retried_or_followed')
        fixture.setUp();self.addCleanup(fixture.doCleanups)
        original=w.private_environment
        def create(private,environ):
            env=original(private,environ)
            for name in ('one.pch','two.pch'):
                with (Path(private)/'tmp'/name).open('wb') as stream:stream.truncate(71376896)
            return env
        with patch.object(w,'private_environment',side_effect=create):result,runner=fixture.run_supervisor()
        self.assertEqual(result['status'],'FAILED_NO_RETRY');self.assertEqual(runner.starts,1)
        self.assertTrue(runner.child.stopped);self.assertEqual(result['completed'],[])
        self.assertIn('measured_bytes=142753792',result['error'])
        self.assertEqual(result['private_peak_samples']['cell-00']['peak_bytes'],142753792)
        self.assertFalse(Path(fixture.release['cells'][1]['output']).exists())
        self.assertTrue((fixture.root/'claims/slot-0.json').exists())
        self.assertTrue((fixture.root/'slots/slot-0/final.json').exists())
        refused,runner=fixture.run_supervisor();self.assertEqual(runner.starts,0)
        self.assertEqual(refused['status'],'ADMISSION_REFUSED_NO_CLAIM')

class TelemetryTests(unittest.TestCase):
    def test_sparse_pch_pair_and_tmp_remain_counted_with_measured_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve();private=root/'private';(private/'tmp').mkdir(parents=True)
            for name in ('one.pch','two.pch'):
                with (private/'tmp'/name).open('wb') as stream:stream.truncate(71376896)
            measured=142753792
            self.assertEqual(w.tree_bytes(private),measured)
            self.assertTrue(hasattr(w,'sample_private'),'bounded private peak/category telemetry absent')
            for cap in (96*a.MIB,128*a.MIB):
                state={}
                with self.assertRaisesRegex(ValueError,str(measured)+'.*'+str(cap)):
                    w.sample_private(private,cap,state,now=12.)
                self.assertEqual(state['peak_bytes'],measured);self.assertEqual(state['categories']['tmp'],measured)
            state={};w.sample_private(private,measured,state,now=12.)
            self.assertEqual(state['samples'],1)
            with (private/'tmp/extra').open('wb') as stream:stream.write(b'x')
            with self.assertRaises(ValueError):w.sample_private(private,measured,state,now=13.)
            self.assertEqual(state['samples'],2);self.assertEqual(state['peak_bytes'],measured+1)
            self.assertLess(len(a.canonical(state)),2048)
    def test_six_private_scratch_scopes_and_qualification_count_once(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve();release=proposal();release['root']=str(root);release['cells']=a.expected_cells()
            for cell in release['cells']:
                cell['output']=str(root/'outputs'/str(cell['index']));cell['private']=str(root/'private'/str(cell['index']))
            for i in range(6):
                path=Path(release['cells'][i]['private'])/'tmp/pch';path.parent.mkdir(parents=True);path.write_bytes(b'x'*(i+1))
            path=root/'qualification/gate-private/tmp/pch';path.parent.mkdir(parents=True);path.write_bytes(b'q'*17)
            with patch.object(w,'PREPARATION',str(root/'absent')):
                self.assertEqual(w.budget(release,lambda:a.required_free(38)),38)
                with self.assertRaises(ValueError):w.budget(release,lambda:a.required_free(38)-1)
    def test_budget_training_tmp_still_rejects_and_qualification_counts(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve();release=proposal();release['root']=str(root)
            release['cells']=a.expected_cells()
            for cell in release['cells']:
                cell['output']=str(root/'outputs'/str(cell['index']));cell['private']=str(root/'private'/str(cell['index']))
            private=Path(release['cells'][0]['private']);(private/'tmp').mkdir(parents=True)
            with (private/'tmp/pch').open('wb') as stream:stream.truncate(96*a.MIB+1)
            with patch.object(w,'PREPARATION',str(root/'absent')):
                with self.assertRaises(ValueError):w.budget(release,lambda:10**12)
            self.assertEqual(w.tree_bytes(private),96*a.MIB+1)

if __name__=='__main__':unittest.main()
