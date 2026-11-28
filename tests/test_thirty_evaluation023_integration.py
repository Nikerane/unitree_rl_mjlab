"""Seam tests use inert constructor/model stand-ins, never env.step or policy.forward."""
import ast
import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch
W=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(W/'scripts'),str(W/'tests'),str(W)]
from test_thirty_evaluation023_records import bound_for
from z1_thirty_evaluation023.records import record_for_binding
from z1_thirty_evaluation023 import release as a
from z1_thirty_evaluation023.files import digest
from z1_thirty_evaluation023.qualified import VENDOR, pilot_utilities

class Base:
    def __init__(self,*args):pass
    def bind(self,*args):self.base_bound=True

class IntegrationTests(unittest.TestCase):
    def api(self):
        self.assertIsNotNone(importlib.util.find_spec('z1_thirty_evaluation023.integration'),'new family integration missing')
        from z1_thirty_evaluation023 import integration
        return integration

    def test_family_bind_preserves_selected_counter_and_bypasses_legacy_2400(self):
        i=self.api();pilot=pilot_utilities()
        models=[]
        module=types.ModuleType('src.tasks.hammer.rl.impact_speed_contract')
        module.validate_impact_speed_models=lambda actor,critic,contract:models.append((actor,critic,contract))
        for index in (0,1,28,29,48,49):
            policy=record_for_binding(bound_for(index),'b'*64)
            cls=i.make_adapter_class(Base,pilot)
            adapter=cls({'policy':policy},Path('/tmp/no-output'),None)
            env=types.SimpleNamespace(num_envs=32,device='cpu',common_step_counter=policy['common_step_counter'])
            runner=types.SimpleNamespace(alg=types.SimpleNamespace(actor='actor',critic='critic'))
            with patch.dict(sys.modules,{'src.tasks.hammer.rl.impact_speed_contract':module}):
                adapter.bind(env,runner,policy['impact_speed_contract'],policy['impact_speed_contract'])
                self.assertTrue(adapter.base_bound)
                env.common_step_counter=0
                with self.assertRaises(ValueError):adapter.bind(env,runner,policy['impact_speed_contract'],policy['impact_speed_contract'])
        self.assertEqual(len(models),12)

    def test_exact_counted_config_seam_preserves_qualified_condition_physics(self):
        i=self.api();source=VENDOR/'pilot-compat001/qualified007/current_evaluator_candidate.py'
        evaluator=types.ModuleType('inert_evaluator');evaluator.__dict__['__builtins__']=__builtins__
        sentinel=lambda task:('config','agent')
        i.adapt_family_configuration(evaluator,source,sentinel)
        self.assertEqual(evaluator.thirty_configuration_adaptation_counts,{'training_factory_config':1})
        self.assertEqual(evaluator._thirty_config('task'),('config','agent'))
        with self.assertRaises(ValueError):i.adapt_family_configuration(evaluator,source,sentinel)
        old=next(n for n in ast.parse(source.read_bytes()).body if isinstance(n,ast.FunctionDef) and n.name=='_condition')
        new=ast.parse(evaluator.thirty_condition_source).body[0]
        def calls(node):
            return [ast.unparse(n) for n in ast.walk(node) if isinstance(n,ast.Call) and any(x in ast.unparse(n.func) for x in ('step','reset','inference','bind'))]
        self.assertEqual(calls(old),calls(new))

    def test_historical_provenance_survives_expiry_but_live_execution_refuses(self):
        i=self.api();release=a.build_release({'release.py':'a'*64})
        grant=dict(schema='z1_thirty_evaluation_grant023',owner='root',scope='evaluation60_bank32',release_sha256=digest(release),issued_epoch=10,expires_epoch=100)
        binding=bound_for(0);d=binding['descriptor']
        intent=dict(schema='z1_thirty_evaluation_intent023',release=release,grant=grant,resolved_ref={},binding=binding,
            record=record_for_binding(binding,'b'*64),index=0,output=d['output'],private=d['private'],claim_ref={},
            parent={'pid':123,'startticks':'987','argv':['python']},child_argv=['python'],slurm={'job_id':'456'},nonce='c'*32,
            issued_epoch=20,deadline_epoch=90,elapsed_limit_seconds=7200)
        self.assertTrue(hasattr(i,'validate_historical_intent'),'historical provenance-only validator missing')
        with patch.object(i.time,'time',return_value=1000):
            self.assertEqual(i.validate_historical_intent(intent),intent)
            with self.assertRaisesRegex(ValueError,'expired'):i.validate_execution_intent(intent)
        altered=dict(intent,issued_epoch=5)
        with self.assertRaises(ValueError):i.validate_historical_intent(altered)
        altered=dict(intent,deadline_epoch=101)
        with self.assertRaises(ValueError):i.validate_historical_intent(altered)

    def test_historical_claim_cannot_swap_issue_time_or_resolved_lineage(self):
        i=self.api()
        intent=dict(release={'release':1},grant={'grant':1},resolved_ref={'sha256':'d'*64},index=0,
            nonce='c'*32,parent={'pid':123,'startticks':'987','argv':['python']},slurm={'job_id':'456'},issued_epoch=20)
        claim=dict(schema='z1_thirty_evaluation_claim023',status='CLAIMED_ONCE',release_sha256=digest(intent['release']),
            grant_sha256=digest(intent['grant']),resolved_sha256='d'*64,index=0,nonce='c'*32,parent=intent['parent'],slurm=intent['slurm'],issued_epoch=20)
        self.assertTrue(hasattr(i,'validate_claim_record'),'historical claim join validator missing')
        i.validate_claim_record(intent,claim)
        for change in ({'issued_epoch':5},{'resolved_sha256':'e'*64},{'status':'UNCLAIMED'},{'index':1}):
            with self.assertRaises(ValueError):i.validate_claim_record(intent,dict(claim,**change))

    def test_execution_refuses_missing_claim_before_any_ml_import(self):
        i=self.api()
        with self.assertRaises(ValueError):i.execute_claimed_intent({'schema':'z1_screen_cpu32_intent_v1'})
        self.assertNotIn('torch',sys.modules)

if __name__=='__main__':unittest.main()
