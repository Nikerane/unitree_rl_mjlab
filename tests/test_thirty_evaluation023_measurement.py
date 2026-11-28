"""Pinned file-only reader behavior; no Torch/NumPy/simulation imports."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import types
W=Path(__file__).resolve().parents[1];sys.path.insert(0,str(W/'scripts'))
from z1_thirty_evaluation023.qualified import measurement_reader

class MeasurementTests(unittest.TestCase):
    def api(self):
        self.assertIsNotNone(importlib.util.find_spec('z1_thirty_evaluation023.measurement'),'new audit provenance wrapper missing')
        from z1_thirty_evaluation023 import measurement
        return measurement

    def test_original_reader_requires_measured_miss_and_retains_raw_unaccepted(self):
        self.api();reader=measurement_reader();w=reader.dependencies()
        episode={'complete':True,'steps':1000,'hit':False,'timeout':True}
        observer={'active':False,'whole_attempt':{'complete':True},'accepted_contact_sample':None,'first_raw_contact_sample':None}
        native={'native':{'latched':True,'termination_terms':{'time_out':True},'observed_samples':80000}}
        self.assertEqual(w.classify_world(episode,observer,native,0),'NO_CONTACT_TIMEOUT')
        observer['first_raw_contact_sample']=123
        self.assertEqual(w.classify_world(episode,observer,native,0),'RAW_CONTACT_UNACCEPTED')
        del observer['accepted_contact_sample']
        with self.assertRaises(ValueError):w.classify_world(episode,observer,native,0)
        self.assertNotIn('torch',sys.modules);self.assertNotIn('numpy',sys.modules)

    def test_repeated_file_audits_get_fresh_verified_reader_modules(self):
        self.api()
        first=measurement_reader();second=measurement_reader()
        self.assertIsNot(first,second)
        self.assertEqual(first.BANK_SHA,second.BANK_SHA)

    def test_file_inventory_counts_every_partial_and_rejects_symlink(self):
        m=self.api()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d).resolve();(root/'unfinished.tmp').write_bytes(b'123');(root/'partial.json').write_bytes(b'{}')
            inventory,total=m.raw_inventory(root)
            self.assertEqual(total,5);self.assertEqual(set(inventory),{'unfinished.tmp','partial.json'})
            (root/'alias').symlink_to(root/'unfinished.tmp')
            with self.assertRaises(ValueError):m.raw_inventory(root)

    def test_wrapper_success_preserves_reader_result_and_rejects_payload_drift(self):
        m=self.api()
        from z1_thirty_evaluation023.files import write_once, digest
        from z1_thirty_evaluation023.release import BANK_SHA
        from z1_thirty_evaluation023.qualified import VENDOR
        # Boundary fixture: actual files/lineage wrapper, inert numeric-reader
        # stand-in. Original numeric classification is tested separately above.
        with tempfile.TemporaryDirectory() as d:
            root=Path(d).resolve()
            record=dict(policy_id='cell-00-model-99',checkpoint_label=99,common_step_counter=2400,checkpoint_sha256='c'*64)
            intent=dict(output=str(root),index=0,record=record,release={'fixture':'release'},resolved_ref={'sha256':'d'*64},claim_ref={'sha256':'e'*64},issued_epoch=20,deadline_epoch=90,grant={'issued_epoch':10,'expires_epoch':100})
            raw=dict(status='RAW_REVIEW_REQUIRED',attempts=32,checkpoint_contract_validated_before_overlay=True,
                final_contract_restored=True,reset_frames_sampled=0,scientific_qualification=False,policy_id=record['policy_id'],
                configuration_adaptation_counts={'training_factory_config':1},route_adaptation_counts={'balanced_route_expected_signs':1},execution_timing={'started_epoch':21,'finished_epoch':89})
            write_once(root/'worker-result.json',raw)
            write_once(root/'checkpoint-audit.json',dict(status='PASS_PAYLOAD_ONLY_NOT_AUTHORITY',iteration=99,common_step_counter=2400,checkpoint_sha256='c'*64))
            bank=VENDOR/'reset-bank001/BANK32-BALANCED-PROSPECTIVE002.json'
            context={'reset_bank':{'path':str(bank),'sha256':BANK_SHA},'policy':record}
            measured={'denominators':{'all_first_episodes':32},'worlds':[{'safety_0_200ms':'UNKNOWN_NO_CONTACT'}]*32}
            reader=types.SimpleNamespace(dependencies=lambda:None,audit_measurements=lambda *args:measured)
            with patch.object(m,'verified_inputs',return_value=({'fixture':'producer'},{})), patch.object(m,'measurement_context',return_value=context), patch.object(m,'measurement_reader',return_value=reader):
                result=m.audit_case(intent,root)
                self.assertEqual(result['measurement'],measured)
                with self.assertRaises(ValueError):m.validate_execution_timing(dict(raw,execution_timing={'started_epoch':21,'finished_epoch':91}),intent)
                self.assertEqual(result['status'],'PASS_FILE_AUDIT_ONLY')
                self.assertEqual(result['resolved_sha256'],'d'*64)
                self.assertEqual(result['claim_sha256'],'e'*64)
                self.assertEqual(set(result['raw_files']),{'worker-result.json','checkpoint-audit.json'})
                (root/'checkpoint-audit.json').write_text('{}')
                with self.assertRaisesRegex(ValueError,'payload audit'):m.audit_case(intent,root)

    def test_pinned_audit_preserves_inclusive801_and_full_native_windows(self):
        self.api();from z1_thirty_evaluation023.qualified import VENDOR
        body=(VENDOR/'sealer001/measurement_reader.py').read_text()
        self.assertIn('UNKNOWN_NO_ACCEPTED_ONSET_RAW_CONTACT',body)
        self.assertIn("whole_native_attempt_measurement=whole",body)
        # The actual dense reader is separately pinned, unchanged, and stdlib-only.
        source=(VENDOR/'sealer001/qualified-origin/build_own32_seal.py').read_text()
        self.assertIn("'authoritative_0_200ms_inclusive':(0,801)",source)

if __name__=='__main__':unittest.main()
