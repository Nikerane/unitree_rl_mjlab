"""Regression for the inherited pre-step guard; no physics, model, or env calls."""
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
W=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(W/'scripts'),str(W/'tests'),str(W)]
from test_thirty_evaluation023_records import bound_for
from z1_thirty_evaluation023 import integration, release
from z1_thirty_evaluation023.records import record_for_binding
from z1_thirty_evaluation023.qualified import VENDOR,load_pinned,pilot_utilities,verify_copies


class ContextFixTests(unittest.TestCase):
    def test_real_inherited_before_step_receives_root_cap_clock_and_first_start_state(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules):
            # Use original qualified base and original Pilot bank superclass.
            # Only source loading and the pre-step software guard are exercised.
            for name in ('pilot_contract','pilot_integration'):
                sys.modules.pop(name,None)
            pilot=pilot_utilities();pins=verify_copies()
            relative='pilot-compat001/qualified007/horizon_integration.py'
            qualified=load_pinned(VENDOR/relative,pins[relative],'context_fix1_qualified023')
            root=Path(directory).resolve();(root/'root-metadata.json').write_bytes(b'x')
            case=root/'pilot-bank32';case.mkdir()
            record=record_for_binding(bound_for(0),'b'*64)
            intent=dict(record=record,output=str(root),deadline_epoch=100,
                release={'package_root':release.ROOT+'/package/z1_thirty_evaluation023'})
            producer={'source_root':release.PRODUCER_ROOT+'/source','source_files':{'scripts/example.py':'a'*64}}
            context=integration.measurement_context(intent,producer)
            adapter_class=integration.make_adapter_class(qualified.HorizonAdapter,pilot)
            self.assertIs(adapter_class.before_step,qualified.HorizonAdapter.before_step)
            adapter=adapter_class(context,case,None)
            adapter.env=types.SimpleNamespace()
            adapter.pending_reset_worlds=set(range(32))
            with patch.object(qualified.time,'time',return_value=10):
                adapter.before_step(0)
                self.assertEqual(adapter.step_starts,list(range(32)))
                self.assertEqual(adapter.pending_reset_worlds,set())
                self.assertEqual(adapter.started_counts,{})
                self.assertEqual(adapter.intent['output_root'],str(root))
                self.assertEqual(adapter.intent['policy']['native_window_s'],.2)
                self.assertEqual(adapter.intent['reset_bank']['sha256'],release.BANK_SHA)
                # The cap must see root-level metadata, not only case files.
                adapter.intent['max_output_bytes']=0
                with self.assertRaisesRegex(RuntimeError,'finite output cap'):adapter.before_step(1)
                adapter.intent['max_output_bytes']=release.LIMITS['raw_bytes']
                adapter.pending_reset_worlds={0};adapter.started_counts={0:1}
                with self.assertRaisesRegex(RuntimeError,'second-episode'):adapter.before_step(1)
            with patch.object(qualified.time,'time',return_value=100):
                with self.assertRaisesRegex(TimeoutError,'deadline'):adapter.before_step(1)
            self.assertNotIn('torch',sys.modules)
            self.assertEqual(sorted(p.name for p in root.iterdir()),['pilot-bank32','root-metadata.json'])

if __name__=='__main__':unittest.main()
