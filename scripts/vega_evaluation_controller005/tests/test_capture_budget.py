import base64
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import journal
import coordinator
from test_coordinator import Fixture,FakeAdapter,FakeScheduler

class CaptureTests(Fixture):
    def test_raw_scheduler_captures_are_external_lossless_and_slot_bound(self):
        s=FakeScheduler();original=s.observe
        def observe(submission):
            result=original(submission);raw=result['raw'][0]
            raw['stdout']='x'*1587;raw['stdout_b64']=base64.b64encode(raw['stdout'].encode()).decode()
            return result
        s.observe=observe
        self.assertEqual(self.run_owner(sched=s)['status'],'COMPLETE')
        rows=journal.read_chain(self.root/'journal.jsonl')
        observations=[r['event'] for r in rows if r['event']['kind']=='OBSERVATION']
        self.assertEqual(len(observations),17)
        for row in observations:
            p=Path(row['capture']['path'])
            self.assertIn('slot%02d'%row['index'],p.parts)
            stored=journal.decode(journal.read_file(p))
            self.assertEqual(stored['observation']['raw'][0]['stdout'],'x'*1587)
            self.assertLess(len(journal.encoded(row)),600)
    def test_issue_lifetime_rechecked_after_durable_submit_intent(self):
        clock_value=[__import__('time').monotonic()]
        real_append=journal.Journal.append
        def append(instance,event,**kw):
            result=real_append(instance,event,**kw)
            if event['kind']=='SUBMIT_INTENT':clock_value[0]+=25200.
            return result
        s=FakeScheduler()
        with patch.object(journal.Journal,'append',append):
            result=self.run_owner(sched=s,clock=lambda:clock_value[0])
        self.assertEqual(result['status'],'HOLD')
        self.assertFalse(any(c[0]=='submit' for c in s.calls))

class CampaignBoundTests(unittest.TestCase):
    def test_full_eight_hour_compact_journal_bound(self):
        # <=7200 time-spaced observations plus each17 slot's immediate first
        # observation; budget1000 other bounded owner decisions conservatively.
        event=dict(kind='OBSERVATION',index=17,state='OUT_OF_MEMORY',terminal=False,capture=dict(path='/cephhome/eunikhilr/campaigns/z1-horizon-evaluation-20261027-staged-integration002/evidence-autonomous005/slot17/scheduler-999999.json',sha256='f'*64))
        row=dict(sequence=99999,previous='f'*64,event=event,sha256='f'*64)
        bytes_per_row=len(journal.encoded(row))+1
        self.assertLessEqual(bytes_per_row,600)
        self.assertLess(7217*bytes_per_row+1000*1024,journal.REGULAR_JOURNAL)
    def test_pending_slot_capture_overflow_retains_prior_bytes(self):
        import captures
        with tempfile.TemporaryDirectory() as d:
            root=Path(d).resolve();(root/'prior').write_bytes(b'original')
            with patch.object(captures,'SLOT_CAP',9):
                with self.assertRaises(journal.Hold):captures.publish(root,'next.json',{'value':'too large'})
            self.assertEqual((root/'prior').read_bytes(),b'original');self.assertFalse((root/'next.json').exists())
