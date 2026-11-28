"""Pure synthetic evidence joins; never checkpoint loading or physics."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import unittest
W=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(W/'scripts'),str(W)]
from z1_thirty_evaluation023 import release as a
from z1_thirty_evaluation023.files import digest

# Genuine frozen producer manifest, digest-validated by the production join.
# Keep the unit fixture independent of an external archived-volume mount.
PRODUCER=json.loads((Path(__file__).parent/'fixtures/thirty_producer_manifest.json').read_text())


def fixture():
    seals=[];completions=[];finals=[]
    for c in PRODUCER['cells']:
        seal=dict(index=c['index'],training_cell=c['training_cell'],updates=500,common_step_counter=12000,checkpoints={})
        for label in (0,24,49,99,249,499):
            seal['checkpoints'][str(label)]={'checkpoint':dict(path=c['output']+f'/train/model_{label}.pt',sha256='a'*64,size=8),
                'live':dict(path=c['output']+f'/checkpoint-{label}-live.json',sha256='b'*64,size=8)}
        seals.append(seal)
        completions.append(dict(status='COMPLETE',index=c['index'],manifest_sha256=a.PRODUCER_SHA,artifacts=seal))
    for slot in range(9):
        group=[s for s,c in zip(seals,PRODUCER['cells']) if c['slot']==slot]
        seal=dict(slot=slot,cells=group,status='COMPLETE',manifest_sha256=a.PRODUCER_SHA)
        finals.append(dict(schema='z1_thirty_slot020',status='COMPLETE',error=None,manifest_sha256=a.PRODUCER_SHA,
            job_id=a.PRODUCER_JOBS[slot],private_peak_samples={},slot=slot,completed=[c['index'] for c in group],artifacts=seal))
    return [f['artifacts'] for f in finals],completions,finals

class ProducerTests(unittest.TestCase):
    def api(self):
        self.assertIsNotNone(importlib.util.find_spec('z1_thirty_evaluation023.producer'),'file-only producer binder missing')
        from z1_thirty_evaluation023 import producer
        return producer

    def test_join_requires_all_nine_and_exact_all_thirty_seals(self):
        p=self.api();seals,completions,finals=fixture()
        self.assertEqual(len(p.join_completed_producer(PRODUCER,seals,completions,finals)),30)
        for bad in (seals[:-1],seals+[seals[-1]]):
            with self.assertRaises(ValueError):p.join_completed_producer(PRODUCER,bad,completions,finals)
        for location in ('status','job_id','artifacts'):
            changed=copy.deepcopy(finals);changed[0][location]='wrong'
            with self.assertRaises(ValueError):p.join_completed_producer(PRODUCER,seals,completions,changed)
        changed=copy.deepcopy(completions);changed[4]['artifacts']['checkpoints']['99']['checkpoint']['sha256']='c'*64
        with self.assertRaises(ValueError):p.join_completed_producer(PRODUCER,seals,changed,finals)

    def test_join_rejects_scope_and_clock_drift(self):
        p=self.api();seals,completions,finals=fixture()
        altered=copy.deepcopy(PRODUCER);altered['cells'][0]['training_cell']['updates']=100
        with self.assertRaises(ValueError):p.join_completed_producer(altered,seals,completions,finals)
        seals[0]['cells'][0]['common_step_counter']=2400
        with self.assertRaises(ValueError):p.join_completed_producer(PRODUCER,seals,completions,finals)

    def test_resolved_mapping_never_authorizes_or_fakes_checkpoint_hash(self):
        p=self.api();seals,completions,finals=fixture();bycell=p.join_completed_producer(PRODUCER,seals,completions,finals)
        resolved=p.resolve_case_references(bycell)
        self.assertEqual(len(resolved),60)
        self.assertEqual(resolved[0]['checkpoint']['sha256'],'a'*64)
        self.assertEqual(resolved[1]['descriptor']['expected_common_step_counter'],12000)
        self.assertNotIn('authority',resolved[0])
        changed=copy.deepcopy(bycell);changed[0]['checkpoints']['99']['checkpoint']['path']=changed[0]['checkpoints']['499']['checkpoint']['path']
        with self.assertRaises(ValueError):p.resolve_case_references(changed)
        changed=copy.deepcopy(bycell);changed[0]['checkpoints']['99']['checkpoint']['sha256']=a.DEFERRED
        with self.assertRaises(ValueError):p.resolve_case_references(changed)

if __name__=='__main__':unittest.main()
