"""Pure Task3 gates; imported numeric fixtures never construct a model."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT.parents[1]
sys.path.insert(0,str(ROOT))
import journal

class ClosureTests(unittest.TestCase):
    def test_distinct_raw_bound_and_typed_remote_reference(self):
        import reviews
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'raw.json';p.write_bytes(b' '+b' '*1453880+b'{}')
            self.assertEqual(reviews.read_json(p),{})
            with self.assertRaises(journal.Hold):journal.read_file(p)
        with self.assertRaises(ValueError):reviews.operative_path('/Users/operator/run.py')
        with self.assertRaises(ValueError):reviews.operative_path('/cephhome/eunikhilr/../foreign')
    def test_exact_science_population(self):
        import reviews
        good={'scope':'science160','attempts':160,'cases':list(reviews.CASES),'evaluation_seed':20261041}
        self.assertEqual(reviews.validate_scope(good),list(reviews.CASES))
        for changes in ({'attempts':32},{'cases':list(reviews.CASES)[:-1]},{'evaluation_seed':2026101602}):
            with self.assertRaises(ValueError):reviews.validate_scope(dict(good,**changes))
    def test_metrics_keep_unsafe_and_literal_inclusive_sample(self):
        import reviews
        trace={'qvel':{'values':[0.]*881*6},'rolling':{'values':[0.]*881*6},'pulse':{'values':[0.]*881*6},'sample_index':{'values':list(range(40,921))}}
        trace['qvel']['values'][800*6]=4.
        short=reviews.metrics(trace,0,0,800,'velocity',0)
        inclusive=reviews.metrics(trace,0,0,801,'velocity',0)
        self.assertEqual(short['exceedance_samples'],0)
        self.assertEqual(inclusive['first_count_including_onset'],801)
        self.assertEqual(inclusive['first_absolute_sample_index'],840)
        self.assertLess(inclusive['minimum_margin'],0)
    def test_arbitrary_review_pass_is_not_computation(self):
        import reviews
        with self.assertRaises(ValueError):reviews.verify_computation({'status':'PASS'},{'status':'PASS'})
    def test_first_anchor_constants_and_no_index_zero(self):
        import phases
        self.assertEqual(phases.FIRST['job_id'],'48670474')
        self.assertEqual(phases.INDICES['remaining'],[3,6,9,12,15])
        self.assertEqual(len(phases.INDICES['science']),12)
        self.assertNotIn(0,sum(phases.INDICES.values(),[]))

class RecordedCaseTests(unittest.TestCase):
    def test_actual_npz_five_original_cases160_unsafe_and_misses(self):
        import reviews
        from recorded_fixture import fixture,factory
        with tempfile.TemporaryDirectory() as d:
            req,intent,reports=fixture(Path(d).resolve(),science=True,miss=True,arm='extended200')
            root=Path(req['raw_root']);before=reviews.inventory(root)
            results=[reviews.audit_case(factory.w,intent,root,case,report) for case,report in zip(reviews.CASES,reports)]
            self.assertEqual(sum(len(r['starts']) for r in results),160)
            self.assertEqual(sum(row['classification']=='NO_CONTACT_TIMEOUT' for r in results for row in r['starts']),5)
            self.assertEqual(results[0]['starts'][0]['native_count'],841)
            self.assertIsNone(results[0]['starts'][31]['depth200_m'])
            reviews.unchanged(root,before)
    def test_missing801_and_source_link_and_parity_fail(self):
        import reviews
        from recorded_fixture import fixture,factory,put
        with tempfile.TemporaryDirectory() as d:
            req,intent,reports=fixture(Path(d).resolve());root=Path(req['raw_root']);case=root/'original-route+1'
            obs=json.loads((case/'observer-records.json').read_text());saved=json.loads(json.dumps(obs))
            obs[0]['literal_depth']['200ms']['complete']=False;put(case/'observer-records.json',obs)
            with self.assertRaisesRegex(ValueError,'endpoint'):reviews.audit_case(factory.w,intent,root,'original-route+1',reports[0])
            put(case/'observer-records.json',saved)
            saved[0]['contact_0_50ms']['joint_velocity_peak_rad_s'][0]=0.;put(case/'observer-records.json',saved)
            with self.assertRaisesRegex(ValueError,'parity'):reviews.audit_case(factory.w,intent,root,'original-route+1',reports[0])
    def test_streamed_lossless_rows_preserve_null_denominators(self):
        import csv,gzip,threading,time
        import measurements,reviews
        from recorded_fixture import fixture,factory
        with tempfile.TemporaryDirectory() as d:
            base=Path(d).resolve();req,intent,reports=fixture(base,miss=True);root=Path(req['raw_root'])
            result=reviews.audit_case(factory.w,intent,root,'original-route+1',reports[0])
            output=base/'tables';output.mkdir();sizes=[]
            shard=measurements.case_shard(output,'original-route+1',result,{},sizes.append,dict(stop=threading.Event(),deadline=time.monotonic()+30))
            with gzip.open(shard['windows']['path'],'rt') as f:rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),3840);self.assertEqual(shard['denominators'],dict(all_first_episodes=32,contact_801=31,genuine_no_contact=1,unknown=0))
            self.assertTrue(all(r['peak']=='null' and r['missing_reason']=='NO_CONTACT_TIMEOUT' for r in rows if r['world_id']=='31'))
            unsafe=next(r for r in rows if r['world_id']=='0' and r['channel']=='velocity' and r['joint']=='1' and r['window']=='authoritative_0_200ms_inclusive')
            self.assertEqual(float(unsafe['peak']),4.);self.assertTrue(sizes)

class GeometryTests(unittest.TestCase):
    def test_actual_recorded_geometry_requires_exact_pose_and_no_reset_contact(self):
        import reviews
        pose=dict(requested_head_m=[0.,0.,0.],nail_m=[0.,0.,.1],requested_orientation_matrix=[[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]],executed_joint_positions_rad=[0.]*6)
        rows=[dict(world=i,coordinate_frame='fixed_scene_native_world',scene_grid_origin_applied=False,head_world_m=[0.,0.,0.],head_local_m=[0.,0.,0.],site_quaternion_wxyz=[1.,0.,0.,0.],joint_positions_rad=[0.]*6,joint_velocities_rad_s=[0.]*6,nail_world_m=[0.,0.,.1],reference_head0_w=[0.,0.,0.],reference_target_w=[0.,0.,.08],position_residual_m=0.,orientation_residual_rad=0.,reset_contact=False) for i in range(32)]
        reviews.audit_geometry(pose,rows)
        rows[0]['reset_contact']=True
        with self.assertRaises(ValueError):reviews.audit_geometry(pose,rows)
        rows[0]['reset_contact']=False;rows[0]['joint_positions_rad'][0]=1e-10
        with self.assertRaises(ValueError):reviews.audit_geometry(pose,rows)

class RuntimeTests(unittest.TestCase):
    def test_real_consumer_runtime_inventory_and_five_case_computation(self):
        import reviews,threading,time
        from recorded_fixture import runtime_fixture,factory
        with tempfile.TemporaryDirectory() as d:
            req,intent,slot,c=runtime_fixture(Path(d).resolve(),science=True,miss=True)
            emitted=[]
            result=reviews.review_recorded(factory.w,c,intent,req['raw_root'],slot,dict(job_id='123'),lambda case,result:emitted.append((case,len(result['starts']))) or {'path':'/synthetic/'+case,'sha256':'f'*64},dict(stop=threading.Event(),deadline=time.monotonic()+30))
            self.assertEqual(sum(n for _,n in emitted),160);self.assertTrue(all(result['checks'].values()))
            self.assertEqual(len(result['classifications']),5)
            for kind,review in reviews.promoted_reviews(result).items():reviews.verify_computation(review,result)
    def test_changed_source_runtime_and_unproven_finite_are_rejected(self):
        import reviews
        from recorded_fixture import runtime_fixture,factory,put
        for fault in ('source','runtime','finite'):
            with self.subTest(fault=fault),tempfile.TemporaryDirectory() as d:
                req,intent,slot,c=runtime_fixture(Path(d).resolve());root=Path(req['raw_root'])
                if fault in ('source','runtime'):Path(intent[fault+'_files'][0]['path']).write_text('changed')
                else:
                    training=json.loads((root/'training-audit.json').read_text());training['finite_checkpoint']=False;put(root/'training-audit.json',training)
                with self.assertRaises(ValueError):reviews.audit_runtime(factory.w,c,intent,root,slot,dict(job_id='123'))

class PhaseStateTests(unittest.TestCase):
    def test_only_current_slot_absence_does_not_touch_consumed_roots(self):
        import phases
        from unittest.mock import patch
        from recorded_fixture import load,REPO
        with tempfile.TemporaryDirectory() as d:
            base=Path(d).resolve();source=(REPO/'scripts/vega_autonomous_successor005/reservation.py').read_text().replace(phases.CPU_ROOT,str(base/'cpu'))
            r=types.ModuleType('fixture_rows');exec(compile(source,'fixture-reservation','exec'),r.__dict__)
            adapter=object.__new__(phases.PhaseAdapter);adapter.r=r
            rows=r.indexed_rows();slots=[]
            for i,row in enumerate(rows):slots.append(dict(intent=dict(output_root=row['run_root'],claim_path=str(base/'claims'/('slot%d.json'%i))),private_root=row['private_root']))
            manifest={'slots':slots};consumed=Path(rows[3]['run_root']);consumed.mkdir(parents=True);(consumed/'original').write_bytes(b'immutable prior evidence')
            with patch.object(phases,'CLAIM_ROOT',str(base/'claims')):
                adapter._absence(manifest,6)
                with self.assertRaises(ValueError):adapter._absence(manifest,3)
                with self.assertRaises(ValueError):adapter._absence(manifest,0)
            self.assertEqual((consumed/'original').read_bytes(),b'immutable prior evidence')
    def test_prepare_once_rejects_repeat_before_any_publication(self):
        import phases,threading,time
        adapter=object.__new__(phases.PhaseAdapter);adapter.prepared={'remaining':{}}
        with self.assertRaisesRegex(ValueError,'exactly once'):adapter.prepare_once('remaining',dict(stop=threading.Event(),deadline=time.monotonic()+5))
    def test_wrong_immutable_first_seal_and_root_rejected(self):
        import phases
        from unittest.mock import patch
        adapter=object.__new__(phases.PhaseAdapter);adapter.seals={0:dict(path=phases.FIRST_SEAL,sha256='0'*64)}
        with self.assertRaisesRegex(ValueError,'first seal'):adapter.first_anchor({})
        adapter.seals={0:dict(path=phases.FIRST_SEAL,sha256=phases.FIRST['seal_sha256'])}
        with patch.object(phases.rv,'json_ref',return_value=dict(raw_root='/foreign',raw_tree_sha256=phases.FIRST['raw_tree_sha256'])):
            with self.assertRaisesRegex(ValueError,'first root'):adapter.first_anchor({})
    def test_science_completion_cannot_drop_slot_or_supply_pass_only(self):
        import phases,threading,time
        adapter=object.__new__(phases.PhaseAdapter);adapter.results={i:{'status':'PASS'} for i in phases.INDICES['science']}
        with self.assertRaises((ValueError,KeyError)):adapter.phase_complete('science',dict(stop=threading.Event(),deadline=time.monotonic()+5))

class AdditionalRecordedTests(unittest.TestCase):
    def test_native800_does_not_change_common_collector_required200(self):
        import reviews
        from recorded_fixture import fixture,factory,put
        with tempfile.TemporaryDirectory() as d:
            req,intent,reports=fixture(Path(d).resolve(),arm='extended200');root=Path(req['raw_root']);p=root/'original-route+1/native-boundary-records.json'
            rows=json.loads(p.read_text());rows[0]['native']['snapshot']['common_window']['required_samples']=800;put(p,rows)
            with self.assertRaisesRegex(ValueError,'collector'):reviews.audit_case(factory.w,intent,root,'original-route+1',reports[0])
    def test_own_measured_reviews_validate_with_actual_unchanged86_and565(self):
        import reviews,threading,time
        from recorded_fixture import runtime_fixture,factory,put,ref
        with tempfile.TemporaryDirectory() as d:
            base=Path(d).resolve();req,intent,slot,c=runtime_fixture(base,miss=True);root=Path(req['raw_root']);out=base/'measured';out.mkdir()
            computation=reviews.review_recorded(factory.w,c,intent,root,slot,dict(job_id='123'),lambda case,result:put(out/(case+'.json'),dict(classifications=result['classifications'])),dict(stop=threading.Event(),deadline=time.monotonic()+30))
            request=dict(schema='z1_own_cpu32_seal_request_v1',intent=ref(root/'intent.json'),raw_root=str(root),seal_output=str(out/'seal.json'))
            # This test targets the unchanged consumers. Full independently
            # verified005 backup proof is tested separately by test_proof_chain.
            members=factory.w.inventory(root)
            request['independent_backup']=put(out/'synthetic-backup.json',dict(status='PASS',independent_readback='PASS',policy=intent['policy'],members=members,tree_sha256=factory.w.tree_digest(members),fixture_only=True))
            for kind,value in reviews.promoted_reviews(computation).items():request[kind+'_review']=put(out/(kind+'.json'),value)
            sealed=factory.w.build(request);c.verify_qualification(intent,{k:sealed[k] for k in ('path','sha256')})
            value=json.loads(Path(sealed['path']).read_text());self.assertEqual(value['denominators'],dict(all_first_episodes=32,contact_801=31,genuine_no_contact=1))
