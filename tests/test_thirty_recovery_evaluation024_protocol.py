"""File-only mixedE contract tests; no physics or checkpoint load."""
from pathlib import Path
import sys
import copy
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from z1_thirty_recovery_evaluation024 import release as a,producer as p
from z1_training_recovery024 import release as tr,producers as tp
from z1_thirty_recovery_evaluation024.files import digest

@pytest.fixture
def recovery():
 d=ROOT/'.superpowers/sdd'
 return tr.build_release((d/'2026-10-30-z1-training-cache-repair022/release-manifest.json').read_bytes(),(d/'2026-10-31-z1-training-evaluation-goal023/failure-investigation024/operations-recovery-inventory024.json').read_bytes())

def test_closed_mixed_matrix():
 cases=a.expected_cases()
 assert len(cases)==60
 for i,c in enumerate(cases):
  cell=i//2
  assert c['checkpoint_label']==(99 if i%2==0 else 499)
  assert c['expected_common_step_counter']==(2400 if i%2==0 else 12000)
  assert c['contexts']==32 and c['output'].startswith(a.ROOT+'/')
  old=cell in (0,12,16,20)
  assert c['checkpoint_path'].startswith((a.PRODUCER_ROOT if old else a.RECOVERY_ROOT)+'/')

def test_actual_execution_identity(recovery):
 for i in range(30):
  assert p.training_manifest_sha(recovery,i)==digest(tp.execution_contract(recovery,i))
 assert p.training_manifest_sha(recovery,0)==a.PRODUCER_SHA
 assert p.training_manifest_sha(recovery,1)!=a.PRODUCER_SHA

def test_release_binds_new_root_and_package():
 ref=dict(path=a.RECOVERY_ROOT+'/release.json',size=123,sha256='a'*64)
 r=a.build_release({'release.py':'b'*64},ref,{'worker.py':'c'*64},dict(ref,path=a.RECOVERY_ROOT+'/grant.json'))
 a.validate_release(r)
 r['recovery_release']['sha256']='d'*64
 assert a.validate_release(r) # new proposal remains possible; actual grant binds digest
 r['cases'][2]['checkpoint_path']=r['cases'][0]['checkpoint_path']
 with pytest.raises(ValueError):a.validate_release(r)

@pytest.fixture
def lineage_fixture(recovery):
 def make(i):
  d=a.case_for_index(2*i)
  seal=dict(index=i,training_cell=d['training_cell'],updates=500,common_step_counter=12000)
  old=i in (0,12,16,20);slot=d['training_slot']
  ref=lambda path:dict(path=path,size=123,sha256='a'*64)
  from z1_training_recovery024.worker import OLD_FAILED_SLOT_REFS
  line=dict(category=recovery['cells'][i]['category'],training_manifest_sha256=p.training_manifest_sha(recovery,i),recovery_release_sha256=digest(recovery),old_failed_slot_final=copy.deepcopy(OLD_FAILED_SLOT_REFS[slot]) if old else None)
  binding=dict(descriptor=d,producer_lineage=line,completion=ref(d['producer_cell_final']),slot_final=ref(d['producer_slot_final']))
  binding.update(checkpoint=ref(d['checkpoint_path']),live=ref(d['checkpoint_live_receipt']),initial=ref(d['producer_case_output']+'/initial-state.json'))
  seal.update(checkpoints={str(d['checkpoint_label']):dict(checkpoint=copy.deepcopy(binding['checkpoint']),live=copy.deepcopy(binding['live']))},files=dict(initial=copy.deepcopy(binding['initial'])))
  mixed=dict(slot=slot,trained_here=[c['index'] for c in tp.fresh_cells(recovery,slot)],retained_verified=[c['index'] for c in recovery['cells'] if c['slot']==slot and c['category']=='retained_completed'],cells=[dict(artifacts=seal)])
  final=dict(mixed,schema='z1_recovery_slot_final024',status='COMPLETE_MIXED_PRODUCERS',release_sha256=digest(recovery),grant_sha256='d'*64,retry=False,allocation=dict(slurm_job_id='123'))
  resolved=dict(recovery_grant_sha256='d'*64,cell_seals={i:seal},slot_seals=[mixed]*9,slot_finals=[copy.deepcopy(final) for _ in range(9)],producer_jobs=['123']*9)
  complete=(dict(status='COMPLETE',index=i,manifest_sha256=a.PRODUCER_SHA,artifacts=seal) if old else dict(schema='z1_recovery_train_complete024',status='COMPLETE',index=i,release_sha256=digest(recovery),execution_contract_sha256=line['training_manifest_sha256'],artifacts=seal))
  files={d['producer_cell_final']:complete,d['producer_slot_final']:final}
  if old:files[line['old_failed_slot_final']['path']]=dict(schema='z1_thirty_slot020',status='FAILED_NO_RETRY',manifest_sha256=a.PRODUCER_SHA,slot=slot,job_id=a.PRODUCER_JOBS[slot])
  def verify(ref,*,expected_path):
   if ref['path']!=expected_path:raise ValueError('wrong actual path')
  return binding,resolved,files,verify
 return make

@pytest.mark.parametrize('i',[0,12,16,20,1,4,8,13,17,21,24,29])
def test_retained_failed_valid_and_fresh_schema(recovery,lineage_fixture,i):
 b,r,files,v=lineage_fixture(i)
 assert p.verify_binding_lineage(b,r,recovery,read=files.__getitem__,verify=v)==b

@pytest.mark.parametrize('kind',['wrongexecution','oldcomplete','newseal','allocation','oldjob','wrongoldstatus','wrongpath'])
def test_mixed_lineage_tamper_refused(recovery,lineage_fixture,kind):
 i=1 if kind in ('wrongexecution','oldcomplete') else 0
 b,r,files,v=lineage_fixture(i);d=b['descriptor']
 if kind=='wrongexecution':b['producer_lineage']['training_manifest_sha256']=a.PRODUCER_SHA
 elif kind=='oldcomplete':
  files[d['producer_cell_final']]=dict(status='COMPLETE',index=i,manifest_sha256=a.PRODUCER_SHA,artifacts=r['cell_seals'][i])
 elif kind=='newseal':
  files[d['producer_slot_final']]['cells']=[]
  r['slot_finals'][0]=copy.deepcopy(files[d['producer_slot_final']])
 elif kind=='allocation':
  files[d['producer_slot_final']]['allocation']['slurm_job_id']='987'
  r['slot_finals'][0]=copy.deepcopy(files[d['producer_slot_final']])
 elif kind=='oldjob':files[b['producer_lineage']['old_failed_slot_final']['path']]['job_id']='987'
 elif kind=='wrongoldstatus':files[b['producer_lineage']['old_failed_slot_final']['path']]['status']='COMPLETE'
 else:b['completion']['path']='/wrong/path'
 with pytest.raises(ValueError):p.verify_binding_lineage(b,r,recovery,read=files.__getitem__,verify=v)

def test_policy_record_uses_actual_selected_training_digest(recovery):
 from z1_thirty_recovery_evaluation024 import records
 for i in (0,1,12,24,29):
  d=a.case_for_index(2*i);initial=recovery['inventory']['cells'][i].get('initial')
  # Only actual captured old initial contracts are used; no synthesized plant.
  if initial is None or 'value' not in initial:continue
  binding=dict(descriptor=d,checkpoint=dict(path=d['checkpoint_path'],sha256='b'*64),completion=dict(sha256='c'*64),impact_speed_contract=initial['value']['contract'],producer_lineage=dict(training_manifest_sha256=p.training_manifest_sha(recovery,i)))
  record=records.record_for_binding(binding,digest(recovery['source_files']))
  assert record['training_manifest_sha256']==p.training_manifest_sha(recovery,i)
  assert record['common_step_counter']==2400
  if i==1:
   binding['producer_lineage']['training_manifest_sha256']=a.PRODUCER_SHA
   with pytest.raises(ValueError,match='fresh training'):
    records.record_for_binding(binding,digest(recovery['source_files']))
  if i==0:
   record['training_manifest_sha256']='a'*64
   with pytest.raises(ValueError):records.validate_record(record)


def test_evaluation_compiler_identity_distinct_from_fresh_training(recovery,monkeypatch):
 from scripts.z1_timing_noise020 import compiler
 original=recovery['original_release'];private=Path('/tmp/eval024-private')
 receipt=dict(schema='z1_warp_compiler_options022',manifest_sha256=digest(original),compiler_policy_sha256=digest(original['compiler_policy']),case='eval-002',private=str(private),kernel_cache_dir=str(private/'cache/warp'),kernel_cache_version=compiler.KERNEL_CACHE_VERSION,initial_use_precompiled_headers=True,use_precompiled_headers=False,runtime_origins={path:path for path in compiler.RUNTIME_FILES},phase='BEFORE_SCIENTIFIC_IMPORTS_AND_WARP_INITIALIZATION')
 monkeypatch.setattr(compiler.a,'read_json',lambda *args,**kwargs:receipt)
 compiler.verify_receipt(original,'eval-002',Path('/tmp/eval024-output'),private)
 receipt['manifest_sha256']=p.training_manifest_sha(recovery,1)
 with pytest.raises(ValueError,match='receipt differs'):
  compiler.verify_receipt(original,'eval-002',Path('/tmp/eval024-output'),private)

def test_science_matrix_and_vendors_unchanged():
 import json,hashlib
 old=ROOT/'scripts/z1_thirty_evaluation023';new=ROOT/'scripts/z1_thirty_recovery_evaluation024'
 original=json.loads((old/'matrix.json').read_bytes())
 for c,before in zip(a.expected_cases(),original):
  for key in ('index','training_cell','training_cell_index','training_family','training_slot','checkpoint_label','contexts','updates_completed','expected_common_step_counter'):
   assert c[key]==before[key]
 assert (new/'identities.json').read_bytes()==(old/'identities.json').read_bytes()
 pins=json.loads((old/'COPIED-SOURCES023.json').read_bytes())
 assert len(pins)==25
 for name,ref in pins.items():
  assert hashlib.sha256((new/'vendor'/name).read_bytes()).hexdigest()==ref['sha256']


@pytest.mark.parametrize('field',['checkpoint','live','initial'])
def test_selected_reference_must_equal_recomputed_training_seal(recovery,lineage_fixture,field):
 b,r,files,v=lineage_fixture(1)
 # Correct path; self-consistent changed metadata must still fail sealed join.
 b[field]['sha256']='b'*64;b[field]['size']+=1
 with pytest.raises(ValueError,match='sealed.*reference'):
  p.verify_binding_lineage(b,r,recovery,read=files.__getitem__,verify=v)


@pytest.mark.parametrize('field,value',[('schema','other'),('grant_sha256','0'*64),('retry',True),('slot',8)])
def test_actual_terminal_proof_bound_to_training_issuance(recovery,lineage_fixture,field,value):
 b,r,files,v=lineage_fixture(1)
 final=files[b['slot_final']['path']];final[field]=value
 r['slot_finals'][0]=copy.deepcopy(final)
 if field=='slot':r['slot_seals'][0]['slot']=value
 with pytest.raises(ValueError,match='mixed slot final identity'):
  p.verify_binding_lineage(b,r,recovery,read=files.__getitem__,verify=v)


def test_all60_descriptors_join_independent_closed_recovery_constructor(recovery):
 p.validate_recovery_matrix(recovery)
 changed=copy.deepcopy(recovery);changed['cells'][1]['output']=changed['cells'][0]['output']
 with pytest.raises(ValueError,match='descriptor.*recovery'):
  p.validate_recovery_matrix(changed)


@pytest.mark.parametrize('tamper',['none','files','root','disk'])
def test_historical_training_grant_joins_executed_package_map(tmp_path,monkeypatch,tamper):
 from z1_training_recovery024 import operations as training_ops
 from z1_thirty_recovery_evaluation024.files import reference,write_once,sha_file
 root=tmp_path/'training';root.mkdir();package=root/'package/z1_training_recovery024';package.mkdir(parents=True)
 (package/'operations.py').write_bytes(b'pure fixture source, never executed')
 pins={'operations.py':sha_file(package/'operations.py')}
 manifest=dict(schema='z1_training_recovery_package024',root=str(package),files=pins)
 if tamper=='root':manifest['root']=str(tmp_path/'other')
 manifest_path=root/'package-manifest.json';write_once(manifest_path,manifest)
 grant=dict(issued_epoch=10,package_manifest_ref=reference(manifest_path))
 grant_path=root/'grant.json';write_once(grant_path,grant)
 release=dict(recovery_grant=reference(grant_path),recovery_package_root=str(package),recovery_package_files=dict(pins))
 if tamper=='files':release['recovery_package_files']['operations.py']='0'*64
 if tamper=='disk':(package/'operations.py').write_bytes(b'changed actual source')
 monkeypatch.setattr(a,'RECOVERY_ROOT',str(root))
 monkeypatch.setattr(training_ops,'PACKAGE',str(package))
 monkeypatch.setattr(training_ops,'__file__',str(package/'operations.py'))
 checks=[]
 monkeypatch.setattr(training_ops,'validate_grant',lambda r,g,*,now:checks.append(('historical',now)))
 real=training_ops.verify_package
 def actual_package(g):checks.append(('package',None));return real(g)
 monkeypatch.setattr(training_ops,'verify_package',actual_package)
 if tamper=='none':
  assert p.verified_recovery_grant(release,{})==grant
  assert checks==[('historical',10),('package',None)]
 else:
  with pytest.raises(ValueError,match='package'):
   p.verified_recovery_grant(release,{})
