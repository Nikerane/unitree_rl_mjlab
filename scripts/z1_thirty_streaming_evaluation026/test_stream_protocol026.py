"""Pure protocol regressions: no physics, checkpoints, scheduler or authority."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from . import release as a,case_proof as p
from .files import canonical,digest,reference


def snapshot(state='RUNNING'):
    end='Unknown' if state=='RUNNING' else '2026-10-31T09:00:00'
    return dict(schema='z1_actual_slurm_snapshot026',version=p.SACCT_VERSION,argv=['/usr/bin/env','TZ=UTC',p.SACCT,'-X','-n','-P','-j','123','--format='+','.join(p.FIELDS)],
        stdout=f'123|{state}|0:0|2026-10-31T00:00:00|{end}|540|4|cpu=4,mem=32G,node=1,gres/gpu=1|gn01|\n',stderr='',observed_epoch=p.utc_epoch('2026-10-31T10:00:00'))


def test_exact_partition_and_fresh_paths():
    assert len(a.EARLY_CELLS)==10 and len(a.LATE_CELLS)==20
    assert set(a.EARLY_INDICES).isdisjoint(a.LATE_INDICES)
    assert sorted(a.EARLY_INDICES+a.LATE_INDICES)==list(range(60))
    cases=a.expected_cases()
    assert sum(c['contexts']for c in cases)==1920
    for i,c in enumerate(cases):
        assert c['index']==i and c['training_cell_index']==i//2
        assert a.phase_for_index(i)==('early' if i//2 in a.EARLY_CELLS else 'late')
        for key in ('claim','output','private'):assert c[key].startswith(a.ROOT+'/')
    assert len({c['claim']for c in cases})==60


@pytest.mark.parametrize('index',[-1,60,True,0.0,'0'])
def test_invalid_global_index(index):
    with pytest.raises(ValueError):a.phase_for_index(index)


def test_running_remains_running_and_scheduled_window():
    clock=p.validate_snapshot(snapshot(),'123')
    assert clock['row']['State']=='RUNNING'
    assert clock['scheduled_end_epoch']-clock['start_epoch']==32400
    with pytest.raises(ValueError):p.validate_snapshot(snapshot(),'123',terminal=True)


def test_completed_actual_finish_is_not_scheduled_end():
    x=snapshot('COMPLETED');x['stdout']=x['stdout'].replace('2026-10-31T09:00:00','2026-10-31T06:00:00')
    clock=p.validate_snapshot(x,'123',terminal=True)
    assert clock['scheduled_end_epoch']==p.utc_epoch('2026-10-31T09:00:00')
    assert clock['row']['End']=='2026-10-31T06:00:00'


@pytest.mark.parametrize('old,new',[
    ('123|RUNNING','124|RUNNING'),('RUNNING','FAILED'),('RUNNING','PENDING'),
    ('|0:0|','|1:0|'),('|540|','|539|'),('|4|cpu','|8|cpu'),
    ('mem=32G','mem=8G'),('gres/gpu=1','gres/gpu=2'),('gn01','cn0001'),
    ('Unknown','2026-10-31T09:00:00')])
def test_reject_unallocated_failed_or_wrong_resources(old,new):
    x=snapshot();x['stdout']=x['stdout'].replace(old,new)
    with pytest.raises(ValueError):p.validate_snapshot(x,'123')


def test_require_raw_actual_single_row_and_utc_command():
    x=snapshot();x['stdout']+=x['stdout']
    with pytest.raises(ValueError):p.validate_snapshot(x,'123')
    x=snapshot();x['argv'][1]='TZ=Europe/Berlin'
    with pytest.raises(ValueError):p.validate_snapshot(x,'123')


@pytest.fixture
def context(tmp_path,monkeypatch):
    monkeypatch.setattr(a,'RECOVERY_ROOT',str(tmp_path))
    recovery={'cells':[{'slot':0}]};grant={'issued_epoch':p.utc_epoch('2026-10-30T23:00:00'),'expires_epoch':p.utc_epoch('2026-11-01T00:00:00')}
    parent={'pid':20,'startticks':'1234','argv':['python','worker','--slot','0']}
    allocation={'slurm_job_id':'123','gpu_uuid':'GPU-00000000-0000-0000-0000-000000000001','cuda_visible_devices':'0','hostname':'gn01'}
    claim=dict(schema='z1_recovery_slot_claim024',release_sha256=digest(recovery),grant_sha256=digest(grant),parent=parent,allocation=allocation,
        issued_epoch=p.utc_epoch('2026-10-31T00:01:00'),nonce='12345678123456781234567812345678')
    path=tmp_path/'claims'/'slot-0.json';path.parent.mkdir();path.write_bytes(canonical(claim))
    terminal={'finished_epoch':p.utc_epoch('2026-10-31T02:00:00')}
    return recovery,grant,reference(path),claim,terminal,snapshot(),SimpleNamespace(parent_command=lambda slot:parent['argv'])


def test_completed_case_envelope_does_not_claim_slot_completion(context):
    r,g,ref,claim,t,s,o=context
    envelope=p.completed_case_context(r,g,0,ref,claim,t,s,o)
    assert set(envelope)=={'parent','allocation','started_epoch','finished_epoch','claim_ref','slurm_end_epoch'}
    assert 'status'not in envelope and 'schema'not in envelope
    assert envelope['slurm_end_epoch']==p.utc_epoch('2026-10-31T09:00:00')


@pytest.mark.parametrize('mutate',[
    lambda c:c.update(schema='fake'),lambda c:c.update(grant_sha256='0'*64),
    lambda c:c.update(nonce='bad'),lambda c:c['parent'].update(argv=['different']),
    lambda c:c['allocation'].update(hostname='gn02'),lambda c:c.update(issued_epoch=0)])
def test_actual_claim_must_match_exclusive_ref(context,mutate):
    r,g,ref,claim,t,s,o=context;mutate(claim)
    with pytest.raises(ValueError):p.completed_case_context(r,g,0,ref,claim,t,s,o)


def test_actual_end_and_observation_bound_case_finish(context):
    r,g,ref,claim,t,s,o=context
    t['finished_epoch']=p.utc_epoch('2026-10-31T10:00:01')
    with pytest.raises(ValueError):p.completed_case_context(r,g,0,ref,claim,t,s,o)
    t['finished_epoch']=p.utc_epoch('2026-10-31T02:00:00')
    s['stdout']=s['stdout'].replace('RUNNING','COMPLETED').replace('Unknown','2026-10-31T01:00:00')
    with pytest.raises(ValueError):p.completed_case_context(r,g,0,ref,claim,t,s,o)


def test_release_requires_concrete_transfer_and_exact_grant_schema():
    ref=lambda path:dict(path=path,size=1,sha256='0'*64)
    args=({'x.py':'0'*64},ref(a.RECOVERY_ROOT+'/release.json'),{'x.py':'0'*64},ref(a.RECOVERY_ROOT+'/grant.json'))
    release=a.build_release(*args,ref(a.ROOT+'/ownership-transfer.json'))
    a.validate_release(release)
    grant=dict(schema='z1_thirty_streaming_evaluation_grant026',owner='root',scope='evaluation60_bank32',release_sha256=digest(release),issued_epoch=1,expires_epoch=100)
    a.validate_grant(release,grant,now=2)
    with pytest.raises(ValueError):a.build_release(*args,ref(a.PARENT_ROOT+'/ownership-transfer.json'))
    grant['schema']='z1_thirty_recovery_evaluation_grant024'
    with pytest.raises(ValueError):a.validate_grant(release,grant,now=2)


def binding_scope(cell=1):
    cases=[None]*60
    for i in (2*cell,2*cell+1):cases[i]={'descriptor':a.case_for_index(i)}
    return dict(cell_index=cell,phase=a.phase_for_cell(cell),cases=cases)


def test_per_cell_binding_keeps_global_index_and_never_fills_other_cells():
    from .producer import validate_cell_scope
    resolved=binding_scope()
    assert validate_cell_scope(resolved,2)==1 and validate_cell_scope(resolved,3)==1
    with pytest.raises(ValueError):validate_cell_scope(resolved,0)
    resolved['cases'][0]={}
    with pytest.raises(ValueError):validate_cell_scope(resolved,2)


@pytest.mark.parametrize('mutation',[
    lambda r:r['cases'].pop(),lambda r:r['cases'].__setitem__(2,None),
    lambda r:r.update(phase='late'),lambda r:r['cases'][2]['descriptor'].update(index=3)])
def test_reject_partial_or_reindexed_binding(mutation):
    from .producer import validate_cell_scope
    resolved=copy.deepcopy(binding_scope());mutation(resolved)
    with pytest.raises(ValueError):validate_cell_scope(resolved,2)


def ownership_fixture(tmp_path,monkeypatch):
    monkeypatch.setattr(a,'ROOT',str(tmp_path/'new'))
    monkeypatch.setattr(a,'PARENT_ROOT',str(tmp_path/'old'))
    jobs=['101','102','103','104']
    value=dict(schema='z1_evaluation_ownership_transfer025',owner='root',status='OLD_UNSTARTED_DAG_CANCELLED_ZERO_CLAIMS',
        old_root=a.PARENT_ROOT,new_root=a.PARENT_ROOT+'/stream025',full_case_count=60,full_nominal_starts=1920,
        old_artifacts_retained=True,training_unchanged=True,old_claim_count=0,old_output_count=0,old_private_count=0,
        old_job_ids=jobs,sacct=''.join(f'{j}|CANCELLED by 1|0:0|None|2026-10-31T10:43:37|0|None assigned\n'for j in jobs),
        cancellation_snapshots=[dict(job_id=j,scontrol=f'JobId={j} JobState=CANCELLED AllocTRES=(null) NodeList= Requeue=0 Restarts=0 RunTime=00:00:00 StartTime=2026-10-31T11:43:37')for j in jobs])
    path=Path(a.ROOT)/'ownership-transfer.json';path.parent.mkdir();path.write_bytes(canonical(value))
    return value,path


def test_actual_cancelled_never_allocated_proof_accepts_scontrol_cancel_stamp(tmp_path,monkeypatch):
    value,path=ownership_fixture(tmp_path,monkeypatch)
    assert p.verify_original_ownership025(value)==value


@pytest.mark.parametrize('mutation',[
    lambda x:x.update(old_claim_count=1),lambda x:x.update(old_artifacts_retained=False),
    lambda x:x.update(sacct=x['sacct'].replace('|None|','|2026-10-31T01:00:00|')),
    lambda x:x['cancellation_snapshots'][0].update(scontrol=x['cancellation_snapshots'][0]['scontrol'].replace('AllocTRES=(null)','AllocTRES=cpu=2'))])
def test_reject_nonexclusive_or_previously_allocated_ownership(tmp_path,monkeypatch,mutation):
    value,path=ownership_fixture(tmp_path,monkeypatch);mutation(value);path.write_bytes(canonical(value))
    with pytest.raises(ValueError):p.verify_original_ownership025(value)


def test_integration_selects_real_early_proof_without_slot_final():
    from .integration import selected_cell_binding
    resolved=copy.deepcopy(binding_scope())
    proof=dict(schema='z1_completed_case_proof026',kind='ACTUAL_CLOSED_CASE_NOT_SLOT_FINAL',index=1)
    resolved['case_proofs']={'1':proof}
    for i in (2,3):resolved['cases'][i]['case_proof']=proof
    assert selected_cell_binding(resolved,2)==resolved['cases'][2]
    assert selected_cell_binding(resolved,3)==resolved['cases'][3]
    with pytest.raises(ValueError):selected_cell_binding(resolved,0)
    resolved['cases'][2]['slot_final']={'status':'COMPLETE'}
    with pytest.raises(ValueError):selected_cell_binding(resolved,2)


def test_integration_rejects_proof_substitution():
    from .integration import selected_cell_binding
    resolved=copy.deepcopy(binding_scope())
    resolved['case_proofs']={'1':{'index':1}}
    resolved['cases'][2]['case_proof']={'index':2}
    with pytest.raises(ValueError):selected_cell_binding(resolved,2)


def test_exact_actual_vega_running_capture_without_trailing_pipe():
    x=snapshot();x['argv'][7]='49005023'
    x['stdout']=(Path(__file__).parent/'fixtures'/'running-sacct025.txt').read_text()
    clock=p.validate_snapshot(x,'49005023')
    assert clock['row']['State']=='RUNNING' and clock['row']['End']=='Unknown'
    assert clock['scheduled_end_epoch']==p.utc_epoch('2026-10-31T17:28:35')
    with pytest.raises(ValueError):p.validate_snapshot(x,'49005023',terminal=True)
    x['stdout']=x['stdout'].replace('RUNNING','COMPLETED')
    with pytest.raises(ValueError):p.validate_snapshot(x,'49005023',terminal=True)


def test_exact_actual_ownership_capture_is_preserved_and_validates(monkeypatch):
    fixture=Path(__file__).parent/'fixtures'/'ownership-transfer025.json'
    value=json.loads(fixture.read_bytes())
    # The deployed path is pinned by the release; redirect only file access in
    # this pure fixture test, leaving the actual captured contents untouched.
    ref=dict(reference(fixture.resolve()),path=a.ROOT+'/ownership-transfer.json')
    monkeypatch.setattr(p,'verify_ref',lambda actual,**kwargs: fixture)
    monkeypatch.setattr(p,'read_json',lambda path:value)
    assert p.verify_original_ownership025(value)==value
    assert all(' NodeList= NumNodes='in c['scontrol']for c in value['cancellation_snapshots'])


@pytest.mark.parametrize('status,index',[('FAIL',0),('PASS',1),('PASS',True)])
def test_fresh_proof_rejects_nonpass_or_wrong_cell_before_provenance(context,tmp_path,status,index):
    r,g,ref,claim,t,s,o=context
    r['cells'][0]['output']=str(tmp_path)
    terminal=dict(t,status=status,index=index)
    (tmp_path/'supervisor-terminal.json').write_bytes(canonical(terminal))
    worker=SimpleNamespace(o=o,validate_case_receipts=lambda *args:pytest.fail('invalid terminal reached R3 validation'))
    with pytest.raises(ValueError):p.fresh_case_proof(r,g,0,worker,None,snapshot=s)


def test_fresh_proof_delegates_durable_terminal_validation(context,tmp_path,monkeypatch):
    r,g,ref,claim,t,s,o=context;r['cells'][0]['output']=str(tmp_path)
    terminal=dict(t,status='PASS',index=0)
    (tmp_path/'supervisor-terminal.json').write_bytes(canonical(terminal))
    # Keep actual fixture slot claim context fixed; this test exercises the
    # delegation boundary, not a physical child or the model reader.
    monkeypatch.setattr(p,'completed_case_context',lambda *args: {'real_case_context':True})
    calls=[]
    def validate(*args):
        calls.append(args)
        raise ValueError('durable terminal commit absent')
    worker=SimpleNamespace(o=o,validate_case_receipts=validate)
    with pytest.raises(ValueError,match='durable terminal commit absent'):
        p.fresh_case_proof(r,g,0,worker,None,snapshot=s)
    assert len(calls)==1 and calls[0][2:5]==(0,0,None)
    assert calls[0][5]=={'real_case_context':True}


@pytest.fixture
def ownership026(monkeypatch):
    """Exact captured ownership/slurm data, with external ref IO substituted.

    The production verifier still performs actual byte/SHA verification. These
    tests isolate captured-format parsing and lineage/zero-start joins without
    accessing Vega or pretending the fixture metadata is runtime authority.
    """
    value=json.loads((Path(__file__).parent/'fixtures'/'ownership-transfer026.json').read_bytes())
    old=a.PARENT_ROOT+'/stream025'
    previous=dict(schema='z1_thirty_streaming_evaluation_release025',root=old,
        scope='evaluation60_bank32',case_count=60,ownership_ref=value['original_ownership_ref'])
    grant=dict(schema='z1_thirty_streaming_evaluation_grant025',owner='root',scope='evaluation60_bank32',release_sha256=digest(previous))
    closure=dict(schema='z1_thirty_evaluation_closure023',status='INCOMPLETE_NO_RETRY',release_sha256=digest(previous),grant_sha256=digest(grant),
        case_count=60,nominal_bank_starts=1920,passed_cases=0,passed_nominal_starts=0,full30_verified=False,
        outcomes=[dict(index=i,claim_consumed=False,file_audit=None)for i in range(60)])
    original=json.loads((Path(__file__).parent/'fixtures'/'ownership-transfer025.json').read_bytes())
    contents={a.ROOT+'/ownership-transfer.json':value,old+'/release.json':previous,old+'/grant.json':grant,
        old+'/closure.json':dict(closure,phase='final'),old+'/preliminary-closure.json':copy.deepcopy(dict(closure,phase='early')),
        old+'/ownership-transfer.json':original}
    refs=[]
    def verify(ref,*,expected_path=None,**kwargs):
        if expected_path is not None:
            if ref.get('path')!=str(expected_path):raise ValueError('fixture ref path differs')
        refs.append(ref);return Path(ref['path'])
    monkeypatch.setattr(p,'verify_ref',verify)
    monkeypatch.setattr(p,'read_json',lambda path:contents[str(path)])
    return value,contents,refs


def test_actual025_terminal_capture_accepts_allocated_failed_canary_without_fabricating_success(ownership026):
    value,contents,refs=ownership026
    assert p.verify_ownership({'ownership_ref':{'path':a.ROOT+'/ownership-transfer.json'}})==value
    assert len(refs)==6
    assert '|FAILED|1:0|'in value['sacct'] and '|COMPLETED|0:0|'in value['sacct']
    assert value['old_binding_count']==10 and value['scientific_starts_consumed']==0


@pytest.mark.parametrize('mutation',[
    lambda v,c:v.update(old_claim_count=1),lambda v,c:v.update(old_intent_count=1),
    lambda v,c:v.update(old_output_count=1),lambda v,c:v.update(old_private_count=1),
    lambda v,c:v.update(scientific_starts_consumed=32),lambda v,c:v.update(old_binding_count=9),
    lambda v,c:v.update(sacct=v['sacct'].replace('|FAILED|','|RUNNING|',1)),
    lambda v,c:v['old_job_snapshots'][1].update(scontrol=v['old_job_snapshots'][1]['scontrol'].replace('JobState=FAILED','JobState=RUNNING')),
    lambda v,c:c[a.PARENT_ROOT+'/stream025/closure.json']['outcomes'][0].update(claim_consumed=True),
    lambda v,c:c[a.PARENT_ROOT+'/stream025/ownership-transfer.json'].update(old_claim_count=1),
    lambda v,c:v['original_ownership_ref'].update(path='/foreign/ownership-transfer.json')])
def test_terminal026_transfer_rejects_live_jobs_consumed_science_and_changed_nested_evidence(ownership026,mutation):
    value,contents,refs=ownership026;mutation(value,contents)
    with pytest.raises(ValueError):p.verify_ownership({'ownership_ref':{'path':a.ROOT+'/ownership-transfer.json'}})
