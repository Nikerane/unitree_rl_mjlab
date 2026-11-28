"""Pure proposal tests; no model, physics or remote access."""
import copy
import json
from pathlib import Path
import sys
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from z1_training_recovery024 import release, producers, sealer

D = ROOT / '.superpowers/sdd'

@pytest.fixture
def proposal():
    return release.build_release(
        (D/'2026-10-30-z1-training-cache-repair022/release-manifest.json').read_bytes(),
        (D/'2026-10-31-z1-training-evaluation-goal023/failure-investigation024/operations-recovery-inventory024.json').read_bytes())

def test_closed_population(proposal):
    release.validate_release(proposal)
    assert len(proposal['cells']) == 30
    assert len(producers.fresh_cells(proposal)) == 26
    assert [c['index'] for c in proposal['cells'] if c['category']=='retained_completed'] == [0,12,16,20]
    assert [c['index'] for c in proposal['cells'] if c['category']=='replacement_requires_approval'] == [1,4,8,13,17,21]
    assert sum(c['category']=='genuinely_unstarted' for c in proposal['cells']) == 20

@pytest.mark.parametrize('field,value', [('seed',7),('setting','other'),('updates',100),('worlds',1)])
def test_science_mutation_refused(proposal,field,value):
    proposal['cells'][24]['training_cell'][field]=value
    with pytest.raises(ValueError): release.validate_release(proposal)

def test_replacement_boundary(proposal):
    with pytest.raises(ValueError): producers.require_replacement_approval(proposal, [])
    with pytest.raises(ValueError): producers.require_replacement_approval(proposal,[1,4,8,13,17,21,2])
    producers.require_replacement_approval(proposal,[1,4,8,13,17,21])

def test_b_lineage(proposal):
    assert [c['reference_index'] for c in proposal['cells'][24:]] == [0,1,4,5,8,9]
    assert proposal['cells'][24]['reference_producer']['category']=='retained_completed'
    assert proposal['cells'][25]['reference_producer']['category']=='replacement_requires_approval'

def test_old_slot_failure_is_not_cell_failure(proposal):
    c=proposal['cells'][0]
    assert c['producer']['slot_status']=='FAILED'
    assert c['producer']['completion']['value']['status']=='COMPLETE'
    r=producers.slot_receipt(proposal,0,[1,2,3],[0])
    assert r['trained_here']==[1,2,3] and r['retained_verified']==[0]
    with pytest.raises(ValueError): producers.slot_receipt(proposal,0,[0,1,2,3],[])

@pytest.mark.parametrize('mutation', ['duplicate','oldpath','futurehash','missing','reference'])
def test_closed_mapping_mutations(proposal,mutation):
    if mutation=='duplicate': proposal['cells'][2]=copy.deepcopy(proposal['cells'][1])
    elif mutation=='oldpath': proposal['cells'][1]['output']=proposal['original_release']['cells'][1]['output']
    elif mutation=='futurehash': proposal['cells'][1]['producer']['checkpoint_sha256']='a'*64
    elif mutation=='missing': proposal['cells'].pop()
    else: proposal['cells'][25]['reference_index']=0
    with pytest.raises(ValueError): release.validate_release(proposal)

def test_checkpoint_clocks():
    assert sealer.checkpoint_counter(99)==2400
    assert sealer.checkpoint_counter(499)==12000
    with pytest.raises(ValueError): sealer.checkpoint_counter(100)

def test_execution_contract_truthful_binding(proposal):
    from z1_training_recovery024.files import digest
    from z1_training_recovery024.science import OLD_SHA
    old=producers.execution_contract(proposal,0)
    new=producers.execution_contract(proposal,1)
    assert digest(old)==OLD_SHA
    assert digest(new)!=OLD_SHA
    assert new['recovery024_join']['recovery_release_sha256']==digest(proposal)
    assert new['source_root']==old['source_root']
    assert new['source_files']==old['source_files']
    assert new['cells'][0]['output']==old['cells'][0]['output']
    assert new['cells'][1]['output']!=old['cells'][1]['output']
    assert new==producers.execution_contract(proposal,29)


def test_pinned_input_bytes_and_stale_inventory_refused(proposal):
    from z1_training_recovery024.files import canonical
    original=(D/'2026-10-30-z1-training-cache-repair022/release-manifest.json').read_bytes()
    inventory=(D/'2026-10-31-z1-training-evaluation-goal023/failure-investigation024/operations-recovery-inventory024.json').read_bytes()
    with pytest.raises(ValueError): release.build_release(original, inventory+b' ')
    changed=json.loads(original);changed['cells'][0]['training_cell']['seed']=1
    with pytest.raises(ValueError): release.build_release(canonical(changed),inventory)
    proposal['inventory']['cells'][0]['completion']['value']['status']='FAILED'
    with pytest.raises(ValueError): release.validate_release(proposal)


def test_fresh_sealer_dispatch_and_failed_completion(proposal):
    class Frozen:
        def seal_cell(self,contract,index):
            assert contract==producers.execution_contract(proposal,index)
            raise ValueError('incomplete full500 trace or checkpoint')
    with pytest.raises(ValueError,match='incomplete full500'):
        sealer.seal_cell(proposal,1,frozen_artifacts=Frozen())


def test_retained_sealer_uses_original_and_compares_exact_seal(proposal,monkeypatch):
    from z1_training_recovery024.files import digest
    from z1_training_recovery024.science import OLD_SHA
    expected=proposal['cells'][0]['producer']['completion']['value']['artifacts']
    seen=[]
    monkeypatch.setattr(sealer,'verify_ref',lambda ref:seen.append(ref))
    from z1_training_recovery024.files import canonical
    monkeypatch.setattr(Path,'read_bytes',lambda path:canonical(proposal['cells'][0]['producer']['completion']['value']))
    class Frozen:
        def seal_cell(self,contract,index):
            assert digest(contract)==OLD_SHA and index==0
            return copy.deepcopy(expected)
    result=sealer.seal_cell(proposal,0,frozen_artifacts=Frozen())
    assert seen[0]['sha256']==proposal['cells'][0]['producer']['completion']['sha256']
    assert result['artifacts']==expected
    class Changed(Frozen):
        def seal_cell(self,contract,index):
            result=super().seal_cell(contract,index)
            result['common_step_counter']=2400
            return result
    with pytest.raises(ValueError,match='old completed seal changed'):
        sealer.seal_cell(proposal,0,frozen_artifacts=Changed())


def test_slot_reference_and_model_rng_comparison_required(proposal,monkeypatch):
    calls=[]
    monkeypatch.setattr(sealer,'seal_cell',lambda r,i,**kw:dict(artifacts=dict(index=i)))
    class Frozen:
        def validate_split_reference(self,wrapper,reference):
            calls.append(('reference',wrapper['index'],reference['index']))
        def compare_initial(self,result,reference,*,full):
            calls.append(('initial',result['index'],reference['index'],full))
    sealer.seal_slot(proposal,6,frozen_artifacts=Frozen())
    assert calls==[('reference',24,0),('initial',24,0,True),
                   ('reference',25,1),('initial',25,1,True)]


def test_prior_partial_initial_fingerprint_reference_only(proposal,monkeypatch):
    seen=[]
    monkeypatch.setattr(producers,'verify_ref',lambda ref:seen.append(ref))
    from z1_training_recovery024.files import canonical
    bodies={proposal['inventory']['cells'][i]['initial']['path']:canonical(proposal['inventory']['cells'][i]['initial']['value']) for i in (4,8)}
    monkeypatch.setattr(Path,'read_bytes',lambda path:bodies[str(path)])
    for i in (4,8):
        ref=producers.prior_initial_reference(proposal,i)
        assert ref['path']==proposal['inventory']['cells'][i]['initial']['path']
        assert ref['path'].endswith('/initial-state.json')
    assert len(seen)==2
    assert producers.prior_initial_reference(proposal,1) is None
    assert producers.prior_initial_reference(proposal,16) is None


def test_saved_old_a4_c16_a8_c20_initial_evidence(proposal):
    for a,c in ((4,16),(8,20)):
        prior=proposal['inventory']['cells'][a]['initial']['value']
        retained=proposal['inventory']['cells'][c]['initial']['value']
        assert prior['phase']=='BEFORE_UPDATE_0_AND_FIRST_ROLLOUT'
        assert prior['actual_counter']==0
        assert prior['hashes']==retained['hashes']
        assert prior['initial_observations']==retained['initial_observations']


def test_whole30_same_seed_common_initial_matching_rejects_drift(proposal):
    from z1_training_recovery024.science import COMMON_INITIAL_HASHES
    results=[]
    for c in proposal['cells']:
        seed=c['training_cell']['seed']
        results.append(dict(index=c['index'],training_cell=c['training_cell'],
            initial_hashes={k:str(seed) for k in COMMON_INITIAL_HASHES},
            initial_observations={k:str(seed) for k in ('actor_sha256','critic_shared43_sha256')}))
    class Frozen:
        def compare_initial(self,result,reference,*,full):
            if any(result['initial_hashes'][k]!=reference['initial_hashes'][k] for k in COMMON_INITIAL_HASHES):
                raise ValueError('matched initial model/RNG mismatch')
            if result['initial_observations']!=reference['initial_observations']:
                raise ValueError('matched initial observation mismatch')
        def validate_split_reference(self,wrapper,reference):
            if wrapper['training_cell']['seed']!=reference['training_cell']['seed']:
                raise ValueError('split seed mismatch')
    sealer.validate_whole30_initial_matching(proposal,results,frozen_artifacts=Frozen())
    results[16]['initial_hashes']['collection_cuda_rng']='drift'
    with pytest.raises(ValueError,match='RNG mismatch'):
        sealer.validate_whole30_initial_matching(proposal,results,frozen_artifacts=Frozen())


@pytest.mark.parametrize('which',['completion','initial'])
@pytest.mark.parametrize('mismatch',[False,True])
def test_actual_pinned_json_equals_capture(proposal,monkeypatch,tmp_path,which,mismatch):
    """Read genuine temp bytes with genuine hash/size verification, not a value mock."""
    import hashlib
    from z1_training_recovery024.files import canonical
    if which=='completion':
        index=0;captured=proposal['cells'][0]['producer']['completion']
    else:
        index=4;captured=proposal['inventory']['cells'][4]['initial']
    value=copy.deepcopy(captured['value'])
    if mismatch:
        if which=='completion':value['artifacts']['common_step_counter']=2400
        else:value['hashes']['collection_cuda_rng']='0'*64
    body=canonical(value)+b'\n';path=tmp_path/'actual.json';path.write_bytes(body)
    actualref=dict(path=str(path),size=len(body),sha256=hashlib.sha256(body).hexdigest())
    # The fixture replaces captured metadata, preserving its original value, so
    # the real verify_ref proves bytes while the new join must detect mismatch.
    captured.update(actualref)
    monkeypatch.setattr(sealer,'validate_release',lambda r:r)
    monkeypatch.setattr(producers,'validate_release',lambda r:r)
    monkeypatch.setattr(sealer,'execution_contract',lambda r,i:r['original_release'])
    class Frozen:
        def seal_cell(self,contract,index):return copy.deepcopy(captured['value']['artifacts'])
    action=(lambda:sealer.seal_cell(proposal,index,frozen_artifacts=Frozen())) if which=='completion' else (lambda:producers.prior_initial_reference(proposal,index))
    if mismatch:
        with pytest.raises(ValueError,match='actual.*captured'):action()
    else:action()


@pytest.mark.parametrize('slot,retained',[(0,0),(3,12),(4,16),(5,20)])
def test_mixed_retained_baseline_slot_initial_comparison(proposal,monkeypatch,slot,retained):
    calls=[]
    monkeypatch.setattr(sealer,'seal_cell',lambda r,i,**kw:dict(artifacts=dict(index=i)))
    class Frozen:
        def compare_initial(self,result,reference,*,full):
            calls.append((result['index'],reference['index'],full))
    receipt=sealer.seal_slot(proposal,slot,frozen_artifacts=Frozen())
    indices=[c['index'] for c in proposal['cells'] if c['slot']==slot]
    assert calls==[(i,retained,False) for i in indices]
    assert receipt['retained_verified']==[retained]
    assert receipt['trained_here']==[i for i in indices if i!=retained]


@pytest.mark.parametrize('slot', [0,3,4,5])
def test_mixed_slot_actual_frozen_initial_math_rejects_fresh_rng_drift(proposal,monkeypatch,slot):
    from scripts.z1_timing_noise020.artifacts import compare_initial as frozen_compare_initial
    from z1_training_recovery024.science import COMMON_INITIAL_HASHES
    indices=[c['index'] for c in proposal['cells'] if c['slot']==slot]
    seals={i:dict(index=i,initial_hashes={k:'same' for k in COMMON_INITIAL_HASHES},
                  initial_observations=dict(actor_sha256='same',critic_shared43_sha256='same')) for i in indices}
    monkeypatch.setattr(sealer,'seal_cell',lambda r,i,**kw:dict(artifacts=seals[i]))
    class Frozen:
        compare_initial=staticmethod(frozen_compare_initial)
    sealer.seal_slot(proposal,slot,frozen_artifacts=Frozen())
    seals[indices[1]]['initial_hashes']['collection_cuda_rng']='drift'
    with pytest.raises(ValueError,match='model/RNG mismatch'):
        sealer.seal_slot(proposal,slot,frozen_artifacts=Frozen())
