"""Truthful retained/fresh producer partition and slot receipts."""
import copy
from pathlib import Path
from .files import need, digest, verify_ref, decode, canonical
from .release import validate_release
from .science import REPLACEMENTS


def producer(release,index):
    validate_release(release)
    need(type(index) is int and 0<=index<30,'invalid cell index')
    return release['cells'][index]['producer']


def fresh_cells(release,slot=None):
    validate_release(release)
    if slot is not None:
        need(type(slot) is int and 0<=slot<9,'invalid slot')
    return [c for c in release['cells'] if c['category']!='retained_completed'
            and (slot is None or c['slot']==slot)]


def require_replacement_approval(release,approved_indices):
    validate_release(release)
    need(type(approved_indices) in (list,tuple) and
         all(type(i) is int for i in approved_indices) and
         sorted(approved_indices)==list(REPLACEMENTS), 'exact six replacement approvals required')


def slot_receipt(release,slot,trained_here,retained_verified):
    validate_release(release)
    need(type(slot) is int and 0<=slot<9,'invalid slot')
    cells=[c for c in release['cells'] if c['slot']==slot]
    fresh=[c['index'] for c in cells if c['category']!='retained_completed']
    retained=[c['index'] for c in cells if c['category']=='retained_completed']
    need(trained_here==fresh and retained_verified==retained,'slot producer partition differs')
    return dict(slot=slot,status='COMPLETE_MIXED_PRODUCERS',trained_here=fresh,
                retained_verified=retained,old_slot_status='FAILED' if retained else None)


def execution_contract(release,index):
    """Original77a for old cells; distinct joined execution manifest for fresh cells.

    The unchanged frozen compiler and artifact code hashes this exact value.
    Caller must pass it unchanged to configure/worker/sealer.
    """
    validate_release(release)
    need(type(index) is int and 0<=index<30,'invalid cell index')
    result=copy.deepcopy(release['original_release'])
    if release['cells'][index]['category']=='retained_completed':
        return result
    result['root']=release['root']
    for old,new in zip(result['cells'],release['cells']):
        for key in ('output','private','claim'):
            old[key]=new[key]
    result['recovery024_join']=dict(recovery_release_sha256=digest(release),
        original_manifest_sha256=release['original_manifest_sha256'],
        producer_root=release['root'],resume=False)
    return result


def prior_initial_reference(release,index):
    """Authenticate old same-cell A4/A8 fingerprint JSON, never checkpoint weights.

    Operations reads this verified JSON and passes its value to the original
    matched_initial_state_gate(reference_initial_state=...) BEFORE fresh PPO0.
    """
    validate_release(release)
    need(type(index) is int and 0<=index<30,'invalid cell index')
    if index not in (4,8):
        return None
    wrapper=release['cells'][index]
    need(wrapper['reference_index']==index and wrapper['category']=='replacement_requires_approval',
         'prior initial reference only for fresh first-in-slot A replacements')
    evidence=release['inventory']['cells'][index]['initial']
    value=evidence['value']
    need(value['cell']==wrapper['training_cell'] and value['actual_counter']==0
         and value['phase']=='BEFORE_UPDATE_0_AND_FIRST_ROLLOUT',
         'prior same-cell initial identity differs')
    retained=release['inventory']['cells'][index+12]['initial']['value']
    from .science import COMMON_INITIAL_HASHES
    need(all(value['hashes'][k]==retained['hashes'][k] for k in COMMON_INITIAL_HASHES)
         and all(value['initial_observations'][k]==retained['initial_observations'][k]
                 for k in ('actor_sha256','critic_shared43_sha256')),
         'captured prior A and retained C common initial evidence differs')
    ref={k:evidence[k] for k in ('path','size','sha256')}
    verify_ref(ref)
    actual=decode(Path(ref['path']).read_bytes())
    need(canonical(actual)==canonical(value),
         'actual prior initial JSON differs from captured value')
    return ref
