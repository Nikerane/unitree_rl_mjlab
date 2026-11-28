"""Closed UNISSUED mixed-producer proposal; cannot mint permission."""
import copy
import hashlib
from .files import canonical, decode, digest, need
from .science import (ROOT, OLD_ROOT, OLD_SHA, EVALUATION_ROOT, RETAINED,
                      B_REFERENCES, category)

INVENTORY_SHA = '3b48b9cd8c352990a277f5c6eac275a618fa72a0567a626e8a958ad87662ab65'


def _build(original, inventory):
    need(digest(original) == OLD_SHA, 'original scientific release changed')
    need(inventory.get('producer_manifest_sha256') == OLD_SHA, 'inventory source differs')
    need([c['index'] for c in inventory['cells']] == list(range(30)), 'inventory closed set differs')
    cells = copy.deepcopy(original['cells'])
    for c in cells:
        i=c['index']; evidence=inventory['cells'][i]; c['category']=category(i)
        need(evidence['training_cell']==c['training_cell'], 'inventory science differs')
        if i in RETAINED:
            completion=evidence['completion']
            need(evidence['completion_matches_recomputed_seal'] is True
                 and completion['value']['manifest_sha256']==OLD_SHA
                 and completion['value']['artifacts']==evidence['recomputed_seal']
                 and completion['value']['status']=='COMPLETE', 'retained completion invalid')
            c['producer']=dict(category=c['category'], root=OLD_ROOT, manifest_sha256=OLD_SHA,
                completion=copy.deepcopy(completion), slot_status='FAILED',
                slot_failed_after_cell_completion=True, old_claim=copy.deepcopy(evidence['claim']))
        else:
            for key in ('output','private','claim'):
                c[key]=c[key].replace(OLD_ROOT,ROOT,1)
            c['producer']=dict(category=c['category'],root=ROOT,manifest_sha256='DEFERRED',
                completion='DEFERRED',checkpoint_sha256='DEFERRED',
                prior_attempt_supplemental_only=i in (1,4,8,13,17,21),
                prior_claim=copy.deepcopy(evidence['claim']))
        c['reference_index']=B_REFERENCES.get(i, i-c['training_index']%4)
    for c in cells:
        c['reference_producer']=copy.deepcopy(cells[c['reference_index']]['producer'])
    return dict(schema='z1_training_recovery024',status='UNISSUED',root=ROOT,
        evaluation_root=EVALUATION_ROOT,original_manifest_sha256=OLD_SHA,
        original_release=copy.deepcopy(original),inventory=copy.deepcopy(inventory),cells=cells,
        source_root=original['source_root'],source_files=copy.deepcopy(original['source_files']),
        runtime_files=copy.deepcopy(original['runtime_files']),asset_files=copy.deepcopy(original['asset_files']),
        compiler_policy=copy.deepcopy(original['compiler_policy']),allocation=copy.deepcopy(original['allocation']),
        limits=copy.deepcopy(original['limits']),resume=False,retry=False,requeue=False,
        training=dict(updates=500,worlds=1024,rollout_steps=24,initial_counter=0,
                      save_labels=[0,24,49,99,249,499],final_counter=12000),
        commitments=dict(fresh_training_bytes=7936*1024**2,future_evaluation_bytes=3096*1024**2,
            preservation_floor_bytes=1024**3,uncommitted_margin_bytes=2*1024**3,
            external_total_cap_bytes=1536*1024**2,
            external_root='/cephhome/eunikhilr/campaigns/supermimic_night_20261031T0033Z',
            subtract_failed_training_usage=False),
        qualification=dict(status='DEFERRED',required='FRESH_REVIEWED_CONTROL_ROUTE_OR_EXPLICIT_OLD_Q_PROVENANCE',
                           physical_calls_in_preparation=0))


def build_release(original_manifest_bytes, inventory_bytes):
    need(hashlib.sha256(inventory_bytes).hexdigest()==INVENTORY_SHA,'inventory evidence changed')
    return _build(decode(original_manifest_bytes),decode(inventory_bytes))


def validate_release(release):
    # Inventory is canonicalized for embedded reconstruction, while its original bytes
    # are checked at build time. Pin the canonical form too, independently of caller.
    need(digest(release['inventory']) == INVENTORY_CANONICAL_SHA, 'embedded inventory changed')
    expected=_build(release['original_release'],release['inventory'])
    need(canonical(release)==canonical(expected),'closed recovery proposal differs')
    return release

INVENTORY_CANONICAL_SHA = '474247ffcffb8d9a08a0191444e6e965f509e3c4e20e16585062130a63d43d0d'
