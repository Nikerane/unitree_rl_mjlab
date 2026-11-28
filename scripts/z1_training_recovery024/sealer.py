"""Read-only mixed completion seals, using frozen original artifact mathematics."""
import copy
from pathlib import Path
from .files import need, canonical, verify_ref, decode
from .release import validate_release
from .science import LABELS, OLD_SHA, RETAINED
from .producers import slot_receipt, execution_contract


def checkpoint_counter(label):
    need(type(label) is int and label in LABELS,'unsealed checkpoint label')
    return (label+1)*24


def seal_cell(release,index,*,frozen_artifacts):
    validate_release(release)
    need(type(index) is int and 0<=index<30,'invalid cell index')
    result=frozen_artifacts.seal_cell(execution_contract(release,index),index)
    c=release['cells'][index]
    if index in RETAINED:
        completion=c['producer']['completion']
        verify_ref({k:completion[k] for k in ('path','size','sha256')})
        actual=decode(Path(completion['path']).read_bytes())
        need(canonical(actual)==canonical(completion['value']),
             'actual completion JSON differs from captured value')
        need(canonical(result)==canonical(completion['value']['artifacts']), 'old completed seal changed')
        need(completion['value']['manifest_sha256']==OLD_SHA,'old seal manifest differs')
    return dict(artifacts=result,producer=copy.deepcopy(c['producer']))


def seal_slot(release,slot,*,frozen_artifacts):
    validate_release(release)
    need(type(slot) is int and 0<=slot<9,'invalid slot')
    cells=[c for c in release['cells'] if c['slot']==slot]
    results=[seal_cell(release,c['index'],frozen_artifacts=frozen_artifacts) for c in cells]
    for c,result in zip(cells,results):
        # B and ordinary slot families preserve the original matching rules.
        if slot>=6:
            ref=seal_cell(release,c['reference_index'],frozen_artifacts=frozen_artifacts)['artifacts']
            frozen_artifacts.validate_split_reference(c,ref)
        else:
            ref=results[0]['artifacts']
        frozen_artifacts.compare_initial(result['artifacts'],ref,full=slot>=6)
    receipt=slot_receipt(release,slot,
        [c['index'] for c in cells if c['index'] not in RETAINED],
        [c['index'] for c in cells if c['index'] in RETAINED])
    receipt['cells']=results
    return receipt


def validate_whole30_initial_matching(release,results,*,frozen_artifacts):
    """Final closure across families per seed, beyond individual slot matches.

    Accept raw original artifact seal dicts; all30 are required exactly once.
    Common non-std actor, common critic43, normalizers, RNG and observation hashes
    are compared using the original frozen helper. B additionally retains full
    actor/critic + same-seed/std A50 matching. No checkpoint state is read here.
    """
    validate_release(release)
    need(type(results) is list and len(results)==30,'closed thirty initial seals required')
    need(all(type(r) is dict and type(r.get('index')) is int for r in results),
         'initial seal index missing')
    by_index={r['index']:r for r in results}
    need(set(by_index)==set(range(30)), 'duplicate or missing initial seal')
    for c in release['cells']:
        r=by_index[c['index']]
        need(r.get('training_cell')==c['training_cell'],'initial seal science differs')
        reference=by_index[4*(c['training_cell']['seed']-2026103101)]
        frozen_artifacts.compare_initial(r,reference,full=False)
        if c['family']=='split_credit':
            control=by_index[c['reference_index']]
            frozen_artifacts.validate_split_reference(c,control)
            frozen_artifacts.compare_initial(r,control,full=True)
    return dict(status='MATCHED_COMMON_INITIAL_ALL30',scope='saved_model_rng_and_shared43_observations')
