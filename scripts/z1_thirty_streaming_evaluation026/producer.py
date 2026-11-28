"""File-only deferred checkpoint binding. No authority creation or model imports."""
import importlib
from importlib.machinery import ModuleSpec
from pathlib import Path
import re
import sys
import threading
from . import release as a
from .files import canonical, digest, need, read_json, reference, regular_path, sha_file, verify_ref


def validate_producer(producer):
    need(type(producer) is dict and digest(producer) == a.PRODUCER_SHA, 'frozen producer manifest differs')
    need(producer['root'] == a.PRODUCER_ROOT and producer['source_root'] == a.PRODUCER_ROOT+'/source', 'producer source/root differs')
    need(len(producer['source_files']) == 688 and len(producer['runtime_files']) == 375
         and len(producer['asset_files']) == 32 and len(producer['compiler_policy']['runtime_files']) == 3,
         'complete frozen producer inventories required')
    return producer


def resolve_case_references(by_cell):
    """Deterministic mapping only, with no claimed/authorized/success status."""
    need(type(by_cell) is dict and set(by_cell) == set(range(30)), 'thirty completed cells required')
    result = []
    for descriptor in a.expected_cases():
        label = descriptor['checkpoint_label']
        refs = by_cell[descriptor['training_cell_index']]['checkpoints'][str(label)]
        for key, expected_path in (('checkpoint',descriptor['checkpoint_path']),('live',descriptor['checkpoint_live_receipt'])):
            ref = refs[key]
            need(type(ref) is dict and set(ref) == {'path','sha256','size'}
                 and ref['path'] == expected_path and type(ref['size']) is int and 0 < ref['size'] <= 128*a.MIB
                 and type(ref['sha256']) is str and re.fullmatch('[0-9a-f]{64}',ref['sha256']),
                 'resolved checkpoint/live reference differs')
        result.append(dict(descriptor=descriptor,checkpoint=refs['checkpoint'],live=refs['live']))
    return result


def verify_package(release):
    a.validate_release(release)
    root = Path(release['package_root'])
    need(root.is_dir() and not any(p.is_symlink() for p in (root,*root.parents)), 'regular package root required')
    actual = set()
    for path in root.rglob('*'):
        need(not path.is_symlink(), 'package symlink forbidden')
        if path.is_dir():
            continue
        regular_path(path)
        actual.add(str(path.relative_to(root)))
    need(actual == set(release['package_files']), 'package file closure differs')
    for path, pin in release['package_files'].items():
        need(sha_file(root/path) == pin, 'package SHA differs: '+path)
    need(Path(__file__).resolve() == root/'producer.py', 'producer adapter import origin differs')


def verify_frozen_files(producer):
    """Read-only full inventory check reusable by already isolated parent/child."""
    validate_producer(producer)
    source = Path(producer['source_root'])
    actual = set()
    need(source.is_dir() and not any(p.is_symlink() for p in (source,*source.parents)), 'frozen source directory required')
    for path in source.rglob('*'):
        need(not path.is_symlink(), 'source symlink forbidden')
        if path.is_dir():
            continue
        regular_path(path); actual.add(str(path.relative_to(source)))
    need(actual == set(producer['source_files']), 'frozen source closure differs')
    for kind in ('source_files','runtime_files','asset_files'):
        for path, pin in producer[kind].items():
            target = source/path if kind == 'source_files' else Path(path)
            need(sha_file(target) == pin, 'frozen inventory SHA differs: '+str(target))
    for path,pin in producer['compiler_policy']['runtime_files'].items():
        need(sha_file(path) == pin, 'compiler runtime SHA differs')


def frozen_producer_modules(producer):
    """Verify every frozen source/runtime/asset before importing stdlib sealers.

    Must run in the isolated new-package process. It refuses an ambient scripts
    namespace, and never adds the editable workspace to sys.path.
    """
    verify_frozen_files(producer)
    source = Path(producer['source_root'])
    need(not any(n == 'src' or n.startswith('src.') or n == 'scripts' or n.startswith('scripts.') for n in sys.modules),
         'ambient scientific/producer modules refused before frozen import')
    sys.path.insert(0,str(source))
    admission = importlib.import_module('scripts.z1_timing_noise020.admission')
    admission.verify_inventory(admission.inventory_for(producer))
    artifacts = importlib.import_module('scripts.z1_timing_noise020.artifacts')
    for name,module in list(sys.modules.items()):
        if name.startswith('scripts.') and getattr(module,'__file__',None):
            path = Path(module.__file__)
            need(path.is_relative_to(source) and sha_file(path) == producer['source_files'].get(str(path.relative_to(source))),
                 'producer import escaped frozen source')
    return admission, artifacts


_FROZEN_MODULES = None
_FROZEN_IDENTITY = None
_FROZEN_LOCK = threading.RLock()


def verify_loaded_frozen_modules(producer, *, scripts_path=None, scripts_spec=None):
    """Authenticate every loaded scientific module and exact namespace root."""
    source=Path(producer['source_root']);loaded={}
    for name,module in list(sys.modules.items()):
        if name=='src' or name.startswith('src.') or name=='scripts' or name.startswith('scripts.'):
            need(module is not None,'partial frozen module entry refused: '+name)
            origin=getattr(module,'__file__',None)
            if origin is None:
                expected={str(source/'scripts')};spec=getattr(module,'__spec__',None)
                need(name=='scripts' and set(map(str,getattr(module,'__path__',())))==expected
                     and type(spec)is ModuleSpec and spec.name=='scripts' and spec.origin is None
                     and set(map(str,spec.submodule_search_locations or ()))==expected,
                     'ambient frozen namespace refused: '+name)
                if scripts_path is not None:
                    need(module.__path__ is scripts_path and spec is scripts_spec
                         and spec.submodule_search_locations is scripts_path,'cached scripts namespace path/spec identity changed')
            else:
                path=Path(origin)
                need(path.is_absolute() and path.is_relative_to(source)
                     and sha_file(path)==producer['source_files'].get(str(path.relative_to(source))),
                     'loaded scientific import escaped frozen source: '+name)
                if hasattr(module,'__path__'):
                    need(set(map(str,module.__path__))=={str(path.parent)},'loaded package search path differs: '+name)
            loaded[name]=module
    return loaded


def ensure_frozen_producer_modules(producer):
    """One owner for verified initialization and authenticated same-process reuse.

    The low-level initializer still refuses any ambient scientific namespace.
    An interrupted/failed import never publishes a reusable cache. Reuse checks
    full inventories, producer identity, namespace roots and module identities.
    """
    global _FROZEN_MODULES,_FROZEN_IDENTITY
    with _FROZEN_LOCK:
        verify_frozen_files(producer)
        identity=(digest(producer),producer['source_root'])
        if _FROZEN_MODULES is None:
            need(_FROZEN_IDENTITY is None,'partial frozen cache refused')
            modules=frozen_producer_modules(producer)
            loaded=verify_loaded_frozen_modules(producer)
            need(type(modules)is tuple and len(modules)==2
                 and modules[0]is loaded.get('scripts.z1_timing_noise020.admission')
                 and modules[1]is loaded.get('scripts.z1_timing_noise020.artifacts'),'initializer module identities differ')
            # A native namespace path dynamically incorporates future sys.path
            # entries (including SITE/scripts). Contain the first verified
            # namespace before publishing reuse state; do not adopt new roots.
            namespace=loaded['scripts'];spec=namespace.__spec__
            scripts_path=(str(Path(producer['source_root'])/'scripts'),)
            namespace.__path__=scripts_path
            spec.submodule_search_locations=scripts_path
            state=dict(identity=identity,loaded=loaded,scripts_path=scripts_path,scripts_spec=spec)
            _FROZEN_MODULES=modules
            _FROZEN_IDENTITY=state
        else:
            need(type(_FROZEN_IDENTITY)is dict and _FROZEN_IDENTITY.get('identity')==identity,'cached producer digest/root differs')
            scripts_path=_FROZEN_IDENTITY.get('scripts_path');scripts_spec=_FROZEN_IDENTITY.get('scripts_spec')
            need(type(scripts_path)is tuple and len(scripts_path)==1 and type(scripts_spec)is ModuleSpec,'cached scripts containment state differs')
            loaded=verify_loaded_frozen_modules(producer,scripts_path=scripts_path,scripts_spec=scripts_spec)
            need(all(loaded.get(name)is module for name,module in _FROZEN_IDENTITY['loaded'].items()),'cached loaded module object changed')
            need(type(_FROZEN_MODULES)is tuple and len(_FROZEN_MODULES)==2
                 and _FROZEN_MODULES[0]is loaded.get('scripts.z1_timing_noise020.admission')
                 and _FROZEN_MODULES[1]is loaded.get('scripts.z1_timing_noise020.artifacts'),'cached producer modules changed')
            # Newly loaded legitimate frozen modules become identity-pinned too.
            _FROZEN_IDENTITY=dict(identity=identity,loaded=loaded,scripts_path=scripts_path,scripts_spec=scripts_spec)
        return _FROZEN_MODULES


def training_manifest_sha(recovery,index):
    from z1_training_recovery024.producers import execution_contract
    return digest(execution_contract(recovery,index))


def verified_recovery(release):
    """Pin package bytes before importing its top-level operational namespace."""
    a.validate_release(release)
    verify_ref(release['recovery_release'],expected_path=a.RECOVERY_ROOT+'/release.json',max_bytes=32*a.MIB)
    root=Path(release['recovery_package_root'])
    actual=set()
    for path in root.rglob('*'):
        need(not path.is_symlink(),'recovery package symlink')
        if path.is_file():
            regular_path(path);actual.add(str(path.relative_to(root)))
    need(actual==set(release['recovery_package_files']),'recovery package closure differs')
    for name,pin in release['recovery_package_files'].items():
        need(sha_file(root/name)==pin,'recovery package SHA differs')
    for name,module in list(sys.modules.items()):
        if name=='z1_training_recovery024' or name.startswith('z1_training_recovery024.'):
            origin=Path(module.__file__)
            need(origin.is_relative_to(root) and sha_file(origin)==release['recovery_package_files'].get(str(origin.relative_to(root))), 'ambient recovery module refused')
    sys.path.insert(0,str(root.parent))
    r=importlib.import_module('z1_training_recovery024.release')
    recovery=read_json(release['recovery_release']['path'],cap=32*a.MIB)
    r.validate_release(recovery)
    need(digest(recovery['original_release'])==a.PRODUCER_SHA,'recovery original source differs')
    validate_recovery_matrix(recovery)
    return recovery


def verify_binding_lineage(binding,resolved,recovery,*,read=read_json,verify=verify_ref):
    """Join selected bytes to an actual full500 cell, never a fictitious slot final."""
    d=binding['descriptor'];i=d['training_cell_index'];line=binding['producer_lineage']
    expected_sha=training_manifest_sha(recovery,i)
    need(line['training_manifest_sha256']==expected_sha and line['recovery_release_sha256']==digest(recovery),'mixed execution/recovery identity differs')
    seal=resolved['cell_seals'].get(str(i))
    need(type(seal)is dict and seal.get('training_cell')==d['training_cell'] and seal.get('updates')==500 and seal.get('common_step_counter')==12000,'closed full500 seal required')
    selected=seal.get('checkpoints',{}).get(str(d['checkpoint_label']),{})
    for key in ('checkpoint','live'):
        need(canonical(binding.get(key))==canonical(selected.get(key)),'sealed selected reference differs: '+key)
        verify(binding[key],expected_path=d['checkpoint_path'] if key=='checkpoint' else d['checkpoint_live_receipt'])
    need(canonical(binding.get('initial'))==canonical(seal.get('files',{}).get('initial')),'sealed initial reference differs')
    verify(binding['initial']);verify(binding['completion'],expected_path=d['producer_cell_final'])
    complete=read(binding['completion']['path']);retained=i in (0,12,16,20)
    expected=(dict(status='COMPLETE',index=i,manifest_sha256=a.PRODUCER_SHA,artifacts=seal) if retained else
        dict(schema='z1_recovery_train_complete024',status='COMPLETE',index=i,release_sha256=digest(recovery),execution_contract_sha256=expected_sha,artifacts=seal))
    need(canonical(complete)==canonical(expected),'actual mixed cell completion differs')
    need(line['category']==recovery['cells'][i]['category'],'producer category differs')
    proof=resolved['case_proofs'][str(i)]
    need(canonical(binding['case_proof'])==canonical(proof),'selected case proof differs')
    if retained:
        from z1_training_recovery024.worker import retained_failed_slot_reference
        need(canonical(line['old_failed_slot_final'])==canonical(retained_failed_slot_reference(recovery,i)),'actual original failed provenance differs')
    else:
        need(line['old_failed_slot_final']is None,'fresh cell cannot claim retained failed provenance')
    live=read(binding['live']['path'])
    need(live.get('iteration')==d['checkpoint_label'] and live.get('common_step_counter')==d['expected_common_step_counter']
         and live.get('checkpoint_sha256')==binding['checkpoint']['sha256'],'selected live hash/clock differs')
    return binding


def _context(release):
    verify_package(release)
    from .case_proof import verify_ownership
    verify_ownership(release)
    path=Path(release['producer_manifest']['path'])
    need(sha_file(path)==a.PRODUCER_SHA,'original science manifest bytes differ')
    producer=validate_producer(read_json(path));recovery=verified_recovery(release)
    _,artifacts=ensure_frozen_producer_modules(producer)
    worker=importlib.import_module('z1_training_recovery024.worker')
    training_grant=verified_recovery_grant(release,recovery)
    _,_,compiler=worker.o.verify_source(recovery)
    q3=worker.qualification_proof(recovery,training_grant,compiler)
    return producer,recovery,artifacts,worker,training_grant,compiler,q3


def _proof(recovery,training_grant,index,worker,compiler,*,snapshot_reader=None,saved=None):
    from .case_proof import fresh_case_proof,read_snapshot
    if index in (0,12,16,20):
        return dict(schema='z1_retained_case_proof026',index=index,old_failed_slot_final=worker.retained_failed_slot_reference(recovery,index))
    if saved is not None:
        verify_ref(saved['slot_claim']);verify_ref(saved['case_terminal'])
    proof=fresh_case_proof(recovery,training_grant,index,worker,compiler,
        snapshot_reader=snapshot_reader or read_snapshot,snapshot=None if saved is None else saved['slurm_snapshot'])
    if saved is not None:need(canonical(proof)==canonical(saved),'actual completed-case proof changed')
    return proof


def _resolved(release,grant,producer,recovery,training_grant,cell,seals,proofs,q3):
    bindings=[None]*60
    result=dict(schema='z1_streaming_cell_resolved026',release_sha256=digest(release),grant_sha256=digest(grant),
        producer_manifest_sha256=a.PRODUCER_SHA,recovery_release_sha256=digest(recovery),source_manifest_sha256=digest(producer['source_files']),
        recovery_grant_sha256=digest(training_grant),status='CELL_VERIFIED_QUOTA_NOT_ADMITTED',cell_index=cell,phase=a.phase_for_cell(cell),
        cases=bindings,cell_seals=seals,case_proofs=proofs,qualification_ref=reference(a.RECOVERY_ROOT+'/qualification/final.json'),
        producer_job_snapshots={p['completed_case_envelope']['allocation']['slurm_job_id']:p['slurm_snapshot'] for p in proofs.values() if p.get('kind')=='ACTUAL_CLOSED_CASE_NOT_SLOT_FINAL'})
    for d in (a.case_for_index(2*cell),a.case_for_index(2*cell+1)):
        refs=seals[str(cell)]['checkpoints'][str(d['checkpoint_label'])]
        initial=seals[str(cell)]['files']['initial'];value=read_json(initial['path'])
        bound=dict(descriptor=d,checkpoint=refs['checkpoint'],live=refs['live'],initial=initial,impact_speed_contract=value['contract'],
            completion=reference(d['producer_cell_final']),case_proof=proofs[str(cell)],
            producer_lineage=dict(category=recovery['cells'][cell]['category'],training_manifest_sha256=training_manifest_sha(recovery,cell),
                recovery_release_sha256=digest(recovery),old_failed_slot_final=proofs[str(cell)].get('old_failed_slot_final')))
        bindings[d['index']]=bound
        verify_binding_lineage(bound,result,recovery)
        from .records import record_for_binding
        record_for_binding(bound,result['source_manifest_sha256'])
    return result


def collect_completed_cells(release,grant,*,phase,now,snapshot_reader=None):
    a.validate_grant(release,grant,now=now)
    producer,recovery,artifacts,worker,training_grant,compiler,q3=_context(release)
    cells=a.cells_for_phase(phase);full=None
    if phase=='late':
        from .case_proof import read_snapshot,validate_snapshot
        audit=worker.audit_whole_campaign(recovery,training_grant,frozen_artifacts=artifacts)
        need(audit['status']=='FULL30_MIXED_VERIFIED_NO_AUTHORITY','full30 audit required')
        snapshots={job:(snapshot_reader or read_snapshot)(job) for job in audit['producer_jobs']}
        for job,snapshot in snapshots.items():validate_snapshot(snapshot,job,terminal=True)
        full=dict(schema='z1_full30_proof026',release_sha256=digest(release),grant_sha256=digest(grant),
            recovery_release_sha256=digest(recovery),recovery_grant_sha256=digest(training_grant),audit=audit,
            producer_jobs=audit['producer_jobs'],producer_job_snapshots=snapshots,qualification_ref=reference(a.RECOVERY_ROOT+'/qualification/final.json'))
    needed=set(cells)|{4*(recovery['cells'][i]['training_cell']['seed']-2026103101) for i in cells}
    seals={str(i):worker.completion(recovery,i,artifacts)['artifacts'] for i in sorted(needed)}
    proofs={str(i):_proof(recovery,training_grant,i,worker,compiler,snapshot_reader=snapshot_reader) for i in sorted(needed)}
    for proof in proofs.values():
        if proof.get('kind')=='ACTUAL_CLOSED_CASE_NOT_SLOT_FINAL':
            need(q3['finished_epoch']<=proof['completed_case_envelope']['started_epoch'],'training case predates fresh Q3')
    result={}
    for i in cells:
        anchor=4*(recovery['cells'][i]['training_cell']['seed']-2026103101)
        artifacts.compare_initial(seals[str(i)],seals[str(anchor)],full=False)
        selected={str(k):seals[str(k)] for k in {i,anchor}}
        selected_proofs={str(k):proofs[str(k)] for k in {i,anchor}}
        result[str(i)]=_resolved(release,grant,producer,recovery,training_grant,i,selected,selected_proofs,q3)
    return dict(phase=phase,cells=result,full30_proof=full)


def validate_cell_scope(resolved,index):
    cell=a.cell_for_index(index)
    need(type(resolved)is dict and resolved.get('cell_index')==cell and resolved.get('phase')==a.phase_for_cell(cell),'selected per-cell binding required')
    cases=resolved.get('cases');need(type(cases)is list and len(cases)==60,'global sixty mapping required')
    for i,bound in enumerate(cases):
        if i//2==cell:
            need(type(bound)is dict and canonical(bound.get('descriptor'))==canonical(a.case_for_index(i)),'selected global case descriptor differs')
        else:need(bound is None,'unbound cell cannot have placeholder authority')
    return cell


def validate_resolved_cell(release,grant,resolved,index):
    a.validate_release(release)
    # Historical validation pins the original authority, not a renewed launch.
    a.validate_grant(release,grant,now=grant['issued_epoch'])
    cell=validate_cell_scope(resolved,index)
    producer,recovery,artifacts,worker,training_grant,compiler,q3=_context(release)
    anchor=4*(recovery['cells'][cell]['training_cell']['seed']-2026103101);needed={cell,anchor}
    need(set(resolved.get('cell_seals',{}))=={str(i)for i in needed} and set(resolved.get('case_proofs',{}))=={str(i)for i in needed},'cell and genuine anchor closure differs')
    seals={str(i):worker.completion(recovery,i,artifacts)['artifacts'] for i in needed}
    proofs={str(i):_proof(recovery,training_grant,i,worker,compiler,saved=resolved['case_proofs'][str(i)]) for i in needed}
    artifacts.compare_initial(seals[str(cell)],seals[str(anchor)],full=False)
    for proof in proofs.values():
        if proof.get('kind')=='ACTUAL_CLOSED_CASE_NOT_SLOT_FINAL':
            need(q3['finished_epoch']<=proof['completed_case_envelope']['started_epoch'],'training case predates fresh Q3')
    expected=_resolved(release,grant,producer,recovery,training_grant,cell,seals,proofs,q3)
    need(canonical(resolved)==canonical(expected),'immutable per-cell binding changed')
    return resolved


def verify_full30_proof(release,grant,proof,*,early_resolved=None):
    producer,recovery,artifacts,worker,training_grant,compiler,q3=_context(release)
    from .case_proof import validate_snapshot
    audit=worker.audit_whole_campaign(recovery,training_grant,frozen_artifacts=artifacts)
    jobs=audit['producer_jobs'];need(len(jobs)==9 and len(set(jobs))==9,'nine actual terminal producers required')
    need(set(proof.get('producer_job_snapshots',{}))==set(jobs),'full terminal snapshot scope differs')
    for slot,job in enumerate(jobs):
        clock=validate_snapshot(proof['producer_job_snapshots'][job],job,terminal=True)
        final=read_json(a.RECOVERY_ROOT+f'/slots/slot-{slot}/final.json')
        need(final['allocation']['slurm_job_id']==job and final['allocation']['hostname']==clock['row']['NodeList']
             and clock['start_epoch']<=final['started_epoch']<=final['finished_epoch']<=clock['observed_epoch']
             and final['slurm_end_epoch']==clock['scheduled_end_epoch'],'terminal snapshot/slot lineage differs')
    expected=dict(schema='z1_full30_proof026',release_sha256=digest(release),grant_sha256=digest(grant),
        recovery_release_sha256=digest(recovery),recovery_grant_sha256=digest(training_grant),audit=audit,
        producer_jobs=jobs,producer_job_snapshots=proof['producer_job_snapshots'],qualification_ref=reference(a.RECOVERY_ROOT+'/qualification/final.json'))
    need(canonical(proof)==canonical(expected),'full30 proof changed')
    by_cell={str(c['index']):c for c in audit['cells']}
    if early_resolved is not None:
        values=list(early_resolved.values() if type(early_resolved)is dict else early_resolved)
        need((len(values)==10 and {r['cell_index']for r in values}==set(a.EARLY_CELLS)) or (len(values)==30 and {r['cell_index']for r in values}==set(range(30))),'exact early10 or full30 bindings required for final closure')
        for resolved in values:
            validate_cell_scope(resolved,2*resolved['cell_index'])
            for cell,seal in resolved['cell_seals'].items():
                need(canonical(seal)==canonical(by_cell[cell]),'early/full30 scientific seal differs')
    return proof


def verified_recovery_grant(release,recovery):
    verify_ref(release['recovery_grant'],expected_path=a.RECOVERY_ROOT+'/grant.json',max_bytes=4*a.MIB)
    grant=read_json(release['recovery_grant']['path'])
    operations=importlib.import_module('z1_training_recovery024.operations')
    operations.validate_grant(recovery,grant,now=grant['issued_epoch'])
    verify_ref(grant['package_manifest_ref'],max_bytes=4*a.MIB)
    manifest=read_json(grant['package_manifest_ref']['path'])
    need(manifest.get('schema')=='z1_training_recovery_package024'
         and manifest.get('root')==release['recovery_package_root']
         and canonical(manifest.get('files'))==canonical(release['recovery_package_files']),
         'executed recovery package manifest differs')
    operations.verify_package(grant)
    return grant


def validate_recovery_matrix(recovery):
    """Join the static E matrix to independently closed training wrappers."""
    need(type(recovery.get('cells')) is list and len(recovery['cells'])==30,
         'descriptor recovery closed30 differs')
    for d in a.expected_cases():
        i=d['training_cell_index'];c=recovery['cells'][i];label=d['checkpoint_label']
        need(c['index']==i and d['training_cell']==c['training_cell']
             and d['training_family']==c['family'] and d['training_slot']==c['slot']
             and d['producer_case_output']==c['output']
             and d['producer_cell_final']==c['output']+'/train-complete.json'
             and d['checkpoint_path']==c['output']+f'/train/model_{label}.pt'
             and d['checkpoint_live_receipt']==c['output']+f'/checkpoint-{label}-live.json'
             and d['producer_slot_final']==a.RECOVERY_ROOT+f"/slots/slot-{c['slot']}/final.json",
             'descriptor differs from closed recovery cell')
        expected_manifest=a.PRODUCER_ROOT+'/manifest.json' if i in (0,12,16,20) else a.RECOVERY_ROOT+'/release.json'
        need(d['producer_manifest_path']==expected_manifest,'descriptor recovery manifest path differs')
    return recovery
