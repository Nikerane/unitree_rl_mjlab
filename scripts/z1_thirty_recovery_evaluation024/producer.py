"""File-only deferred checkpoint binding. No authority creation or model imports."""
import importlib
from pathlib import Path
import re
import sys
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
    """Shared actual-file mixed producer join, including historical audits."""
    d=binding['descriptor'];i=d['training_cell_index'];line=binding['producer_lineage']
    expected_sha=training_manifest_sha(recovery,i)
    need(line['training_manifest_sha256']==expected_sha and line['recovery_release_sha256']==digest(recovery), 'mixed execution/recovery identity differs')
    seal=resolved['cell_seals'].get(str(i),resolved['cell_seals'].get(i))
    need(type(seal) is dict and seal.get('training_cell')==d['training_cell'] and seal.get('updates')==500 and seal.get('common_step_counter')==12000,'closed full500 seal required')
    selected=seal.get('checkpoints',{}).get(str(d['checkpoint_label']),{})
    for key in ('checkpoint','live'):
        need(canonical(binding.get(key))==canonical(selected.get(key)),
             'sealed selected reference differs: '+key)
    need(canonical(binding.get('initial'))==canonical(seal.get('files',{}).get('initial')),
         'sealed initial reference differs')
    verify(binding['completion'],expected_path=d['producer_cell_final'])
    complete=read(binding['completion']['path'])
    retained=i in (0,12,16,20)
    expected=(dict(status='COMPLETE',index=i,manifest_sha256=a.PRODUCER_SHA,artifacts=seal) if retained else
        dict(schema='z1_recovery_train_complete024',status='COMPLETE',index=i,release_sha256=digest(recovery),execution_contract_sha256=expected_sha,artifacts=seal))
    need(canonical(complete)==canonical(expected),'actual mixed cell completion differs')
    need(line['category']==recovery['cells'][i]['category'],'producer category differs')
    slot=d['training_slot'];verify(binding['slot_final'],expected_path=d['producer_slot_final'])
    final=read(binding['slot_final']['path'])
    need(canonical(final)==canonical(resolved['slot_finals'][slot]),'mixed final changed after binding')
    need(final.get('schema')=='z1_recovery_slot_final024' and final.get('status')=='COMPLETE_MIXED_PRODUCERS'
         and final.get('release_sha256')==digest(recovery) and final.get('grant_sha256')==resolved.get('recovery_grant_sha256')
         and final.get('retry') is False and type(final.get('slot')) is int and final['slot']==slot,
         'mixed slot final identity differs')
    mixed=resolved['slot_seals'][slot]
    for key in ('slot','trained_here','retained_verified','cells'):
        need(canonical(final.get(key))==canonical(mixed.get(key)),'mixed final recorded seal differs')
    need(type(final.get('allocation')) is dict and type(final['allocation'].get('slurm_job_id')) is str
         and final['allocation']['slurm_job_id']==resolved['producer_jobs'][slot], 'mixed final actual allocation differs')
    if retained:
        from z1_training_recovery024.worker import OLD_FAILED_SLOT_REFS
        ref=line['old_failed_slot_final']
        need(canonical(ref)==canonical(OLD_FAILED_SLOT_REFS[slot]),'captured immutable old final ref differs')
        verify(ref,expected_path=a.PRODUCER_ROOT+f'/slots/slot-{slot}/final.json')
        old=read(ref['path'])
        need(old.get('schema')=='z1_thirty_slot020' and old.get('status')=='FAILED_NO_RETRY' and old.get('manifest_sha256')==a.PRODUCER_SHA and old.get('slot')==slot and old.get('job_id')==a.PRODUCER_JOBS[slot], 'actual old FAILED allocation provenance differs')
    else:
        need(line['old_failed_slot_final'] is None,'fresh cell cannot claim retained failed slot provenance')
    return binding


def collect_completed_producer(release, grant, *, now):
    a.validate_grant(release,grant,now=now);verify_package(release)
    path=Path(release['producer_manifest']['path'])
    need(sha_file(path)==a.PRODUCER_SHA,'original science manifest bytes differ')
    producer=validate_producer(read_json(path))
    recovery=verified_recovery(release)
    _,artifacts=frozen_producer_modules(producer)
    worker=importlib.import_module('z1_training_recovery024.worker')
    training_grant=verified_recovery_grant(release,recovery)
    audit=worker.audit_whole_campaign(recovery,training_grant,frozen_artifacts=artifacts)
    need(audit['status']=='FULL30_MIXED_VERIFIED_NO_AUTHORITY','full30 mixed producer audit required')
    by_cell={r['index']:r for r in audit['cells']}
    bindings=resolve_case_references(by_cell)
    finals=[read_json(Path(a.RECOVERY_ROOT)/'slots'/f'slot-{s}'/'final.json') for s in range(9)]
    resolved=dict(schema='z1_thirty_evaluation_resolved023',release_sha256=digest(release),grant_sha256=digest(grant),
        producer_manifest_sha256=a.PRODUCER_SHA,recovery_release_sha256=digest(recovery),source_manifest_sha256=digest(producer['source_files']),
        status='PRODUCER_VERIFIED_QUOTA_NOT_ADMITTED',cases=bindings,cell_seals=by_cell,slot_seals=audit['slots'],slot_finals=finals,
        producer_jobs=audit['producer_jobs'],recovery_grant_sha256=digest(training_grant))
    for bound in bindings:
        d=bound['descriptor'];i=d['training_cell_index'];slot=d['training_slot']
        for key in ('checkpoint','live'):verify_ref(bound[key])
        live=read_json(bound['live']['path'])
        need(live.get('iteration')==d['checkpoint_label'] and live.get('common_step_counter')==d['expected_common_step_counter']
             and live.get('checkpoint_sha256')==bound['checkpoint']['sha256'],'selected live hash/clock differs')
        initial_path=Path(d['producer_case_output'])/'initial-state.json';initial=read_json(initial_path)
        bound.update(initial=reference(initial_path),impact_speed_contract=initial['contract'],completion=reference(d['producer_cell_final']),slot_final=reference(d['producer_slot_final']),
            producer_lineage=dict(category=recovery['cells'][i]['category'],training_manifest_sha256=training_manifest_sha(recovery,i),recovery_release_sha256=digest(recovery),
                old_failed_slot_final=worker.retained_failed_slot_reference(recovery,i) if i in (0,12,16,20) else None))
        verify_binding_lineage(bound,resolved,recovery)
        # Validate the saved full family marker/contract before binder publication,
        # without loading checkpoints or constructing any physical environment.
        from .records import record_for_binding
        record_for_binding(bound,resolved['source_manifest_sha256'])
    return resolved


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
