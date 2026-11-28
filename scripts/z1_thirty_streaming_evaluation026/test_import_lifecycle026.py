"""Pure regression for the repaired026 cross-caller import lifecycle.

Runs real verify_inputs -> read_binding -> validate_resolved_cell -> _context.
Only external inventory/authority/files and import side effects are substituted.
No scientific module code, checkpoint, claim, job or physical call is executed.
"""
import importlib
from importlib.machinery import ModuleSpec
from pathlib import Path
import sys
import types
import pytest

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
from z1_thirty_streaming_evaluation026 import operations as o,producer as p,release as a,case_proof
from z1_thirty_streaming_evaluation026.files import canonical


class ReachedValidatedContext(Exception):
    """Harness marker after the shared frozen-import boundary, before science."""


@pytest.fixture
def lifecycle(tmp_path,monkeypatch):
    # Avoid inheriting any unrelated test-runner scripts namespace. These are
    # restored by pytest; the fake import below creates only inert sentinels.
    for name in list(sys.modules):
        if name=='scripts' or name.startswith('scripts.'):
            monkeypatch.delitem(sys.modules,name)
    monkeypatch.setattr(p,'_FROZEN_MODULES',None)
    monkeypatch.setattr(p,'_FROZEN_IDENTITY',None)
    monkeypatch.setattr(sys,'path',list(sys.path))
    calls=[]
    source=tmp_path/'frozen'
    package=source/'scripts'/'z1_timing_noise020'
    package.mkdir(parents=True)
    for member in ('admission.py','artifacts.py'):(package/member).write_text('# inert pure test fixture\n')
    frozen=dict(source_root=str(tmp_path/'frozen'),source_files={f'scripts/z1_timing_noise020/{name}':a.PRODUCER_SHA for name in ('admission.py','artifacts.py')},
        python=dict(path=o.PYTHON,resolved=str(Path(o.PYTHON).resolve()),sha256=a.PRODUCER_SHA))
    release=dict(root=str(tmp_path/'evaluation'),package_root=str(tmp_path/'package'),
                 producer_manifest={'path':str(tmp_path/'manifest.json')})
    grant=dict(issued_epoch=0,expires_epoch=100)
    resolved=dict(cell_index=0,phase='early',cases=[None]*60)
    for i in (0,1):resolved['cases'][i]={'descriptor':a.case_for_index(i)}
    path=Path(release['root'])/'bindings'/'cell-00'/'resolved.json'
    path.parent.mkdir(parents=True);path.write_bytes(canonical(resolved))
    actual_read=o.read_json
    def read(path,**kwargs):
        return frozen if str(path)==release['producer_manifest']['path'] else actual_read(path,**kwargs)
    monkeypatch.setattr(o,'read_json',read);monkeypatch.setattr(p,'read_json',read)
    monkeypatch.setattr(o,'sha_file',lambda path:a.PRODUCER_SHA)
    monkeypatch.setattr(p,'sha_file',lambda path:a.PRODUCER_SHA)
    monkeypatch.setattr(a,'validate_grant',lambda *args,**kwargs:None)
    monkeypatch.setattr(a,'validate_release',lambda *args:None)
    monkeypatch.setattr(p,'verify_package',lambda *args:None)
    monkeypatch.setattr(p,'validate_producer',lambda value:value)
    monkeypatch.setattr(p,'verify_frozen_files',lambda value:calls.append('inventory_checked'))
    monkeypatch.setattr(p,'verified_recovery',lambda release:{'fixture':'recovery'})
    monkeypatch.setattr(p,'verified_recovery_grant',lambda *args:{'fixture':'training_grant'})
    monkeypatch.setattr(case_proof,'verify_ownership',lambda *args:None)
    admission=types.ModuleType('scripts.z1_timing_noise020.admission')
    admission.__file__=str(package/'admission.py')
    admission.inventory_for=lambda producer:{'fixture':'inventory'}
    admission.verify_inventory=lambda inventory:calls.append('admission_checked')
    artifacts=types.ModuleType('scripts.z1_timing_noise020.artifacts')
    artifacts.__file__=str(package/'artifacts.py')
    worker=types.ModuleType('z1_training_recovery024.worker')
    worker.o=types.SimpleNamespace(verify_source=lambda recovery:(artifacts,None,None))
    def qualified(*args):raise ReachedValidatedContext('shared import initialization accepted')
    worker.qualification_proof=qualified
    actual_import=importlib.import_module
    def imports(name,*args,**kwargs):
        if name=='scripts.z1_timing_noise020.admission':
            calls.append('initialize_frozen_modules')
            namespace=types.ModuleType('scripts');namespace.__path__=[str(source/'scripts')]
            namespace.__spec__=ModuleSpec('scripts',loader=None,is_package=True)
            namespace.__spec__.submodule_search_locations=namespace.__path__
            monkeypatch.setitem(sys.modules,'scripts',namespace)
            monkeypatch.setitem(sys.modules,name,admission)
            return admission
        if name=='scripts.z1_timing_noise020.artifacts':
            monkeypatch.setitem(sys.modules,name,artifacts)
            return artifacts
        if name=='z1_training_recovery024.worker':return worker
        return actual_import(name,*args,**kwargs)
    monkeypatch.setattr(importlib,'import_module',imports)
    return release,grant,calls,tmp_path,frozen



def test_real_supervisor_initialize_then_read_binding(lifecycle):
    release,grant,calls,tmp,frozen=lifecycle
    o.verify_inputs(release,grant,now=1,initialize=True)
    assert p._FROZEN_MODULES is not None
    with pytest.raises(ReachedValidatedContext):o.read_binding(release,grant,0)
    assert calls.count('initialize_frozen_modules')==1
    assert not (Path(release['root'])/'claims').exists()


def test_reverse_order_and_repeated_context(lifecycle):
    release,grant,calls,tmp,frozen=lifecycle
    with pytest.raises(ReachedValidatedContext):p._context(release)
    o.verify_inputs(release,grant,now=1,initialize=True)
    with pytest.raises(ReachedValidatedContext):o.read_binding(release,grant,0)
    with pytest.raises(ReachedValidatedContext):p._context(release)
    assert calls.count('initialize_frozen_modules')==1
    assert calls.count('inventory_checked')>=4


def test_reuse_entrypoint_without_initialize_flag(lifecycle):
    release,grant,calls,tmp,frozen=lifecycle
    o.verify_inputs(release,grant,now=1,initialize=False)
    with pytest.raises(ReachedValidatedContext):o.read_binding(release,grant,0)
    assert calls.count('initialize_frozen_modules')==1


def test_real_child_setup_stops_before_any_child_claim(lifecycle,monkeypatch,tmp_path):
    release,grant,calls,tmp,frozen=lifecycle
    intent=dict(release=release,grant=grant,index=0)
    path=tmp_path/'fixture-intent.json';path.write_bytes(canonical(intent))
    monkeypatch.setattr(o,'validate_child_invocation',lambda *args:{})
    monkeypatch.setattr(a,'validate_cpu_allocation',lambda *args:None)
    monkeypatch.setattr(o.os,'sched_getaffinity',lambda pid:{0,1},raising=False)
    # The actual execute_child calls real verify_inputs and real read_binding.
    # Marker is raised before limits, child claims or physical integration.
    with pytest.raises(ReachedValidatedContext):o.execute_child(path,a.PRODUCER_SHA)
    assert calls.count('initialize_frozen_modules')==1
    assert not (Path(release['root'])/'claims').exists()


@pytest.mark.parametrize('kind',['admission','artifacts','namespace','deleted','foreign_module','foreign_path','package_path','producer','root','partial_cache','cached_tuple','spec_path','spec_object','equivalent_path_object'])
def test_reuse_rejects_identity_origin_namespace_and_producer_tampering(lifecycle,monkeypatch,kind):
    release,grant,calls,tmp,frozen=lifecycle
    p.ensure_frozen_producer_modules(frozen)
    if kind in ('admission','artifacts'):
        name='scripts.z1_timing_noise020.'+kind
        old=sys.modules[name];replacement=types.ModuleType(name);replacement.__file__=old.__file__
        monkeypatch.setitem(sys.modules,name,replacement)
    elif kind=='namespace':monkeypatch.setattr(sys.modules['scripts'],'__path__',[str(tmp/'outside')])
    elif kind=='deleted':monkeypatch.delitem(sys.modules,'scripts.z1_timing_noise020.artifacts')
    elif kind=='foreign_module':monkeypatch.setitem(sys.modules,'scripts.evil',types.ModuleType('scripts.evil'))
    elif kind=='foreign_path':monkeypatch.setattr(sys.modules['scripts.z1_timing_noise020.artifacts'],'__file__',str(tmp/'outside.py'))
    elif kind=='package_path':monkeypatch.setattr(sys.modules['scripts.z1_timing_noise020.artifacts'],'__path__',[str(tmp/'outside')],raising=False)
    elif kind=='producer':frozen=dict(frozen,extra='changed')
    elif kind=='root':frozen=dict(frozen,source_root=str(tmp/'other'))
    elif kind=='partial_cache':monkeypatch.setattr(p,'_FROZEN_IDENTITY',None)
    elif kind=='spec_path':monkeypatch.setattr(sys.modules['scripts'].__spec__,'submodule_search_locations',[str(tmp/'outside')])
    elif kind=='spec_object':
        spec=ModuleSpec('scripts',loader=None,is_package=True);spec.submodule_search_locations=sys.modules['scripts'].__path__
        monkeypatch.setattr(sys.modules['scripts'],'__spec__',spec)
    elif kind=='equivalent_path_object':monkeypatch.setattr(sys.modules['scripts'],'__path__',tuple(list(sys.modules['scripts'].__path__)))
    elif kind=='cached_tuple':monkeypatch.setattr(p,'_FROZEN_MODULES',(object(),object()))
    with pytest.raises(ValueError):p.ensure_frozen_producer_modules(frozen)
    assert calls.count('initialize_frozen_modules')==1


def test_initial_ambient_module_still_refused(lifecycle,monkeypatch):
    release,grant,calls,tmp,frozen=lifecycle
    monkeypatch.setitem(sys.modules,'src',types.ModuleType('src'))
    with pytest.raises(ValueError,match='ambient scientific/producer modules refused'):
        p.ensure_frozen_producer_modules(frozen)
    assert p._FROZEN_MODULES is None and p._FROZEN_IDENTITY is None
    assert calls.count('initialize_frozen_modules')==0


def test_failed_partial_initialization_never_publishes_cache(lifecycle,monkeypatch):
    release,grant,calls,tmp,frozen=lifecycle
    original=importlib.import_module
    def fail_artifacts(name,*args,**kwargs):
        if name=='scripts.z1_timing_noise020.artifacts':raise ImportError('fixture partial import')
        return original(name,*args,**kwargs)
    monkeypatch.setattr(importlib,'import_module',fail_artifacts)
    with pytest.raises(ImportError,match='fixture partial import'):p.ensure_frozen_producer_modules(frozen)
    assert p._FROZEN_MODULES is None and p._FROZEN_IDENTITY is None
    # The partial namespace remains evidence; a retry cannot silently adopt it.
    with pytest.raises(ValueError,match='ambient scientific/producer modules refused'):
        p.ensure_frozen_producer_modules(frozen)


def test_reuse_rechecks_inventory_and_rejects_changed_bytes(lifecycle,monkeypatch):
    release,grant,calls,tmp,frozen=lifecycle
    p.ensure_frozen_producer_modules(frozen)
    def fail_inventory(value):raise ValueError('fixture frozen bytes changed')
    monkeypatch.setattr(p,'verify_frozen_files',fail_inventory)
    with pytest.raises(ValueError,match='fixture frozen bytes changed'):p.ensure_frozen_producer_modules(frozen)


def test_new_legitimate_loaded_module_becomes_identity_pinned(lifecycle,monkeypatch):
    release,grant,calls,tmp,frozen=lifecycle
    # The manifest already includes this file before the cache is established.
    frozen['source_files']['scripts/later.py']=a.PRODUCER_SHA
    p.ensure_frozen_producer_modules(frozen)
    module=types.ModuleType('scripts.later');module.__file__=str(tmp/'frozen'/'scripts'/'later.py')
    monkeypatch.setitem(sys.modules,'scripts.later',module)
    p.ensure_frozen_producer_modules(frozen)
    replacement=types.ModuleType('scripts.later');replacement.__file__=module.__file__
    monkeypatch.setitem(sys.modules,'scripts.later',replacement)
    with pytest.raises(ValueError,match='module object changed'):p.ensure_frozen_producer_modules(frozen)
