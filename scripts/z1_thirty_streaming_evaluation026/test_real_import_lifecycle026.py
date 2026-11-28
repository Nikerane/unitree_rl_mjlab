"""Real on-disk imports and the actual supervisor's preclaim caller chain."""
import ast
import importlib
import json
from pathlib import Path
import subprocess
import sys
import types
import pytest
from .test_import_lifecycle026 import lifecycle,ReachedValidatedContext
from . import operations as o,producer as p,release as a


@pytest.mark.parametrize('optimized',[False,True])
@pytest.mark.parametrize('foreign_before',[False,True])
def test_real_import_machinery_intermediate_package_and_src_between_reuses(tmp_path,optimized,foreign_before):
    source=tmp_path/'frozen'
    files={
        'scripts/z1_timing_noise020/__init__.py':'# inert package\n',
        'scripts/z1_timing_noise020/admission.py':
            'def inventory_for(producer): return producer\ndef verify_inventory(value): return None\n',
        'scripts/z1_timing_noise020/artifacts.py':'MARKER="inert artifacts"\n',
        'src/__init__.py':'# inert src package\n',
        'src/nested/__init__.py':'# inert intermediate src package\n',
        'src/nested/helper.py':'MARKER="inert nested source"\n',
    }
    for name,body in files.items():
        path=source/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(body)
    # Full inventory admission is independently tested. Here it is explicitly
    # substituted so this tiny inert source tree can exercise real importlib,
    # real namespace/package registration and real SHA/origin checks.
    code=r'''
import hashlib,importlib,json,sys
from pathlib import Path
sys.path.insert(0,PACKAGE_PARENT)
from z1_thirty_streaming_evaluation026 import producer as p
source=Path(SOURCE)
producer=dict(source_root=str(source),source_files={str(f.relative_to(source)):hashlib.sha256(f.read_bytes()).hexdigest()for f in source.rglob('*.py')})
checks=[]
p.verify_frozen_files=lambda value:checks.append('inventory seam')
foreign=source.parent/'site';(foreign/'scripts').mkdir(parents=True)
(foreign/'scripts'/'check_rst_titles.py').write_text('IMPORTED_FOREIGN=True\n')
if FOREIGN_BEFORE:
    sys.path.insert(1,str(foreign))
    try:p.ensure_frozen_producer_modules(producer)
    except ValueError as exc:assert 'namespace'in str(exc)
    else:raise AssertionError('cold foreign namespace was adopted')
    assert p._FROZEN_MODULES is None and p._FROZEN_IDENTITY is None
    print(json.dumps(dict(status='PASS_COLD_FOREIGN_REJECTED',physical_starts=0,checkpoint_loads=0)))
    raise SystemExit(0)
first=p.ensure_frozen_producer_modules(producer)
assert 'scripts.z1_timing_noise020'in sys.modules
assert sys.modules['scripts.z1_timing_noise020'].__file__==str(source/'scripts/z1_timing_noise020/__init__.py')
module=importlib.import_module('src.nested.helper')
assert module.MARKER=='inert nested source'
# Real SITE contains an unrelated scripts namespace portion on Vega.
sys.path.insert(1,str(foreign))
second=p.ensure_frozen_producer_modules(producer)
assert first is second
try:importlib.import_module('scripts.check_rst_titles')
except ModuleNotFoundError:pass
else:raise AssertionError('foreign SITE module imported through owned namespace')
assert sys.modules['src'].__file__==str(source/'src/__init__.py')
assert sys.modules['src.nested'].__file__==str(source/'src/nested/__init__.py')
assert all(name in p._FROZEN_IDENTITY['loaded']for name in ('scripts','scripts.z1_timing_noise020','src','src.nested','src.nested.helper'))
for name,obj in p._FROZEN_IDENTITY['loaded'].items():
    if hasattr(obj,'__path__')and name!='scripts':assert Path(obj.__file__).name=='__init__.py'
assert not any(n=='torch'or n.startswith('torch.')or n=='mujoco'or n.startswith('mujoco.')for n in sys.modules)
# A real namespace change must still fail after legitimate reuse.
sys.modules['scripts'].__path__=(*sys.modules['scripts'].__path__,str(source/'foreign'))
try:p.ensure_frozen_producer_modules(producer)
except ValueError as exc:assert 'namespace'in str(exc)
else:raise AssertionError('foreign namespace was accepted')
print(json.dumps(dict(status='PASS_REAL_IMPORT_MACHINERY',loaded=sorted(p._FROZEN_IDENTITY['loaded']),inventory_checks=len(checks),scientific_code=False,checkpoint_loads=0,physical_starts=0)))
'''
    # Keep child invariants active under -O: lower assertions to explicit raises.
    class ExplicitChecks(ast.NodeTransformer):
        def visit_Assert(self,node):
            return ast.If(test=ast.UnaryOp(op=ast.Not(),operand=node.test),
                body=[ast.Raise(exc=ast.Call(func=ast.Name(id='AssertionError',ctx=ast.Load()),
                    args=[node.msg or ast.Constant(value='real import invariant failed')],keywords=[]),cause=None)],orelse=[])
    code=ast.unparse(ast.fix_missing_locations(ExplicitChecks().visit(ast.parse(code))))
    code='PACKAGE_PARENT='+repr(str(Path(__file__).resolve().parents[1]))+'\nSOURCE='+repr(str(source))+'\nFOREIGN_BEFORE='+repr(foreign_before)+'\n'+code
    argv=[sys.executable,'-B','-I','-S']+(['-O']if optimized else[])+['-c',code]
    result=subprocess.run(argv,capture_output=True,text=True,timeout=15)
    assert result.returncode==0,result.stdout+result.stderr
    report=json.loads(result.stdout)
    assert report['status']==('PASS_COLD_FOREIGN_REJECTED'if foreign_before else'PASS_REAL_IMPORT_MACHINERY')
    assert report['physical_starts']==0 and report['checkpoint_loads']==0


def test_actual_supervise_case_reaches_real_binding_context_before_claim(lifecycle,monkeypatch):
    release,grant,calls,tmp,frozen=lifecycle
    frozen['source_files']['scripts/z1_timing_noise020/processes.py']=a.PRODUCER_SHA
    backend=types.ModuleType('scripts.z1_timing_noise020.processes')
    backend.__file__=str(tmp/'frozen'/'scripts'/'z1_timing_noise020'/'processes.py')
    original_import=importlib.import_module
    def imports(name,*args,**kwargs):
        if name=='scripts.z1_timing_noise020.processes':
            monkeypatch.setitem(sys.modules,name,backend);return backend
        return original_import(name,*args,**kwargs)
    monkeypatch.setattr(importlib,'import_module',imports)
    monkeypatch.setattr(o,'validate_parent_invocation',lambda *args,**kwargs:None)
    monkeypatch.setattr(o,'process_argv',lambda pid:['pure-supervisor-fixture'])
    monkeypatch.setattr(o.os,'sched_getaffinity',lambda pid:{0,1},raising=False)
    # Stub timers/signals to keep this pure harness independent of app timers.
    monkeypatch.setattr(o.signal,'getitimer',lambda *args:(0.,0.))
    monkeypatch.setattr(o.signal,'getsignal',lambda *args:None)
    monkeypatch.setattr(o.signal,'signal',lambda *args:None)
    monkeypatch.setattr(o.signal,'setitimer',lambda *args:None)
    def forbid_claim(*args,**kwargs):pytest.fail('preclaim marker reached a claim write')
    monkeypatch.setattr(o,'consume_claim',forbid_claim)
    result=o.supervise_case(release,grant,0,quota_free=lambda:10**12,clock=lambda:1,wall_clock=lambda:1)
    assert result['status']=='ADMISSION_REFUSED' and result['claim_consumed']is False
    assert result['error']=='ReachedValidatedContext: shared import initialization accepted'
    assert 'ambient scientific/producer modules refused'not in result['error']
    assert calls.count('initialize_frozen_modules')==1
    assert not (Path(release['root'])/'claims').exists()
