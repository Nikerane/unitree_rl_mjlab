"""Isolated root bootstrap. Package bytes are authenticated before package imports."""
import hashlib
import json
from pathlib import Path
import stat
import sys
ROOT=Path('/cephhome/eunikhilr/campaigns/z1-training-thirty-20261031-recovery-v1')
PACKAGE=ROOT/'package/z1_training_recovery024'
PYTHON='/cephhome/eunikhilr/repos/unitree_rl_mjlab/.venv/bin/python'


def need(ok,message):
    if not ok:raise ValueError(message)

def regular(path):
    need(not any(p.is_symlink()for p in(path,*path.parents))and stat.S_ISREG(path.stat().st_mode),'regular bootstrap file required')
    return path

def read(path):
    regular(path);need(path.stat().st_size<=16*1024**2,'bootstrap JSON cap')
    def pairs(items):
        result={}
        for k,v in items:need(k not in result,'duplicate JSON key');result[k]=v
        return result
    return json.loads(path.read_bytes(),object_pairs_hook=pairs,parse_constant=lambda _:need(False,'nonfinite JSON'))

def sha(path):
    h=hashlib.sha256()
    with regular(path).open('rb')as f:
        for chunk in iter(lambda:f.read(1024**2),b''):h.update(chunk)
    return h.hexdigest()

def main():
    need(sys.executable==PYTHON and sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode,'qualified exact -B -I -S required')
    need(Path(__file__)==PACKAGE/'bootstrap.py','bootstrap import origin differs')
    r=read(ROOT/'release.json');g=read(ROOT/'grant.json')
    canonical=json.dumps(r,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    need(g.get('release_sha256')==hashlib.sha256(canonical).hexdigest()and r.get('root')==str(ROOT),'root grant/release join differs')
    ref=g['package_manifest_ref'];path=Path(ref['path'])
    need(path==ROOT/'package-manifest.json'and path.stat().st_size==ref['size']and sha(path)==ref['sha256'],'package manifest differs')
    manifest=read(path);need(manifest.get('schema')=='z1_training_recovery_package024'and manifest.get('root')==str(PACKAGE),'package root differs')
    actual=set()
    for p in PACKAGE.rglob('*'):
        need(not p.is_symlink(),'package symlink forbidden')
        if p.is_dir():continue
        regular(p);actual.add(str(p.relative_to(PACKAGE)))
    need(actual==set(manifest['files']),'package closure differs')
    for name,pin in manifest['files'].items():
        rel=Path(name);need(not rel.is_absolute()and '..'not in rel.parts and str(rel)==name,'package path differs')
        need(sha(PACKAGE/rel)==pin,'package bytes differ')
    sys.path.insert(0,str(PACKAGE.parent))
    from z1_training_recovery024.__main__ import main as run
    return run(release=r,grant=g)


if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as exc:
        print(json.dumps(dict(status='FAILED_NO_RETRY'if getattr(exc,'claim_consumed',False)else'ADMISSION_REFUSED',error=type(exc).__name__+': '+str(exc))),file=sys.stderr,flush=True)
        raise SystemExit(1)
