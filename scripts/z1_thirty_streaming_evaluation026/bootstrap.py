"""Exact isolated entrypoint; verifies package closure before package imports."""
import hashlib
import json
import os
from pathlib import Path
import stat
import sys

ROOT = Path('/cephhome/eunikhilr/campaigns/z1-thirty-evaluation-20261031-recovery-v1/stream026')
PACKAGE = ROOT/'package'/'z1_thirty_streaming_evaluation026'
PYTHON = '/cephhome/eunikhilr/repos/unitree_rl_mjlab/.venv/bin/python'


def need(value,message):
    if not value:raise ValueError(message)


def read_json(path):
    need(path.stat().st_size <= 4*1024**2, 'bootstrap JSON byte cap')
    def pairs(items):
        result = {}
        for key,value in items:
            need(key not in result,'duplicate JSON key');result[key] = value
        return result
    return json.loads(path.read_bytes(),object_pairs_hook=pairs,
                      parse_constant=lambda _:need(False,'nonfinite JSON'))


def main():
    need(sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode, 'exact -B -I -S required')
    need(sys.executable == PYTHON and Path(__file__) == PACKAGE/'bootstrap.py', 'qualified entrypoint origin differs')
    for stream in (sys.stdout,sys.stderr):
        if hasattr(stream,'reconfigure'):stream.reconfigure(line_buffering=True,write_through=True)
    release_path = ROOT/'release.json'; grant_path = ROOT/'grant.json'
    for p in (release_path,grant_path):
        need(not any(q.is_symlink() for q in (p,*p.parents)) and stat.S_ISREG(p.stat().st_mode), 'regular root metadata required')
    release = read_json(release_path); grant = read_json(grant_path)
    need(release.get('root') == str(ROOT) and release.get('package_root') == str(PACKAGE), 'closed package root differs')
    canonical = json.dumps(release,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    need(grant.get('release_sha256') == hashlib.sha256(canonical).hexdigest(), 'separate root grant differs')
    actual = set()
    for path in PACKAGE.rglob('*'):
        need(not path.is_symlink(), 'package symlink forbidden')
        if path.is_dir():continue
        need(stat.S_ISREG(path.stat().st_mode), 'regular package files required')
        actual.add(str(path.relative_to(PACKAGE)))
    need(actual == set(release['package_files']), 'bootstrap package closure differs')
    for name,pin in release['package_files'].items():
        rel = Path(name)
        need(not rel.is_absolute() and '..' not in rel.parts and str(rel) == name, 'package member path differs')
        h = hashlib.sha256()
        with (PACKAGE/rel).open('rb') as stream:
            for block in iter(lambda:stream.read(1024**2),b''):h.update(block)
        need(h.hexdigest() == pin,'bootstrap package bytes differ')
    sys.path.insert(0,str(PACKAGE.parent))
    from z1_thirty_streaming_evaluation026.__main__ import main as run
    return run(release=release,grant=grant)


if __name__ == '__main__':
    try:raise SystemExit(main())
    except Exception as exc:
        print(json.dumps(dict(status='FAILED_NO_RETRY' if getattr(exc,'claim_consumed',False) else 'ADMISSION_REFUSED',error=type(exc).__name__+': '+str(exc))),file=sys.stderr,flush=True)
        raise SystemExit(1)
