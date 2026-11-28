#!/usr/bin/env python3
"""File-only own32 audit. No scheduler, policy loader, claims, or rollout path."""
import builtins
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import stat
import sys
import threading
import time
import types

PINS = {'journal': 'eea1d794eceeafa51da3fe504164d93c08144da398ec94434520e5c13a1f3c0f',
        'reviews': '4a9f26aba893e3891e0755dc5b5589648faf4930b01d1f8510d9ba38076c6798',
        'measurements': '3e51f1e737625b3111965953463aa681a242d46c09c294684baf3e9350b2a2ec',
        'sealer': '86c98160bd9bda67ca54d4600a73c1280ee38917304e200ee0b348e6cf1c29e0',
        'supervisor': '565bb43027d8c9a98505603985d7a95b8f54c093c51e6cbcb2ba947f1507c4fd'}
JSON_CAP = 8388608
OUTPUT_CAP = 88 * 1048576
RESERVE = 14176747520 + 64 * 1048576
QUOTA_ROOT = '/cephhome/eunikhilr'
EVIDENCE_ROOT = '/cephhome/eunikhilr/campaigns/z1-horizon-evaluation-20261027-staged-integration002/evidence-capacity006/recorded-audits'

def require(value, message):
    if not value: raise ValueError(message)

def path(value):
    require(isinstance(value, str), 'path must be text')
    p = Path(value)
    require(p.is_absolute() and str(p) == value and '..' not in p.parts, 'canonical absolute path required')
    require(not any(q.is_symlink() for q in (p, *p.parents)), 'symlink path forbidden')
    return p

def read(p, cap=JSON_CAP, *, role='control'):
    require(role in ('control', 'immutable_runtime'), 'read input role required')
    p = path(str(p)); fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        before = os.fstat(fd)
        require(stat.S_ISREG(before.st_mode) and before.st_nlink >= 1 and (role == 'immutable_runtime' or before.st_nlink == 1) and before.st_size <= cap, 'bounded regular input required')
        with os.fdopen(fd, 'rb', closefd=False) as stream: data = stream.read(cap + 1)
        after = os.fstat(fd)
        require(len(data) <= cap and (before.st_dev, before.st_ino, before.st_nlink, before.st_size, before.st_mtime_ns, before.st_ctime_ns) == (after.st_dev, after.st_ino, after.st_nlink, after.st_size, after.st_mtime_ns, after.st_ctime_ns), 'input changed or exceeded bound')
        return data
    finally: os.close(fd)

def read_ref(ref, cap=JSON_CAP, *, role='control'):
    require(isinstance(ref, dict) and set(ref) == {'path', 'sha256'} and isinstance(ref['sha256'], str) and re.fullmatch('[0-9a-f]{64}', ref['sha256']), 'exact reference schema')
    data = read(path(ref['path']), cap, role=role)
    require(hashlib.sha256(data).hexdigest() == ref['sha256'], 'reference SHA differs')
    return data

def bounded_tree(root, rv, *, role='raw'):
    require(role in ('raw', 'source'), 'tree input role required')
    cap = 536870912 if role == 'source' else 167772160
    total = count = 0
    for p in root.rglob('*'):
        info = p.lstat(); count += 1
        require(count <= 8192 and (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode)), 'bounded regular tree required')
        if stat.S_ISREG(info.st_mode):
            total += info.st_size
            require(total <= cap and info.st_nlink == 1, 'tree byte or hardlink cap')
            if p.suffix == '.json': read(p)
    return rv.inventory(root)

def load_sources(sources):
    require(isinstance(sources, dict) and set(sources) == set(PINS), 'exact pinned source closure required')
    raw = {}
    for name in PINS:
        require(isinstance(sources[name], dict) and sources[name].get('sha256') == PINS[name], 'pinned source differs: ' + name)
        raw[name] = read_ref(sources[name], 1048576)
    modules = {}
    def local_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name in modules: return modules[name]
        require(not level and name.split('.')[0] in sys.stdlib_module_names, 'non-stdlib import forbidden')
        return builtins.__import__(name, globals, locals, fromlist, level)
    for name in ('journal', 'reviews', 'measurements', 'sealer'):
        module = types.ModuleType('recorded006_' + name); module.__file__ = sources[name]['path']
        module.__dict__['__builtins__'] = dict(vars(builtins), __import__=local_import)
        exec(compile(raw[name], module.__file__, 'exec'), module.__dict__); modules[name] = module
    w = modules['sealer']
    require(Path(w.__file__).parent.parent / 'package/supervisor/cpu_supervisor.py' == path(sources['supervisor']['path']), 'physical consumer path differs')
    c = w.load_consumer()
    return modules['journal'], modules['reviews'], modules['measurements'], w, c

def audit(request):
    keys = {'schema', 'sources', 'release', 'index', 'job_id', 'raw_root', 'audit_output', 'quota_root', 'wall_seconds', 'historical_file_only'}
    require(isinstance(request, dict) and set(request) == keys and request['schema'] == 'z1_recorded_own32_audit006_v1', 'exact recorded-only request schema')
    index = request['index']
    require(type(index) is int and index in (0, 3, 6, 9, 12, 15) and type(request['historical_file_only']) is bool and (index != 0 or request['historical_file_only']), 'own32 index; zero requires historical file-only regression')
    require(isinstance(request['job_id'], str) and re.fullmatch('[1-9][0-9]{0,19}', request['job_id']), 'actual scheduler job ID required')
    require(type(request['wall_seconds']) is int and 1 <= request['wall_seconds'] <= 600, 'bounded wall seconds required')
    deadline = time.monotonic() + request['wall_seconds']
    j, rv, m, w, c = load_sources(request['sources'])
    release = j.decode(read_ref(request['release']))
    require(isinstance(release, dict) and release.get('status') == 'ADMITTED_ONCE' and 'manifest' in release, 'actual finite release required')
    manifest = j.decode(read_ref(release['manifest']))
    authority = j.decode(read_ref(manifest['authority'])); read_ref(manifest['authority_archive'])
    require(c.load_release(request['release']['path']) == manifest, 'actual565 release differs')
    if authority.get('execution_phase') == 'remaining_own32':
        first = j.decode(read_ref(authority['first_qualification_seal']))
        first_root = path(first['raw_root']); first_before = bounded_tree(first_root, rv)
        for key in ('supervisor_terminal', 'hardware_prolog', 'independent_backup'): read_ref(first[key])
    c.require_selected(manifest, index)
    if authority.get('execution_phase') == 'remaining_own32': rv.unchanged(first_root, first_before)
    require(request['quota_root'] == QUOTA_ROOT, 'exact global Ceph quota root required')
    slot = manifest['slots'][index]; expected = slot['intent']; root = path(request['raw_root'])
    require(str(root) == expected['output_root'], 'raw root differs from manifest slot')
    require(expected['scope'] == 'own_cpu32' and expected['attempts'] == 32, 'own32 only')
    out = path(request['audit_output']); quota = path(request['quota_root'])
    evidence = path(EVIDENCE_ROOT)
    require(evidence.is_dir() and evidence in out.parents, 'output must be a strict descendant of the real dedicated evidence root')
    protected = [root, Path(c.CLAIM_ROOT), *[path(s['private_root']) for s in manifest['slots']], *[path(s['intent']['output_root']) for s in manifest['slots']], path(expected['source_root'])]
    protected += [path(ref['path']).parent for ref in request['sources'].values()] + [path(request['release']['path'])]
    require(not out.exists() and out.parent.is_dir() and quota.is_dir() and quota in out.parents, 'fresh existing-parent output inside quota required')
    require(all(out != p and p not in out.parents and out not in p.parents for p in protected), 'output overlaps protected input root')
    before = bounded_tree(root, rv)
    intent = j.decode(read(root / 'intent.json'))
    require(all(intent.get(k) == expected.get(k) for k in (*rv.IDENTITIES, 'scope', 'attempts', 'cases', 'evaluation_seed', 'output_root')), 'recorded intent differs from selected slot')
    bounded_tree(path(intent['source_root']), rv, role='source')
    for group in ('source_files', 'asset_files', 'package_files', 'runtime_files', 'training_evidence'):
        for ref in intent[group]: read_ref(ref, 201326592, role='immutable_runtime' if group == 'runtime_files' else 'control')
    for name in ('manifest', 'terminal', 'completion', 'config', 'live499', 'backup'): read_ref(slot['training_bindings'][name])
    read_ref(intent['python'], 201326592); read_ref(slot['training_bindings']['checkpoint'], 201326592)
    require(intent['supervisor_context']['release_path'] == request['release']['path'] and intent['supervisor_context']['release_sha256'] == request['release']['sha256'], 'recorded release binding differs')
    context = dict(deadline=deadline, stop=threading.Event()); used = 0
    def guard(n):
        nonlocal used
        rv.check_context(context, preserving=True)
        require(used + n <= OUTPUT_CAP, '88MiB output role cap')
        free = int(os.getxattr(quota, 'ceph.quota.max_bytes')) - int(os.getxattr(quota, 'ceph.dir.rbytes'))
        require(free >= RESERVE + n, 'full R plus 64MiB and pending write quota required')
        used += n
    def write(name, value):
        data = j.encoded(value) + b'\n'; require(len(data) <= JSON_CAP, 'output JSON cap'); guard(len(data))
        p = out / name; fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, 'wb') as stream: stream.write(data); stream.flush(); os.fsync(stream.fileno())
        j.sync_directory(out); return rv.reference(p)
    guard(0); out.mkdir(mode=0o700); j.sync_directory(out.parent)
    identity = dict(index=index, job_id=request['job_id'], policy_id=intent['policy']['policy_id'], arm=intent['policy']['arm'], training_seed=intent['policy']['training_seed'], bank=None, release=request['release'], intent=rv.reference(root / 'intent.json'))
    def emit_case(case_id, result):
        return write(case_id + '-measurement.json', m.case_shard(out, case_id, result, identity, guard, context))
    try:
        write('request.json', request)
        computation = rv.review_recorded(w, c, intent, root, slot, identity, emit_case, context)
        computation['adapter_raw_atime_changes'] = rv.unchanged(root, before)
        computation_ref = write('computation.json', computation)
        refs = {kind: write(kind + '-review.json', value) for kind, value in rv.promoted_reviews(computation).items()}
        return dict(status='PASS', computation=computation_ref, reviews=refs, audit_output=str(out))
    except BaseException as exc:
        try:
            drift = rv.unchanged(root, before)
            write('failure.json', dict(status='HOLD', error=type(exc).__name__, reason=str(exc)[:2048], atime_changes=drift, retry_allowed=False))
        except BaseException: pass
        raise

def main():
    def expired(*_): raise TimeoutError('audit deadline expired')
    signal.signal(signal.SIGALRM, expired); signal.alarm(600)
    require(len(sys.argv) <= 2, 'usage: vega_recorded_audit006.py [request.json|-]')
    data = read(sys.argv[1], 1048576) if len(sys.argv) == 2 and sys.argv[1] != '-' else sys.stdin.buffer.read(1048577)
    require(len(data) <= 1048576, 'request byte cap')
    def pairs(items):
        result = {}
        for key, value in items: require(key not in result, 'duplicate request key'); result[key] = value
        return result
    request = json.loads(data, object_pairs_hook=pairs, parse_constant=lambda _: require(False, 'nonfinite request'))
    signal.alarm(min(600, max(1, request.get('wall_seconds', 600))))
    try: print(json.dumps(audit(request), sort_keys=True, allow_nan=False))
    finally: signal.alarm(0)

if __name__ == '__main__':
    try: main()
    except Exception as error:
        print(json.dumps(dict(status='HOLD', error=type(error).__name__, reason=str(error)[:2048])), file=sys.stderr); sys.exit(1)
