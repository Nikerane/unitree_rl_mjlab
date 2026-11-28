"""Small standard-library strict encoding and read-only reference helpers."""
import hashlib
import json
from pathlib import Path
import re
import stat


def need(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        need(key not in result, 'duplicate JSON key')
        result[key] = value
    return result


def decode(body):
    return json.loads(body, object_pairs_hook=_pairs,
                      parse_constant=lambda value: need(False, 'nonfinite JSON'))


def check_ref(ref):
    need(type(ref) is dict and set(ref) == {'path', 'sha256', 'size'}, 'reference fields differ')
    p = Path(ref['path'])
    need(p.is_absolute() and str(p) == ref['path'] and '..' not in p.parts, 'reference path differs')
    need(type(ref['sha256']) is str and re.fullmatch('[0-9a-f]{64}', ref['sha256']), 'invalid SHA256')
    need(type(ref['size']) is int and ref['size'] > 0, 'invalid reference size')


def verify_ref(ref):
    check_ref(ref)
    path = Path(ref['path'])
    for part in (path, *path.parents):
        need(not part.is_symlink(), 'symlink forbidden')
    need(stat.S_ISREG(path.stat().st_mode), 'regular file required')
    need(path.stat().st_size == ref['size'], 'reference size changed')
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            h.update(block)
    need(h.hexdigest() == ref['sha256'], 'reference content changed')
