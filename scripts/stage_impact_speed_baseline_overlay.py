"""Build or verify the exact source overlay used by the Vega baseline job."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


OVERLAY_FILES = {
    "scripts/evaluate_impact_speed.py": "evaluate_impact_speed.py",
    "scripts/vega_impact_speed_baseline.py": "vega_impact_speed_baseline.py",
    "scripts/analyze_impact_speed_baseline.py": "analyze_impact_speed_baseline.py",
    "scripts/contact_trace.py": "scripts/contact_trace.py",
    "scripts/impact_speed_interventions.py": "scripts/impact_speed_interventions.py",
    "scripts/impact_speed_observer.py": "scripts/impact_speed_observer.py",
    "scripts/cat_dose_audit.py": "scripts/cat_dose_audit.py",
    "scripts/stage_impact_speed_baseline_overlay.py": "stage_impact_speed_baseline_overlay.py",
}
DEPENDENCY_MODULES = (
    "contact_trace", "impact_speed_interventions", "impact_speed_observer", "cat_dose_audit",
)
EVALUATOR_SCRIPTS = (
    "evaluate_impact_speed.py", "vega_impact_speed_baseline.py", "analyze_impact_speed_baseline.py",
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_manifest(overlay: Path) -> None:
    relative_paths = sorted((*OVERLAY_FILES.values(), "scripts/__init__.py"))
    lines = [f"{file_sha256(overlay / relative)}  {relative}\n" for relative in relative_paths]
    (overlay / "overlay.sha256").write_text("".join(lines))


def verify_manifest(overlay: Path) -> dict[str, str]:
    manifest = overlay / "overlay.sha256"
    if not manifest.is_file():
        raise ValueError(f"overlay hash manifest missing: {manifest}")
    expected = {}
    for line_number, line in enumerate(manifest.read_text().splitlines(), 1):
        pieces = line.split(maxsplit=1)
        if len(pieces) != 2 or len(pieces[0]) != 64:
            raise ValueError(f"invalid overlay hash entry at line {line_number}")
        digest, relative = pieces
        if relative.startswith("/") or ".." in Path(relative).parts:
            raise ValueError(f"unsafe overlay path at line {line_number}")
        if relative in expected:
            raise ValueError(f"duplicate overlay path at line {line_number}")
        path = overlay / relative
        if not path.is_file() or file_sha256(path) != digest:
            raise ValueError(f"overlay checksum mismatch: {relative}")
        expected[relative] = digest
    required = set((*OVERLAY_FILES.values(), "scripts/__init__.py"))
    if set(expected) != required:
        raise ValueError("overlay hash manifest does not cover the exact required source set")
    return expected


def smoke_import(overlay: Path, import_roots: list[Path], python: Path) -> dict[str, str]:
    overlay = Path(overlay).resolve()
    import_roots = [Path(path).resolve() for path in import_roots]
    check = r"""
import hashlib, importlib, json, runpy, sys
from pathlib import Path
overlay = Path(sys.argv[1]).resolve()
roots = [Path(value).resolve() for value in sys.argv[2:]]
sys.path[:0] = [str(overlay), *(str(value) for value in roots)]
package = importlib.import_module("scripts")
assert Path(package.__file__).resolve() == overlay / "scripts/__init__.py", package.__file__
modules = {}
for name in ("contact_trace", "impact_speed_interventions", "impact_speed_observer", "cat_dose_audit"):
    module = importlib.import_module("scripts." + name)
    path = Path(module.__file__).resolve()
    assert path.parent == overlay / "scripts", (name, path)
    modules[name] = hashlib.sha256(path.read_bytes()).hexdigest()
for name in ("evaluate_impact_speed.py", "vega_impact_speed_baseline.py", "analyze_impact_speed_baseline.py"):
    path = overlay / name
    runpy.run_path(str(path), run_name="staged_" + path.stem)
print(json.dumps(modules))
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join((str(overlay), *(str(path) for path in import_roots)))
    result = subprocess.run(
        [str(python), "-c", check, str(overlay), *(str(path) for path in import_roots)],
        capture_output=True, text=True, env=env, check=False,
    )
    if result.returncode:
        raise RuntimeError(f"staged import smoke failed: {result.stderr.strip()}")
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("staged import smoke returned malformed output") from exc


def stage_overlay(source_root: Path, output: Path, import_roots: list[Path],
                  python: Path = Path(sys.executable)) -> dict:
    source_root, output = Path(source_root).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite staged overlay: {output}")
    output.mkdir(parents=True, exist_ok=False)
    try:
        for source_relative, output_relative in OVERLAY_FILES.items():
            source = source_root / source_relative
            if not source.is_file():
                raise FileNotFoundError(f"required overlay source missing: {source}")
            destination = output / output_relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
        package_init = output / "scripts/__init__.py"
        package_init.parent.mkdir(parents=True, exist_ok=True)
        package_init.write_text('"""Version-pinned evaluator import overlay."""\n')
        _write_manifest(output)
        hashes = verify_manifest(output)
        modules = smoke_import(output, [Path(path) for path in import_roots], Path(python))
        for name in DEPENDENCY_MODULES:
            if modules[name] != hashes[f"scripts/{name}.py"]:
                raise RuntimeError(f"staged import resolved an unexpected {name} source")
    except Exception:
        # Retain an incomplete directory for inspection; never silently replace it.
        raise
    return {"overlay": str(output), "files": hashes, "module_hashes": modules}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source-root", type=Path,
                      help="workspace root containing the exact updated scripts/ sources")
    mode.add_argument("--verify-only", action="store_true",
                      help="verify a previously staged overlay and its import resolution")
    parser.add_argument("--output", type=Path,
                        help="new overlay path; refuses to overwrite an existing directory")
    parser.add_argument("--overlay", type=Path, help="existing overlay path to verify")
    parser.add_argument("--import-root", type=Path, action="append", default=[],
                        help="additional runtime import path, in precedence order")
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    args = parser.parse_args(argv)
    try:
        if args.verify_only:
            if args.overlay is None:
                parser.error("--verify-only requires --overlay")
            files = verify_manifest(args.overlay.resolve())
            modules = smoke_import(args.overlay, args.import_root, args.python)
            for name in DEPENDENCY_MODULES:
                if modules[name] != files[f"scripts/{name}.py"]:
                    raise RuntimeError(f"staged import resolved an unexpected {name} source")
            result = {"overlay": str(args.overlay.resolve()), "files": files,
                      "module_hashes": modules, "status": "verified"}
        else:
            if args.output is None:
                parser.error("--source-root requires --output")
            result = stage_overlay(args.source_root, args.output, args.import_root, args.python)
            result["status"] = "staged_and_verified"
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"baseline overlay error: {exc}", file=sys.stderr, flush=True)
        return 1
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
