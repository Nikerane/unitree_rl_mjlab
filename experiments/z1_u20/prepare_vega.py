"""Verify the bundled U20 sources or stage fresh copies on the Vega project."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import tempfile


PACKAGE = Path(__file__).resolve().parent
PROJECT = Path("/ceph/hpc/data/d2026d06-166-users")
EXTERNAL_SUFFIXES = {".pt", ".npy", ".npz"}


def file_digest(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def sources(stage, expected_manifest):
    manifest = stage / "sources.sha256"
    if file_digest(manifest) != expected_manifest:
        raise ValueError(f"Sealed manifest differs from the original in {stage}")
    files = {}
    for line in manifest.read_text().splitlines():
        checksum, name = line.split("  ", 1)
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or path in files:
            raise ValueError(f"Invalid source path in {manifest}: {name}")
        files[path] = checksum
    return files


def check_source(path, expected):
    if file_digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def verify(config, package=PACKAGE):
    verified = {}
    for name, manifest in config["stages"].items():
        folder = package / "sealed" / name
        entries = sources(folder, manifest)
        for path, digest in entries.items():
            local = folder / path
            if local.is_file():
                check_source(local, digest)
            elif path.suffix not in EXTERNAL_SUFFIXES:
                raise FileNotFoundError(local)
        verified[name] = entries
        external = sum(not (folder / path).is_file() for path in entries)
        print(f"{name}: {len(entries) - external} bundled files verified, {external} pinned Vega inputs")
    return verified


def stage_project(config, entries, tag, project=PROJECT, package=PACKAGE):
    finals = {name: project / f"{tag}-{name}" for name in entries}
    for path in finals.values():
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    for link in config.get("frozen_links", []):
        target = project / link["target"]
        check_source(target / link["check_file"], link["sha256"])

    with tempfile.TemporaryDirectory(prefix=".u20-prepare-", dir=project) as temp:
        staging = Path(temp)
        for name, files in entries.items():
            stage = staging / name
            online = project / name
            local = package / "sealed" / name
            sealed = []
            stage.mkdir()
            for path, checksum in files.items():
                source = local / path
                if not source.is_file():
                    source = online / path
                check_source(source, checksum)
                dest = stage / path
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, dest)
                if path.name in {"run.sbatch", "submit_once.sh"}:
                    text = dest.read_text().replace(str(PROJECT / name), str(finals[name]))
                    text = re.sub(r"(tag=)((?:u20fr|z1bc)[\w-]+)", rf"\g<1>{tag}-\g<2>", text)
                    dest.write_text(text)
                sealed.append(f"{file_digest(dest)}  {path.as_posix()}\n")
            (stage / "sources.sha256").write_text("".join(sealed))
        for link in config.get("frozen_links", []):
            path = staging / link["stage"] / link["path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.symlink_to(project / link["target"], target_is_directory=True)
        for name, path in finals.items():
            (staging / name).rename(path)
            print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", metavar="TAG", help="create fresh tag-prefixed Vega stages without submitting jobs")
    args = parser.parse_args()
    config = json.loads((PACKAGE / "stages.json").read_text())
    entries = verify(config)
    if args.stage:
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,20}", args.stage):
            parser.error("TAG must contain 1–21 lowercase letters, digits or hyphens")
        stage_project(config, entries, args.stage)


if __name__ == "__main__":
    main()
