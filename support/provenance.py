"""Reproducible source provenance for experiment artifacts."""

from __future__ import annotations

import hashlib
from pathlib import Path
import subprocess


SOURCE_DIRECTORIES = (
    "baselines", "belief_induction", "data_preparation", "experiments",
    "legal_world_decoding", "public_record", "relational_correction",
    "relational_grounding", "support", "workflows",
)
SOURCE_FILES = ("pyproject.toml",)

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git(root: Path, *args: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=root, text=True,
            stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def source_provenance(root: str | Path) -> dict:
    """Fingerprint the actual experiment source files, including dirty edits."""
    root = Path(root).resolve()
    files = []
    for directory in SOURCE_DIRECTORIES:
        base = root / directory
        if base.exists():
            files.extend(path for path in base.rglob("*.py")
                         if "__pycache__" not in path.parts)
    files.extend(root / name for name in SOURCE_FILES if (root / name).exists())
    files = sorted(set(files), key=lambda path: path.relative_to(root).as_posix())

    entries = [{
        "path": path.relative_to(root).as_posix(),
        "sha256": _sha256(path),
        "bytes": path.stat().st_size,
    } for path in files]
    combined = hashlib.sha256()
    for item in entries:
        combined.update(item["path"].encode("utf-8"))
        combined.update(b"\0")
        combined.update(item["sha256"].encode("ascii"))
        combined.update(b"\n")

    scoped_paths = [*SOURCE_DIRECTORIES, *SOURCE_FILES]
    status = _git(root, "status", "--porcelain", "--untracked-files=all",
                  "--", *scoped_paths)
    return {
        "schema_version": 1,
        "git_commit": _git(root, "rev-parse", "HEAD"),
        "git_dirty": bool(status),
        "source_sha256": combined.hexdigest(),
        "file_count": len(entries),
        "files": entries,
    }


def compact_provenance(provenance: dict) -> dict:
    """Return the fields embedded in each potentially large result file."""
    return {key: provenance[key] for key in (
        "schema_version", "git_commit", "git_dirty", "source_sha256",
        "file_count",
    )}
