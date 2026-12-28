"""Run identity and task-owned scratch helpers; historical results are never adopted implicitly."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

PYTHIA_410M_REVISION = "9879c9b5f8bea9051dcb0e68dff21493d67e9d4f"


def pinned_revision(model_name, explicit=None):
    if explicit:
        if len(explicit) != 40 or any(c not in "0123456789abcdef" for c in explicit):
            raise ValueError("Use an immutable 40-character lowercase model commit SHA")
        return explicit
    if model_name == "EleutherAI/pythia-410m":
        return PYTHIA_410M_REVISION
    raise ValueError(f"No verified revision for {model_name}; supply an immutable revision")


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_sha256(path, suffixes=(".py",)):
    root = Path(path)
    digest = hashlib.sha256()
    for source in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in suffixes):
        digest.update(str(source.relative_to(root)).encode())
        digest.update(file_sha256(source).encode())
    return digest.hexdigest()


def bind_cache(directory, identity):
    """Reject legacy/mismatched caches. Never rewrite their provenance or remove their data."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "cache-manifest.json"
    expected = {"schema": 1, "identity": identity}
    canonical = json.dumps(expected, sort_keys=True, allow_nan=False)
    if manifest.exists():
        try:
            actual = json.loads(manifest.read_text())
        except (OSError, ValueError) as error:
            raise ValueError(f"Unreadable cache provenance at {manifest}; use a new run directory") from error
        if actual != expected:
            raise ValueError(f"Cache identity mismatch at {directory}; use a new run directory")
        return
    if any(directory.iterdir()):
        raise ValueError(f"Unverified legacy cache at {directory}; use a new run directory")
    # Exclusive creation ensures concurrent writers cannot silently replace a run identity.
    try:
        with manifest.open("x") as stream:
            stream.write(canonical)
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError as error:
        raise ValueError(f"Cache initialization raced at {directory}; retry after verifying identity") from error


def create_owned_scratch(parent):
    """The caller supplies a parent, not a directory whose entire contents may be deleted."""
    parent = Path(parent).resolve()
    parent.mkdir(parents=True, exist_ok=True)
    child = Path(tempfile.mkdtemp(prefix="bayeslens-a4-", dir=parent))
    marker = child / ".bayeslens-owner"
    token = os.urandom(24).hex()
    marker.write_text(token)
    return child, token


def remove_owned_scratch(directory, token):
    directory = Path(directory)
    marker = directory / ".bayeslens-owner"
    if directory.is_symlink() or not directory.name.startswith("bayeslens-a4-"):
        raise ValueError("Refusing cleanup of an unowned scratch directory")
    if marker.is_symlink() or not marker.is_file() or marker.read_text() != token:
        raise ValueError("Refusing cleanup without the matching ownership token")
    shutil.rmtree(directory)


def validate_lens_revision(metadata, model_name, revision):
    """Reject a known mismatch, retaining legacy metadata with an explicit warning."""
    import warnings
    if metadata.get("model") not in (None, model_name):
        raise ValueError("Lens model identity differs from the measurement model")
    recorded = metadata.get("revision")
    if recorded and recorded != revision:
        raise ValueError("Lens revision differs from the pinned measurement revision")
    if not recorded:
        warnings.warn("Legacy lens has no model revision; verify its original provenance before publication", RuntimeWarning)
