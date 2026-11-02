"""Integrity checks for local serialized model artifacts."""

import hashlib
import importlib.metadata
import json
import os
from contextlib import contextmanager
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST_PATH = REPO_ROOT / "configs" / "model_manifest.json"


class ArtifactIntegrityError(RuntimeError):
    """Raised when an artifact is missing, unregistered, or modified."""


def manifest_path():
    return Path(os.environ.get("MODEL_MANIFEST_PATH", DEFAULT_MANIFEST_PATH)).resolve()


def load_manifest():
    path = manifest_path()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactIntegrityError(f"Model manifest cannot be read: {path}") from exc
    if payload.get("schema_version") != 1 or not isinstance(payload.get("artifacts"), dict):
        raise ArtifactIntegrityError(f"Model manifest has an unsupported schema: {path}")
    return payload


def _manifest_key(path):
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix(), resolved
    except ValueError as exc:
        raise ArtifactIntegrityError("Model artifacts must be stored inside the repository root.") from exc


@contextmanager
def verified_artifact_file(path):
    """Yield a binary handle only after its exact bytes match the manifest."""
    key, resolved = _manifest_key(path)
    record = load_manifest()["artifacts"].get(key)
    if record is None:
        raise ArtifactIntegrityError(f"Model artifact is not registered in the manifest: {key}")
    for package, expected_version in record.get("runtime", {}).items():
        try:
            actual_version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError as exc:
            raise ArtifactIntegrityError(
                f"Model runtime dependency is missing for {key}: {package}=={expected_version}."
            ) from exc
        if actual_version != expected_version:
            raise ArtifactIntegrityError(
                f"Model runtime mismatch for {key}: {package}=={actual_version}, expected {expected_version}."
            )

    try:
        handle = resolved.open("rb")
    except OSError as exc:
        raise ArtifactIntegrityError(f"Model artifact cannot be opened: {key}") from exc

    try:
        actual_size = os.fstat(handle.fileno()).st_size
        expected_size = int(record.get("size", -1))
        if actual_size != expected_size:
            raise ArtifactIntegrityError(
                f"Model artifact size mismatch for {key}: expected {expected_size}, got {actual_size}."
            )
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
        actual_hash = digest.hexdigest()
        if actual_hash != record.get("sha256"):
            raise ArtifactIntegrityError(f"Model artifact checksum mismatch for {key}.")
        handle.seek(0)
        yield handle
    finally:
        handle.close()


def verify_artifact(path):
    with verified_artifact_file(path):
        return True


def verify_manifest_artifacts():
    records = load_manifest()["artifacts"]
    for relative_path in records:
        verify_artifact(REPO_ROOT / relative_path)
    return list(records)
