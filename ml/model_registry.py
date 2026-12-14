"""Local immutable model versions, integrity checks, and active-model management."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import tempfile
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


REGISTRY_VERSION = 1
ARTIFACT_METADATA_VERSION = 1
DEFAULT_PREVIOUS_VERSIONS = 5
LOCK_TIMEOUT_SECONDS = 15.0


class ModelRegistryError(RuntimeError):
    """Raised when the model store is invalid or cannot be safely updated."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def model_id_now() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return f"{stamp}-{uuid.uuid4().hex[:10]}"


def store_paths(root=None, legacy_path=None) -> dict[str, Path]:
    root = Path(root) if root is not None else (Path(legacy_path).parent if legacy_path else Path("data/models"))
    return {
        "root": root,
        "versions": root / "versions",
        "archive": root / "archive",
        "registry": root / "registry.json",
        "active": root / "active_model.json",
        "lock": root / ".model-registry.lock",
        "legacy": Path(legacy_path) if legacy_path else root / "placement_model.joblib",
    }


@contextmanager
def registry_lock(root, timeout: float = LOCK_TIMEOUT_SECONDS):
    """Cross-process lock using only the Python standard library."""
    paths = store_paths(root)
    paths["root"].mkdir(parents=True, exist_ok=True)
    paths["lock"].parent.mkdir(parents=True, exist_ok=True)
    handle = open(paths["lock"], "a+b")
    try:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        deadline = time.monotonic() + timeout
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except (OSError, BlockingIOError):
                if time.monotonic() >= deadline:
                    raise ModelRegistryError("Model registry is busy; retry after the current operation finishes.")
                time.sleep(0.05)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(prefix=f".{path.stem}-", suffix=".tmp", dir=path.parent, delete=False)
    temp_path = Path(handle.name)
    handle.close()
    try:
        with open(temp_path, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, path)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def _atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(prefix=f".{destination.stem}-", suffix=".tmp", dir=destination.parent, delete=False)
    temp_path = Path(handle.name)
    handle.close()
    try:
        shutil.copyfile(source, temp_path)
        with open(temp_path, "rb+") as stream:
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, destination)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def _empty_registry() -> dict:
    return {"registry_version": REGISTRY_VERSION, "models": {}}


def _read_registry(paths: dict[str, Path]) -> dict:
    if not paths["registry"].exists():
        return _empty_registry()
    try:
        registry = json.loads(paths["registry"].read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelRegistryError(f"Model registry is unreadable: {exc}") from exc
    if registry.get("registry_version") != REGISTRY_VERSION or not isinstance(registry.get("models"), dict):
        raise ModelRegistryError("Unsupported or malformed model registry version.")
    return registry


def _relative(paths: dict[str, Path], path: Path) -> str:
    return path.resolve().relative_to(paths["root"].resolve()).as_posix()


def _resolve(paths: dict[str, Path], relative: str) -> Path:
    path = (paths["root"] / relative).resolve()
    try:
        path.relative_to(paths["root"].resolve())
    except ValueError as exc:
        raise ModelRegistryError("Registry contains a path outside the model store.") from exc
    return path


def _validate_bundle(bundle: object, *, allow_legacy: bool = False) -> dict:
    if not isinstance(bundle, dict):
        raise ModelRegistryError("Model artifact must contain a dictionary bundle.")
    required = {"model", "features", "target", "metrics"}
    if not required.issubset(bundle):
        raise ModelRegistryError("Model artifact is missing required fields: " + ", ".join(sorted(required - set(bundle))))
    if not isinstance(bundle["features"], list) or not bundle["features"]:
        raise ModelRegistryError("Model artifact has no valid feature list.")
    if not isinstance(bundle["target"], str) or not isinstance(bundle["metrics"], dict):
        raise ModelRegistryError("Model artifact target or metrics are malformed.")
    if not callable(getattr(bundle["model"], "predict", None)):
        raise ModelRegistryError("Model artifact does not contain a usable predictor.")
    version = bundle.get("artifact_version")
    if version is None and allow_legacy:
        return bundle
    if version != 2:
        raise ModelRegistryError(f"Unsupported model artifact version: {version!r}.")
    if not isinstance(bundle.get("feature_metadata"), dict):
        raise ModelRegistryError("Version 2 artifact is missing feature metadata.")
    if set(map(str, bundle["features"])) != set(map(str, bundle["feature_metadata"])):
        raise ModelRegistryError("Model feature metadata does not match the artifact feature list.")
    defaults = {}
    for feature in bundle["features"]:
        spec = bundle["feature_metadata"].get(feature, {})
        if spec.get("type") == "number":
            defaults[feature] = spec.get("default", float("nan"))
        elif spec.get("type") == "categorical":
            categories = spec.get("categories", [])
            defaults[feature] = spec.get("default", categories[0] if categories else float("nan"))
        else:
            raise ModelRegistryError(f"Model feature '{feature}' has an unsupported metadata type.")
    try:
        import pandas as pd
        prediction = bundle["model"].predict(pd.DataFrame([defaults], columns=bundle["features"]))
    except Exception as exc:
        raise ModelRegistryError(f"Model artifact failed its validation prediction: {exc}") from exc
    if len(prediction) != 1:
        raise ModelRegistryError("Model artifact returned an invalid validation prediction count.")
    return bundle


def _validate_metadata(metadata: object, expected_model_id: str | None = None) -> dict:
    if not isinstance(metadata, dict) or metadata.get("metadata_version") != ARTIFACT_METADATA_VERSION:
        raise ModelRegistryError("Unsupported or malformed model metadata version.")
    if expected_model_id and metadata.get("model_id") != expected_model_id:
        raise ModelRegistryError("Model metadata ID does not match the requested version.")
    required = {
        "model_id", "trained_at_utc", "model_type", "model_configuration", "features",
        "feature_metadata", "target", "training_rows", "evaluation_metrics", "class_distribution",
        "python_version", "dependency_versions", "dataset_provenance",
    }
    if not required.issubset(metadata):
        raise ModelRegistryError("Model metadata is missing required fields: " + ", ".join(sorted(required - set(metadata))))
    return metadata


def _verify_record(paths: dict[str, Path], record: dict, *, verify_metadata=True) -> tuple[Path, dict | None]:
    artifact_path = _resolve(paths, record["artifact"])
    if not artifact_path.is_file():
        raise ModelRegistryError(f"Model artifact is missing: {artifact_path.name}.")
    actual = sha256_file(artifact_path)
    if actual != record.get("sha256"):
        raise ModelRegistryError(f"Checksum mismatch for model {record.get('model_id', 'unknown')}.")
    metadata = None
    if verify_metadata and record.get("metadata"):
        metadata_path = _resolve(paths, record["metadata"])
        if not metadata_path.is_file():
            raise ModelRegistryError("Model metadata file is missing.")
        if sha256_file(metadata_path) != record.get("metadata_sha256"):
            raise ModelRegistryError(f"Metadata checksum mismatch for model {record.get('model_id', 'unknown')}.")
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ModelRegistryError(f"Model metadata is unreadable: {exc}") from exc
        _validate_metadata(metadata, record.get("model_id"))
    return artifact_path, metadata


def _load_bundle_from_record(paths: dict[str, Path], record: dict, *, allow_legacy=False) -> tuple[dict, dict | None]:
    artifact_path, metadata = _verify_record(paths, record)
    # joblib uses pickle; the local registry checksum is verified before deserialization.
    import joblib
    try:
        bundle = joblib.load(artifact_path)
    except Exception as exc:
        raise ModelRegistryError(f"Model artifact could not be loaded after checksum verification: {exc}") from exc
    return _validate_bundle(bundle, allow_legacy=allow_legacy), metadata


def _legacy_metadata_from_bundle(model_id: str, bundle: dict, checksum: str) -> dict:
    model = bundle["model"]
    model_type = type(model.named_steps.get("rf", model)).__name__ if hasattr(model, "named_steps") else type(model).__name__
    return {
        "metadata_version": ARTIFACT_METADATA_VERSION,
        "model_id": model_id,
        "trained_at_utc": "unknown",
        "model_type": model_type,
        "model_configuration": "unknown",
        "features": list(map(str, bundle["features"])),
        "feature_metadata": bundle.get("feature_metadata") or {},
        "target": bundle["target"],
        "training_rows": (bundle.get("metrics") or {}).get("deployment_training_rows", "unknown"),
        "evaluation_metrics": bundle.get("metrics") or {},
        "class_distribution": (bundle.get("metrics") or {}).get("eligible_class_distribution", (bundle.get("metrics") or {}).get("class_distribution", {})),
        "python_version": "unknown",
        "dependency_versions": "unknown",
        "dataset_provenance": {"source": "legacy_artifact", "dataset_id": "unknown"},
        "sha256": checksum,
        "legacy": True,
    }


def ensure_legacy_registered(root, legacy_path: Path | None = None) -> str | None:
    """One-time enroll a trusted local legacy artifact after fingerprinting its bytes."""
    paths = store_paths(root, legacy_path)
    paths["versions"].mkdir(parents=True, exist_ok=True)
    with registry_lock(paths["root"]):
        if paths["active"].exists():
            try:
                active = json.loads(paths["active"].read_text(encoding="utf-8"))
                return active.get("model_id")
            except (OSError, json.JSONDecodeError) as exc:
                raise ModelRegistryError(f"Active model manifest is unreadable: {exc}") from exc
        if not paths["legacy"].is_file():
            return None
        registry = _read_registry(paths)
        model_id = model_id_now()
        artifact = paths["versions"] / f"{model_id}.joblib"
        metadata_path = paths["versions"] / f"{model_id}.json"
        _atomic_copy(paths["legacy"], artifact)
        checksum = sha256_file(artifact)
        record = {
            "model_id": model_id,
            "artifact": _relative(paths, artifact),
            "metadata": _relative(paths, metadata_path),
            "sha256": checksum,
            "metadata_sha256": None,
            "created_at_utc": "unknown",
            "status": "legacy_validating",
            "legacy": True,
        }
        registry["models"][model_id] = record
        _atomic_json(paths["registry"], registry)
        try:
            # Verify the enrolled digest against the registry before joblib deserialization.
            staged_record = {**record, "metadata": None}
            bundle, _ = _load_bundle_from_record(paths, staged_record, allow_legacy=True)
            metadata = _legacy_metadata_from_bundle(model_id, bundle, checksum)
            _atomic_json(metadata_path, metadata)
            record.update({
                "metadata_sha256": sha256_file(metadata_path),
                "status": "available",
                "model_type": metadata["model_type"],
                "trained_at_utc": "unknown",
            })
            _atomic_json(paths["registry"], registry)
            _atomic_json(paths["active"], {
                "manifest_version": 1,
                "model_id": model_id,
                "artifact": record["artifact"],
                "sha256": checksum,
                "activated_at_utc": utc_now(),
                "previous_model_id": None,
                "legacy_source": paths["legacy"].name,
            })
            return model_id
        except Exception:
            # Keep the original untouched; remove only incomplete version files and registry entry.
            registry["models"].pop(model_id, None)
            _atomic_json(paths["registry"], registry)
            artifact.unlink(missing_ok=True)
            metadata_path.unlink(missing_ok=True)
            raise


def register_model(bundle: dict, metadata: dict, root, legacy_path: Path | None = None) -> str:
    """Validate, checksum, and register a new immutable candidate model version."""
    paths = store_paths(root, legacy_path)
    paths["versions"].mkdir(parents=True, exist_ok=True)
    _validate_metadata(metadata)
    try:
        import joblib
        _validate_bundle(bundle)
    except ModelRegistryError:
        raise
    except Exception as exc:
        raise ModelRegistryError(f"Candidate model validation failed: {exc}") from exc

    with registry_lock(paths["root"]):
        registry = _read_registry(paths)
        model_id = metadata["model_id"]
        if model_id in registry["models"]:
            raise ModelRegistryError(f"Model ID collision: {model_id}.")
        artifact = paths["versions"] / f"{model_id}.joblib"
        metadata_path = paths["versions"] / f"{model_id}.json"
        if artifact.exists() or metadata_path.exists():
            raise ModelRegistryError(f"Immutable model version already exists: {model_id}.")

        handle = tempfile.NamedTemporaryFile(prefix=f".{model_id}-", suffix=".tmp", dir=paths["versions"], delete=False)
        temporary_artifact = Path(handle.name)
        handle.close()
        temp_metadata = paths["versions"] / f".{model_id}.json.tmp"
        try:
            joblib.dump(bundle, temporary_artifact)
            checksum = sha256_file(temporary_artifact)
            metadata = {**metadata, "sha256": checksum}
            _atomic_json(temp_metadata, metadata)
            record = {
                "model_id": model_id,
                "artifact": _relative(paths, artifact),
                "metadata": _relative(paths, metadata_path),
                "sha256": checksum,
                "metadata_sha256": sha256_file(temp_metadata),
                "created_at_utc": metadata["trained_at_utc"],
                "status": "validating",
                "legacy": False,
            }
            registry["models"][model_id] = record
            _atomic_json(paths["registry"], registry)
            # The trusted local registry entry is written before deserialization.
            staged = {**record, "artifact": _relative(paths, temporary_artifact), "metadata": _relative(paths, temp_metadata)}
            validated_bundle, validated_metadata = _load_bundle_from_record(paths, staged)
            _validate_metadata(validated_metadata, model_id)
            os.replace(temporary_artifact, artifact)
            os.replace(temp_metadata, metadata_path)
            record["status"] = "available"
            registry["models"][model_id] = record
            _atomic_json(paths["registry"], registry)
            return model_id
        except Exception:
            temporary_artifact.unlink(missing_ok=True)
            temp_metadata.unlink(missing_ok=True)
            registry["models"].pop(model_id, None)
            _atomic_json(paths["registry"], registry)
            artifact.unlink(missing_ok=True)
            metadata_path.unlink(missing_ok=True)
            raise


def _active_manifest(paths: dict[str, Path]) -> dict | None:
    if not paths["active"].exists():
        return None
    try:
        manifest = json.loads(paths["active"].read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelRegistryError(f"Active model manifest is unreadable: {exc}") from exc
    if manifest.get("manifest_version") != 1 or not manifest.get("model_id"):
        raise ModelRegistryError("Active model manifest is malformed or unsupported.")
    return manifest


def load_model_version(model_id: str, root, legacy_path: Path | None = None) -> tuple[dict, dict]:
    paths = store_paths(root, legacy_path)
    registry = _read_registry(paths)
    record = registry["models"].get(model_id)
    if not record or record.get("status") != "available":
        raise ModelRegistryError(f"Pinned model version '{model_id}' is unavailable; no fallback was selected.")
    bundle, metadata = _load_bundle_from_record(paths, record, allow_legacy=bool(record.get("legacy")))
    return bundle, metadata


def load_active_model(root, legacy_path: Path | None = None) -> tuple[str, dict, dict]:
    paths = store_paths(root, legacy_path)
    manifest = _active_manifest(paths)
    if not manifest:
        if paths["legacy"].is_file():
            raise ModelRegistryError("A legacy model exists but is not registered. Validate and activate it explicitly in Model Management.")
        raise ModelRegistryError("No active model is configured. Activate a validated model version first.")
    registry = _read_registry(paths)
    record = registry["models"].get(manifest["model_id"])
    if not record or manifest.get("sha256") != record.get("sha256") or manifest.get("artifact") != record.get("artifact"):
        raise ModelRegistryError("Active model manifest does not match the trusted model registry.")
    bundle, metadata = _load_bundle_from_record(paths, record, allow_legacy=bool(record.get("legacy")))
    return manifest["model_id"], bundle, metadata


def verify_model_integrity(model_id: str, root) -> dict:
    paths = store_paths(root)
    registry = _read_registry(paths)
    record = registry["models"].get(model_id)
    if not record:
        return {"ok": False, "model_id": model_id, "message": "Version is not registered."}
    try:
        artifact, metadata = _verify_record(paths, record)
        return {"ok": True, "model_id": model_id, "artifact": artifact.name, "metadata": metadata, "message": "Checksums valid; artifact not deserialized."}
    except (ModelRegistryError, KeyError) as exc:
        return {"ok": False, "model_id": model_id, "message": str(exc)}


def list_model_versions(root) -> list[dict]:
    paths = store_paths(root)
    active = _active_manifest(paths)
    registry = _read_registry(paths)
    versions = []
    for model_id, record in registry["models"].items():
        check = verify_model_integrity(model_id, root)
        metadata = check.get("metadata") or {}
        versions.append({
            "model_id": model_id,
            "status": record.get("status", "unknown"),
            "active": bool(active and active.get("model_id") == model_id),
            "integrity": "valid" if check["ok"] else "invalid",
            "integrity_message": check["message"],
            "trained_at_utc": metadata.get("trained_at_utc", record.get("created_at_utc", "unknown")),
            "model_type": metadata.get("model_type", "unknown"),
            "training_rows": metadata.get("training_rows", "unknown"),
            "metrics": metadata.get("evaluation_metrics", {}),
            "legacy": bool(record.get("legacy")),
        })
    if paths["legacy"].is_file() and not any(item.get("legacy") for item in versions):
        versions.append({
            "model_id": "legacy-unregistered",
            "status": "migration_required",
            "active": False,
            "integrity": "not_registered",
            "integrity_message": "Legacy artifact is untouched and has not been checksummed or deserialized.",
            "trained_at_utc": "unknown",
            "model_type": "unknown",
            "training_rows": "unknown",
            "metrics": {},
            "legacy": True,
        })
    return sorted(versions, key=lambda item: item["trained_at_utc"], reverse=True)


def get_active_model_info(root) -> dict | None:
    paths = store_paths(root)
    manifest = _active_manifest(paths)
    if not manifest:
        return None
    info = verify_model_integrity(manifest.get("model_id", ""), root)
    paths = store_paths(root)
    record = _read_registry(paths)["models"].get(manifest.get("model_id"))
    if not record or manifest.get("sha256") != record.get("sha256") or manifest.get("artifact") != record.get("artifact"):
        info = {"ok": False, "model_id": manifest.get("model_id"), "message": "Active manifest does not match the trusted registry."}
    info["active_model_id"] = manifest.get("model_id")
    info["activated_at_utc"] = manifest.get("activated_at_utc", "unknown")
    info["previous_model_id"] = manifest.get("previous_model_id")
    return info


def activate_model(model_id: str, root) -> dict:
    paths = store_paths(root)
    with registry_lock(paths["root"]):
        registry = _read_registry(paths)
        record = registry["models"].get(model_id)
        if not record or record.get("status") != "available":
            raise ModelRegistryError(f"Model version '{model_id}' is not available for activation.")
        # Verify checksum before trusted local deserialization; validate shape before promotion.
        bundle, metadata = _load_bundle_from_record(paths, record, allow_legacy=bool(record.get("legacy")))
        if not bundle or metadata.get("model_id") != model_id:
            raise ModelRegistryError("Model version failed activation validation.")
        old = _active_manifest(paths)
        manifest = {
            "manifest_version": 1,
            "model_id": model_id,
            "artifact": record["artifact"],
            "sha256": record["sha256"],
            "activated_at_utc": utc_now(),
            "previous_model_id": old.get("model_id") if old else None,
        }
        _atomic_json(paths["active"], manifest)
        return manifest


def rollback_model(root) -> dict:
    paths = store_paths(root)
    with registry_lock(paths["root"]):
        active = _active_manifest(paths)
        if not active or not active.get("previous_model_id"):
            raise ModelRegistryError("No previous active model version is available for rollback.")
        model_id = active["previous_model_id"]
        registry = _read_registry(paths)
        record = registry["models"].get(model_id)
        if not record or record.get("status") != "available":
            raise ModelRegistryError(f"Previous model version '{model_id}' is unavailable; active model was not changed.")
        bundle, metadata = _load_bundle_from_record(paths, record, allow_legacy=bool(record.get("legacy")))
        if not bundle or metadata.get("model_id") != model_id:
            raise ModelRegistryError("Previous model version failed rollback validation; active model was not changed.")
        manifest = {
            "manifest_version": 1,
            "model_id": model_id,
            "artifact": record["artifact"],
            "sha256": record["sha256"],
            "activated_at_utc": utc_now(),
            "previous_model_id": active["model_id"],
        }
        _atomic_json(paths["active"], manifest)
        return manifest


def prune_model_versions(root, retain_previous: int = DEFAULT_PREVIOUS_VERSIONS) -> list[str]:
    if retain_previous < 0:
        raise ValueError("retain_previous cannot be negative.")
    paths = store_paths(root)
    removed = []
    with registry_lock(paths["root"]):
        registry = _read_registry(paths)
        active = _active_manifest(paths)
        active_id = active.get("model_id") if active else None
        candidates = [entry for entry in registry["models"].values() if entry.get("status") == "available" and entry.get("model_id") != active_id]
        candidates.sort(key=lambda item: (item.get("created_at_utc", ""), item.get("model_id", "")), reverse=True)
        keep = {entry["model_id"] for entry in candidates[:retain_previous]}
        if active_id:
            keep.add(active_id)
        for model_id, record in list(registry["models"].items()):
            if model_id in keep or record.get("status") == "validating":
                continue
            _resolve(paths, record["artifact"]).unlink(missing_ok=True)
            if record.get("metadata"):
                _resolve(paths, record["metadata"]).unlink(missing_ok=True)
            registry["models"].pop(model_id, None)
            removed.append(model_id)
        _atomic_json(paths["registry"], registry)
    return removed
