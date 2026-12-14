import copy
import json
import multiprocessing
import shutil

import joblib
import pandas as pd
import pytest

from ml import model_registry
from ml import train_model


def _data(n=40):
    return pd.DataFrame({
        "status": ["Placed", "Not Placed"] * (n // 2),
        "ssc_p": [str(55 + i % 40) for i in range(n)],
        "hsc_p": [str(52 + (i * 3) % 45) for i in range(n)],
        "degree_p": [str(60 + (i * 5) % 35) for i in range(n)],
        "workex": ["Yes", "No"] * (n // 2),
        "etest_p": [str(40 + (i * 7) % 60) for i in range(n)],
        "specialisation": ["Finance", "Marketing"] * (n // 2),
        "degree_t": ["Science", "Commerce"] * (n // 2),
        "mba_p": [str(45 + (i * 2) % 50) for i in range(n)],
        "salary": [300000 + i for i in range(n)],
        "student_id": [f"private-id-{i}" for i in range(n)],
        "student_name": [f"Private Student {i}" for i in range(n)],
    })


def _create_candidate(root, data=None):
    return train_model.train(data if data is not None else _data(), model_store=root)


def _clone_candidate(root, source_id):
    bundle, metadata = model_registry.load_model_version(source_id, root)
    model_id = model_registry.model_id_now()
    clone_bundle = copy.copy(bundle)
    clone_bundle["model_id"] = model_id
    clone_bundle["metrics"] = copy.deepcopy(bundle["metrics"])
    clone_bundle["metrics"]["model_id"] = model_id
    clone_metadata = copy.deepcopy(metadata)
    clone_metadata.update({"model_id": model_id, "trained_at_utc": model_registry.utc_now()})
    model_registry.register_model(clone_bundle, clone_metadata, root)
    return model_id


def _try_registry_lock(root, output):
    try:
        with model_registry.registry_lock(root, timeout=0.35):
            output.put("acquired")
    except model_registry.ModelRegistryError:
        output.put("blocked")


def test_version_ids_are_unique_and_artifacts_are_immutable(tmp_path):
    root = tmp_path / "models"
    first = _create_candidate(root)
    clone_id = _clone_candidate(root, first["model_id"])
    assert clone_id != first["model_id"]
    record = model_registry._read_registry(model_registry.store_paths(root))["models"][first["model_id"]]
    artifact = root / record["artifact"]
    original_bytes = artifact.read_bytes()
    bundle, metadata = model_registry.load_model_version(first["model_id"], root)
    with pytest.raises(model_registry.ModelRegistryError, match="collision|already exists"):
        model_registry.register_model(bundle, metadata, root)
    assert artifact.read_bytes() == original_bytes


def test_metadata_has_required_provenance_and_no_student_details(tmp_path):
    root = tmp_path / "models"
    metrics = _create_candidate(root)
    info = model_registry.verify_model_integrity(metrics["model_id"], root)
    metadata = info["metadata"]
    text = json.dumps(metadata)
    assert metadata["metadata_version"] == 1
    assert metadata["model_id"] == metrics["model_id"]
    assert metadata["trained_at_utc"].endswith("Z")
    assert metadata["training_rows"] == 40
    assert metadata["dataset_provenance"]["upload_snapshot_ids"] == "unknown"
    assert metadata["python_version"] and metadata["dependency_versions"]["scikit_learn"]
    assert "private-id-0" not in text and "Private Student 0" not in text


def test_metadata_schema_version_is_validated(tmp_path):
    root = tmp_path / "models"
    metrics = _create_candidate(root)
    paths = model_registry.store_paths(root)
    registry = model_registry._read_registry(paths)
    record = registry["models"][metrics["model_id"]]
    metadata_path = root / record["metadata"]
    metadata = json.loads(metadata_path.read_text())
    metadata["metadata_version"] = 999
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    record["metadata_sha256"] = model_registry.sha256_file(metadata_path)
    paths["registry"].write_text(json.dumps(registry), encoding="utf-8")
    with pytest.raises(model_registry.ModelRegistryError, match="metadata version"):
        model_registry.load_model_version(metrics["model_id"], root)


def test_unregistered_legacy_version_is_listed_without_deserialization(tmp_path, monkeypatch):
    root = tmp_path / "models"
    root.mkdir()
    (root / "placement_model.joblib").write_bytes(b"untrusted legacy placeholder")
    monkeypatch.setattr(joblib, "load", lambda *args, **kwargs: pytest.fail("legacy listing deserialized the artifact"))
    versions = model_registry.list_model_versions(root)
    assert versions[0]["model_id"] == "legacy-unregistered"
    assert versions[0]["integrity"] == "not_registered"


def test_failed_training_validation_does_not_change_active_model(tmp_path):
    root = tmp_path / "models"
    candidate = _create_candidate(root)
    model_registry.activate_model(candidate["model_id"], root)
    manifest_before = (root / "active_model.json").read_bytes()
    invalid = _data()
    invalid.loc[0, "status"] = "Pending"
    with pytest.raises(ValueError, match="Unexpected placement target"):
        train_model.train(invalid, model_store=root)
    assert (root / "active_model.json").read_bytes() == manifest_before


def test_checksum_verification_prevents_deserialization_of_corrupt_artifact(tmp_path, monkeypatch):
    root = tmp_path / "models"
    metrics = _create_candidate(root)
    record = model_registry._read_registry(model_registry.store_paths(root))["models"][metrics["model_id"]]
    artifact = root / record["artifact"]
    artifact.write_bytes(artifact.read_bytes() + b"corruption")
    monkeypatch.setattr(joblib, "load", lambda *args, **kwargs: pytest.fail("corrupt artifact was deserialized"))
    with pytest.raises(model_registry.ModelRegistryError, match="Checksum mismatch"):
        model_registry.load_model_version(metrics["model_id"], root)
    assert not model_registry.verify_model_integrity(metrics["model_id"], root)["ok"]


def test_metadata_checksum_detects_changed_sidecar(tmp_path):
    root = tmp_path / "models"
    metrics = _create_candidate(root)
    record = model_registry._read_registry(model_registry.store_paths(root))["models"][metrics["model_id"]]
    (root / record["metadata"]).write_text("{}", encoding="utf-8")
    assert "Metadata checksum mismatch" in model_registry.verify_model_integrity(metrics["model_id"], root)["message"]


def test_failed_candidate_save_preserves_existing_active_model(tmp_path, monkeypatch):
    root = tmp_path / "models"
    first = _create_candidate(root)
    model_registry.activate_model(first["model_id"], root)
    active_before = (root / "active_model.json").read_bytes()
    monkeypatch.setattr(joblib, "dump", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("save failed")))
    with pytest.raises(OSError, match="save failed"):
        _create_candidate(root)
    assert (root / "active_model.json").read_bytes() == active_before
    assert len(model_registry.list_model_versions(root)) == 1
    assert not list((root / "versions").glob("*.tmp"))


def test_failed_activation_preserves_previous_active_manifest(tmp_path, monkeypatch):
    root = tmp_path / "models"
    first = _create_candidate(root)
    second_id = _clone_candidate(root, first["model_id"])
    model_registry.activate_model(first["model_id"], root)
    old_manifest = (root / "active_model.json").read_bytes()
    original_replace = model_registry.os.replace

    def fail_active_replace(source, destination):
        if str(destination).endswith("active_model.json"):
            raise OSError("promotion failed")
        return original_replace(source, destination)

    monkeypatch.setattr(model_registry.os, "replace", fail_active_replace)
    with pytest.raises(OSError, match="promotion failed"):
        model_registry.activate_model(second_id, root)
    assert (root / "active_model.json").read_bytes() == old_manifest


def test_listing_activation_and_active_integrity(tmp_path):
    root = tmp_path / "models"
    candidate = _create_candidate(root)
    versions = model_registry.list_model_versions(root)
    assert len(versions) == 1 and versions[0]["integrity"] == "valid" and not versions[0]["active"]
    manifest = model_registry.activate_model(candidate["model_id"], root)
    active = model_registry.get_active_model_info(root)
    assert manifest["model_id"] == candidate["model_id"]
    assert active["ok"] and active["active_model_id"] == candidate["model_id"]


def test_rollback_switches_to_the_previous_validated_version(tmp_path):
    root = tmp_path / "models"
    first = _create_candidate(root)
    second_id = _clone_candidate(root, first["model_id"])
    model_registry.activate_model(first["model_id"], root)
    model_registry.activate_model(second_id, root)
    rolled_back = model_registry.rollback_model(root)
    assert rolled_back["model_id"] == first["model_id"]
    assert model_registry.get_active_model_info(root)["active_model_id"] == first["model_id"]


def test_retention_keeps_latest_previous_versions_and_never_deletes_active(tmp_path):
    root = tmp_path / "models"
    first = _create_candidate(root)
    model_registry.activate_model(first["model_id"], root)
    ids = [first["model_id"]] + [_clone_candidate(root, first["model_id"]) for _ in range(6)]
    removed = model_registry.prune_model_versions(root, retain_previous=2)
    registry = model_registry._read_registry(model_registry.store_paths(root))
    assert first["model_id"] in registry["models"]
    assert (root / registry["models"][first["model_id"]]["artifact"]).exists()
    assert len(registry["models"]) == 3
    assert len(removed) == len(ids) - 3


def test_legacy_artifact_is_copied_verified_and_original_preserved(tmp_path):
    root = tmp_path / "models"
    root.mkdir()
    legacy = root / "placement_model.joblib"
    train_model.train(_data(), legacy)
    original = legacy.read_bytes()
    model_id = model_registry.ensure_legacy_registered(root, legacy)
    bundle, metadata = model_registry.load_model_version(model_id, root)
    assert model_id and metadata["legacy"] is True
    assert bundle["features"] and legacy.read_bytes() == original
    assert model_registry.get_active_model_info(root)["active_model_id"] == model_id


def test_prediction_uses_requested_pinned_version_after_active_switch(tmp_path):
    root = tmp_path / "models"
    first = _create_candidate(root)
    model_registry.activate_model(first["model_id"], root)
    alternate_data = _data().drop(columns=["mba_p"])
    second = train_model.train(alternate_data, model_store=root)
    model_registry.activate_model(second["model_id"], root)
    inputs = {"ssc_p": 80, "hsc_p": 70, "degree_p": 75, "workex": "Yes", "etest_p": 70, "specialisation": "Finance", "degree_t": "Science", "mba_p": 70}
    result = train_model.predict(inputs, model_id=first["model_id"], model_store=root)
    active_result = train_model.predict({key: value for key, value in inputs.items() if key != "mba_p"}, model_id=second["model_id"], model_store=root)
    assert result["model_id"] == first["model_id"]
    assert active_result["model_id"] == second["model_id"]


def test_unavailable_pinned_version_fails_without_active_fallback(tmp_path):
    root = tmp_path / "models"
    candidate = _create_candidate(root)
    model_registry.activate_model(candidate["model_id"], root)
    record = model_registry._read_registry(model_registry.store_paths(root))["models"][candidate["model_id"]]
    (root / record["artifact"]).unlink()
    with pytest.raises(model_registry.ModelRegistryError, match="unavailable|missing"):
        model_registry.load_model_version(candidate["model_id"], root)


def test_registry_lock_blocks_conflicting_cross_process_operation(tmp_path):
    root = tmp_path / "models"
    context = multiprocessing.get_context("spawn")
    output = context.Queue()
    with model_registry.registry_lock(root):
        process = context.Process(target=_try_registry_lock, args=(root, output))
        process.start()
        process.join(timeout=20)
        assert not process.is_alive()
        assert output.get(timeout=1) == "blocked"
    process.close()


def test_active_manifest_replace_failure_is_atomic(tmp_path, monkeypatch):
    root = tmp_path / "models"
    candidate = _create_candidate(root)
    model_registry.activate_model(candidate["model_id"], root)
    before = (root / "active_model.json").read_bytes()
    original_replace = model_registry.os.replace

    def fail_manifest(source, destination):
        if str(destination).endswith("active_model.json"):
            raise OSError("manifest write interrupted")
        return original_replace(source, destination)

    monkeypatch.setattr(model_registry.os, "replace", fail_manifest)
    with pytest.raises(OSError, match="manifest write interrupted"):
        model_registry.activate_model(candidate["model_id"], root)
    assert (root / "active_model.json").read_bytes() == before
    assert not list(root.glob(".active_model-*.tmp"))
