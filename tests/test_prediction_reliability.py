from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from config.settings import PLACEMENT_MODEL_PATH
from ml import train_model


def synthetic_data(n=50):
    labels = [" PlAcEd ", "not PLACED"] * (n // 2)
    return pd.DataFrame({
        "status": labels,
        "ssc_p": [str(55 + index % 40) for index in range(n)],
        "hsc_p": [str(50 + (index * 3) % 45) for index in range(n)],
        "degree_p": [str(60 + (index * 5) % 35) for index in range(n)],
        "workex": ["Yes", "No"] * (n // 2),
        "etest_p": [str(40 + (index * 7) % 60) for index in range(n)],
        "specialisation": ["Mkt&Fin", "Mkt&HR"] * (n // 2),
        "degree_t": ["Sci&Tech", "Comm&Mgmt"] * (n // 2),
        "mba_p": [str(45 + (index * 2) % 50) for index in range(n)],
        "salary": [300000 + index for index in range(n)],
        "student_id": [f"S{index}" for index in range(n)],
    })


def test_target_labels_are_trimmed_and_case_normalized(tmp_path):
    metrics = train_model.train(synthetic_data(), tmp_path / "model.joblib")
    assert metrics["labels"] == ["Not Placed", "Placed"]


def test_placement_status_target_alias_remains_supported(tmp_path):
    data = synthetic_data().rename(columns={"status": "placement_status"})
    metrics = train_model.train(data, tmp_path / "model.joblib")
    assert metrics["target"] == "placement_status"


def test_unexpected_target_labels_are_rejected_clearly(tmp_path):
    data = synthetic_data()
    data.loc[0, "status"] = "Pending"
    with pytest.raises(ValueError, match="Unexpected placement target label.*Pending"):
        train_model.train(data, tmp_path / "model.joblib")


def test_salary_and_identifier_are_excluded_from_model_features(tmp_path):
    train_model.train(synthetic_data(), tmp_path / "model.joblib")
    artifact = joblib.load(tmp_path / "model.joblib")
    assert "salary" not in artifact["features"]
    assert "student_id" not in artifact["features"]


def test_numeric_strings_are_coerced_and_metadata_marks_numeric_features(tmp_path):
    path = tmp_path / "model.joblib"
    metrics = train_model.train(synthetic_data(), path)
    artifact = joblib.load(path)
    assert metrics["features"]
    assert artifact["feature_metadata"]["degree_p"]["type"] == "number"
    assert artifact["feature_metadata"]["specialisation"]["type"] == "categorical"
    assert artifact["feature_metadata"]["specialisation"]["categories"] == ["Mkt&Fin", "Mkt&HR"]


@pytest.mark.parametrize("value", ["unknown", "inf", "NaN"])
def test_invalid_or_nonfinite_numeric_training_values_are_rejected(tmp_path, value):
    data = synthetic_data()
    data.loc[0, "degree_p"] = value
    with pytest.raises(ValueError, match="Numeric feature 'degree_p'"):
        train_model.train(data, tmp_path / "model.joblib")


@pytest.mark.parametrize("value", ["-1", "100.1"])
def test_percentage_score_training_values_must_be_in_range(tmp_path, value):
    data = synthetic_data()
    data.loc[0, "degree_p"] = value
    with pytest.raises(ValueError, match="between 0 and 100"):
        train_model.train(data, tmp_path / "model.joblib")


def test_entirely_missing_numeric_feature_is_reported(tmp_path):
    data = synthetic_data()
    data["etest_p"] = np.nan
    with pytest.raises(ValueError, match="etest_p.*entirely missing"):
        train_model.train(data, tmp_path / "model.joblib")


def test_split_is_stratified_when_class_counts_allow(monkeypatch, tmp_path):
    original = train_model.train_test_split
    seen = {}

    def capture(*args, **kwargs):
        seen["stratify"] = kwargs.get("stratify")
        return original(*args, **kwargs)

    monkeypatch.setattr(train_model, "train_test_split", capture)
    train_model.train(synthetic_data(), tmp_path / "model.joblib")
    assert seen["stratify"] is not None
    assert set(seen["stratify"]) == {"Placed", "Not Placed"}


def test_preprocessing_fits_only_training_rows_and_deployment_fits_all_rows(monkeypatch, tmp_path):
    data = synthetic_data()
    data.loc[40:, "specialisation"] = "TEST_ONLY_CATEGORY"
    original_split = train_model.train_test_split
    original_factory = train_model._make_pipeline
    original_fit = train_model.Pipeline.fit
    pipelines = []
    fit_sizes = []

    def controlled_split(X, y, **kwargs):
        # Test records contain a categorical level absent from the training partition.
        return X.iloc[:40], X.iloc[40:], y.iloc[:40], y.iloc[40:]

    def capture_pipeline(*args, **kwargs):
        pipeline = original_factory(*args, **kwargs)
        pipelines.append(pipeline)
        return pipeline

    def capture_fit(self, X, y=None, **kwargs):
        fit_sizes.append(len(X))
        return original_fit(self, X, y, **kwargs)

    monkeypatch.setattr(train_model, "train_test_split", controlled_split)
    monkeypatch.setattr(train_model, "_make_pipeline", capture_pipeline)
    monkeypatch.setattr(train_model.Pipeline, "fit", capture_fit)
    path = tmp_path / "model.joblib"
    train_model.train(data, path)
    eval_categories = pipelines[0].named_steps["prep"].named_transformers_["cat"].named_steps["encode"].categories_
    deployed = joblib.load(path)["model"]
    deploy_categories = deployed.named_steps["prep"].named_transformers_["cat"].named_steps["encode"].categories_
    assert fit_sizes == [40, 50]
    assert all("TEST_ONLY_CATEGORY" not in column for column in eval_categories)
    assert any("TEST_ONLY_CATEGORY" in column for column in deploy_categories)
    assert deployed is not pipelines[0]


def test_holdout_baseline_and_per_class_metrics_use_test_labels(tmp_path):
    metrics = train_model.train(synthetic_data(), tmp_path / "model.joblib")
    counts = metrics["test_class_distribution"]
    assert metrics["baseline_accuracy"] == max(counts.values()) / metrics["test_size"]
    assert metrics["per_class_metrics"].keys() == {"Not Placed", "Placed"}
    assert all(set(row) == {"precision", "recall", "f1", "support"} for row in metrics["per_class_metrics"].values())
    assert sum(row["support"] for row in metrics["per_class_metrics"].values()) == metrics["test_size"]


def test_missing_prediction_fields_have_a_field_specific_error(tmp_path):
    path = tmp_path / "model.joblib"
    train_model.train(synthetic_data(), path)
    with pytest.raises(ValueError, match="Missing required prediction feature.*hsc_p"):
        train_model.predict({"ssc_p": 80}, path)


@pytest.mark.parametrize(("field", "value", "message"), [
    ("degree_p", "not a number", "must be numeric"),
    ("degree_p", 101, "between 0 and 100"),
])
def test_invalid_prediction_numeric_values_are_rejected(tmp_path, field, value, message):
    path = tmp_path / "model.joblib"
    train_model.train(synthetic_data(), path)
    features = {"ssc_p": 80, "hsc_p": 70, "degree_p": 75, "workex": "Yes", "etest_p": 70, "specialisation": "Mkt&Fin", "degree_t": "Sci&Tech", "mba_p": 70}
    features[field] = value
    with pytest.raises(ValueError, match=message):
        train_model.predict(features, path)


def test_unseen_categories_are_reported_and_scores_are_not_named_probabilities(tmp_path):
    path = tmp_path / "model.joblib"
    train_model.train(synthetic_data(), path)
    features = {"ssc_p": 80, "hsc_p": 70, "degree_p": 75, "workex": "Maybe", "etest_p": 70, "specialisation": "New Major", "degree_t": "Sci&Tech", "mba_p": 70}
    result = train_model.predict(features, path)
    assert any("workex" in warning and "not observed" in warning for warning in result["warnings"])
    assert any("specialisation" in warning for warning in result["warnings"])
    assert "model_scores" in result and "probabilities" not in result
    assert "uncalibrated" in result["note"]


def test_feature_importance_failure_is_reported_without_silently_failing_training(tmp_path, monkeypatch):
    monkeypatch.setattr(train_model, "_importance", lambda model: (_ for _ in ()).throw(RuntimeError("importance unavailable")))
    path = tmp_path / "model.joblib"
    metrics = train_model.train(synthetic_data(), path)
    assert metrics["feature_importance"] == {}
    assert "importance unavailable" in metrics["feature_importance_error"]
    assert joblib.load(path)["artifact_version"] == 2


def test_model_path_is_centralized_and_absolute():
    assert train_model.MODEL_PATH == PLACEMENT_MODEL_PATH
    assert train_model.MODEL_PATH.is_absolute()


def test_model_save_failure_preserves_existing_artifact(tmp_path, monkeypatch):
    path = tmp_path / "existing.joblib"
    original = b"existing working artifact"
    path.write_bytes(original)

    def fail_dump(bundle, target):
        Path(target).write_bytes(b"partial replacement")
        raise OSError("synthetic save failure")

    monkeypatch.setattr(joblib, "dump", fail_dump)
    with pytest.raises(OSError, match="synthetic save failure"):
        train_model.train(synthetic_data(), path)
    assert path.read_bytes() == original
    assert list(tmp_path.glob("*.tmp")) == []

