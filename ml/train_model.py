"""Train and serve the CampusIQ placement classifier."""

from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from config.settings import PLACEMENT_MODEL_PATH
from database.db import frame as database_frame


MODEL_PATH = PLACEMENT_MODEL_PATH
TARGET_LABELS = {"placed": "Placed", "not placed": "Not Placed"}
NUMERIC_FEATURES = ("ssc_p", "hsc_p", "degree_p", "etest_p", "mba_p")
FEATURE_ALIASES = {
    "ssc_p": ("ssc_p",),
    "hsc_p": ("hsc_p",),
    "degree_p": ("degree_p",),
    "workex": ("workex", "work_ex", "work_experience", "work experience"),
    "etest_p": ("etest_p",),
    "specialisation": ("specialisation", "specialization"),
    "degree_t": ("degree_t", "degree_type"),
    "mba_p": ("mba_p",),
}


def _column_lookup(data: pd.DataFrame) -> dict[str, object]:
    return {str(column).strip().lower(): column for column in data.columns}


def _find_target(data: pd.DataFrame):
    columns = _column_lookup(data)
    target = columns.get("status") or columns.get("placement_status")
    if target is None:
        raise ValueError("Training data needs a status/placement_status target.")
    return target


def _select_features(data: pd.DataFrame) -> list[object]:
    columns = _column_lookup(data)
    features = []
    for aliases in FEATURE_ALIASES.values():
        column = next((columns[name] for name in aliases if name in columns), None)
        if column is not None:
            features.append(column)
    if not features:
        raise ValueError("No supported pre-placement feature columns were found.")
    return features


def _clean_targets(data: pd.DataFrame, target) -> tuple[pd.DataFrame, pd.Series]:
    raw = data[target].astype("string").str.strip()
    missing = raw.isna() | raw.eq("")
    normalized = raw.str.lower().map(TARGET_LABELS)
    invalid = sorted(set(raw[~missing & normalized.isna()].astype(str)))
    if invalid:
        examples = ", ".join(repr(value) for value in invalid[:10])
        raise ValueError(
            f"Unexpected placement target label(s) in '{target}': {examples}. "
            "Accepted labels are Placed and Not Placed."
        )
    eligible = data.loc[~missing].copy()
    labels = normalized.loc[~missing].astype(str)
    return eligible, labels


def _clean_numeric_feature(series: pd.Series, name: str) -> pd.Series:
    cleaned = series.copy()
    blanks = cleaned.map(lambda value: isinstance(value, str) and not value.strip())
    cleaned.loc[blanks] = np.nan
    numeric = pd.to_numeric(cleaned, errors="coerce")
    invalid = cleaned.notna() & numeric.isna()
    if invalid.any():
        values = ", ".join(repr(value) for value in cleaned[invalid].astype(str).unique()[:5])
        raise ValueError(f"Numeric feature '{name}' contains unconvertible value(s): {values}.")
    numeric = numeric.astype(float)
    non_finite = numeric.notna() & ~np.isfinite(numeric)
    if non_finite.any():
        raise ValueError(f"Numeric feature '{name}' contains non-finite value(s).")
    if not numeric.notna().any():
        raise ValueError(f"Numeric feature '{name}' is entirely missing in eligible training records.")
    if name.strip().lower().endswith("_p"):
        outside = numeric.notna() & ~numeric.between(0, 100)
        if outside.any():
            examples = ", ".join(str(value) for value in numeric[outside].unique()[:5])
            raise ValueError(f"Percentage feature '{name}' must be between 0 and 100; found {examples}.")
    return numeric


def _clean_categorical_feature(series: pd.Series, name: str) -> pd.Series:
    def clean(value):
        if pd.isna(value):
            return np.nan
        value = str(value).strip()
        return value if value else np.nan

    cleaned = series.map(clean).astype(object)
    if cleaned.notna().sum() == 0:
        raise ValueError(f"Categorical feature '{name}' is entirely missing in eligible training records.")
    return cleaned


def _make_pipeline(numeric: list[object], categorical: list[object]) -> Pipeline:
    transformers = []
    if numeric:
        transformers.append(("num", Pipeline([("impute", SimpleImputer(strategy="median"))]), numeric))
    if categorical:
        transformers.append((
            "cat",
            Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("encode", OneHotEncoder(handle_unknown="ignore")),
            ]),
            categorical,
        ))
    prep = ColumnTransformer(transformers, remainder="drop")
    return Pipeline([
        ("prep", prep),
        ("rf", RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42)),
    ])


def _split_stratification(labels: pd.Series, test_size: float):
    counts = labels.value_counts()
    test_count = math.ceil(len(labels) * test_size) if isinstance(test_size, float) else int(test_size)
    class_count = len(counts)
    if counts.min() >= 2 and test_count >= class_count and len(labels) - test_count >= class_count:
        return labels
    return None


def _feature_metadata(data: pd.DataFrame, features: list[object], numeric: list[object]) -> dict[str, dict]:
    result = {}
    numeric_set = set(numeric)
    for feature in features:
        series = data[feature]
        if feature in numeric_set:
            values = pd.to_numeric(series, errors="coerce").dropna()
            metadata = {"type": "number", "default": float(values.median())}
            if str(feature).strip().lower().endswith("_p"):
                metadata.update({"minimum": 0.0, "maximum": 100.0})
        else:
            values = series.dropna().astype(str).str.strip()
            values = values[values.ne("")]
            counts = values.value_counts()
            metadata = {
                "type": "categorical",
                "categories": sorted(values.unique().tolist()),
                "default": str(counts.index[0]),
            }
        result[str(feature)] = metadata
    return result


def _atomic_save(bundle: dict, model_path: Path) -> None:
    import joblib

    model_path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        prefix=f".{model_path.stem}-", suffix=".tmp", dir=model_path.parent, delete=False
    )
    temporary_path = Path(handle.name)
    handle.close()
    try:
        joblib.dump(bundle, temporary_path)
        os.replace(temporary_path, model_path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def _importance(model: Pipeline) -> dict[str, float]:
    names = model.named_steps["prep"].get_feature_names_out()
    values = model.named_steps["rf"].feature_importances_
    if len(names) != len(values):
        raise ValueError("Transformed feature names and importance values do not match.")
    return {
        str(name): float(value)
        for name, value in sorted(zip(names, values), key=lambda item: item[1], reverse=True)[:15]
    }


def train(data=None, model_path=MODEL_PATH):
    data = database_frame() if data is None else data.copy(deep=True)
    if data.empty:
        raise ValueError("No student records are available for model training.")
    target = _find_target(data)
    eligible, y = _clean_targets(data, target)
    features = _select_features(eligible)
    numeric = [feature for feature in features if str(feature).strip().lower() in NUMERIC_FEATURES]
    categorical = [feature for feature in features if feature not in numeric]

    X = eligible[features].copy()
    for feature in numeric:
        X[feature] = _clean_numeric_feature(X[feature], str(feature))
    for feature in categorical:
        X[feature] = _clean_categorical_feature(X[feature], str(feature))

    if y.nunique() < 2 or len(eligible) < 10:
        raise ValueError("At least 10 records with both placement outcomes are required.")
    requested_test_size = max(.2, 1 / len(y))
    stratify = _split_stratification(y, requested_test_size)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=requested_test_size, random_state=42, stratify=stratify
    )

    # Evaluation pipeline sees training rows only; test rows are used only for metrics.
    evaluation_model = _make_pipeline(numeric, categorical)
    evaluation_model.fit(X_train, y_train)
    test_predictions = evaluation_model.predict(X_test)
    labels = ["Not Placed", "Placed"]
    per_class_precision, per_class_recall, per_class_f1, support = precision_recall_fscore_support(
        y_test, test_predictions, labels=labels, zero_division=0
    )
    test_counts = y_test.value_counts().reindex(labels, fill_value=0)
    metrics = {
        "accuracy": float(accuracy_score(y_test, test_predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, test_predictions)),
        "precision_macro": float(precision_recall_fscore_support(y_test, test_predictions, labels=labels, average="macro", zero_division=0)[0]),
        "recall_macro": float(precision_recall_fscore_support(y_test, test_predictions, labels=labels, average="macro", zero_division=0)[1]),
        "f1_macro": float(precision_recall_fscore_support(y_test, test_predictions, labels=labels, average="macro", zero_division=0)[2]),
        "per_class_metrics": {
            label: {
                "precision": float(per_class_precision[index]),
                "recall": float(per_class_recall[index]),
                "f1": float(per_class_f1[index]),
                "support": int(support[index]),
            }
            for index, label in enumerate(labels)
        },
        "confusion_matrix": confusion_matrix(y_test, test_predictions, labels=labels).tolist(),
        "labels": labels,
        "test_size": int(len(y_test)),
        "eligible_class_distribution": {str(key): int(value) for key, value in y.value_counts().items()},
        # Legacy field retained for callers predating Phase 4C.
        "class_distribution": {str(key): int(value) for key, value in y.value_counts().items()},
        "training_class_distribution": {str(key): int(value) for key, value in y_train.value_counts().items()},
        "test_class_distribution": {str(key): int(value) for key, value in test_counts.items()},
        "baseline_accuracy": float(test_counts.max() / len(y_test)),
        "baseline_definition": "Majority-class accuracy on the held-out test partition.",
        "features": [str(feature) for feature in features],
        "target": str(target),
        "evaluation_method": "Fixed 80/20 holdout when eligible; random_state=42; stratified when class counts permit.",
        "deployment_training_rows": int(len(eligible)),
    }

    # Deployment model is a separate fit on all eligible records, after holdout evaluation.
    deployment_model = _make_pipeline(numeric, categorical)
    deployment_model.fit(X, y)
    metrics["feature_importance_method"] = "Random Forest impurity-based importance (exploratory)"
    metrics["feature_importance_note"] = "Importance describes model splits and does not establish causation."
    try:
        metrics["feature_importance"] = _importance(deployment_model)
        metrics["feature_importance_error"] = None
    except Exception as exc:
        metrics["feature_importance"] = {}
        metrics["feature_importance_error"] = f"Feature importance could not be extracted: {type(exc).__name__}: {exc}"

    metadata = _feature_metadata(X, features, numeric)
    bundle = {
        "artifact_version": 2,
        "model": deployment_model,
        "features": [str(feature) for feature in features],
        "target": str(target),
        "feature_metadata": metadata,
        "metrics": metrics,
    }
    _atomic_save(bundle, Path(model_path))
    return metrics


def _legacy_metadata(bundle: dict) -> dict[str, dict]:
    features = bundle.get("features", [])
    model = bundle.get("model")
    prep = getattr(model, "named_steps", {}).get("prep") if model is not None else None
    numeric = set()
    categories = {}
    if prep is not None:
        for name, transformer, columns in getattr(prep, "transformers_", []):
            if name == "num":
                numeric.update(map(str, columns))
            elif name == "cat":
                encoder = transformer.named_steps.get("encode")
                if encoder is not None and hasattr(encoder, "categories_"):
                    categories.update({str(column): [str(value) for value in values] for column, values in zip(columns, encoder.categories_)})
    metadata = {}
    for feature in features:
        if str(feature) in numeric or str(feature).strip().lower() in NUMERIC_FEATURES:
            metadata[str(feature)] = {"type": "number", "minimum": 0.0, "maximum": 100.0}
        else:
            metadata[str(feature)] = {"type": "categorical", "categories": categories.get(str(feature), [])}
    return metadata


def load_feature_metadata(model_path=MODEL_PATH) -> tuple[list[str], dict[str, dict]]:
    import joblib

    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"No trained placement model was found at {path}.")
    bundle = joblib.load(path)
    features = list(bundle.get("features", []))
    metadata = bundle.get("feature_metadata") or _legacy_metadata(bundle)
    return features, metadata


def _is_missing_input(value) -> bool:
    if value is None:
        return True
    try:
        missing = pd.isna(value)
        return bool(missing) if not hasattr(missing, "__len__") else False
    except (TypeError, ValueError):
        return False


def _validated_prediction_inputs(features: dict, required: list[str], metadata: dict[str, dict]):
    if not isinstance(features, dict):
        raise ValueError("Prediction features must be supplied as a field-to-value mapping.")
    missing = [name for name in required if name not in features]
    if missing:
        raise ValueError("Missing required prediction feature(s): " + ", ".join(missing) + ".")
    values = {}
    warnings = []
    for name in required:
        value = features[name]
        spec = metadata.get(name, {})
        if spec.get("type") == "number":
            if _is_missing_input(value) or (isinstance(value, str) and not value.strip()):
                values[name] = np.nan
                continue
            if isinstance(value, (bool, np.bool_)):
                raise ValueError(f"Feature '{name}' must be a numeric score, not a boolean.")
            try:
                numeric = float(pd.to_numeric(value, errors="raise"))
            except (TypeError, ValueError, OverflowError):
                raise ValueError(f"Feature '{name}' must be numeric; received {value!r}.") from None
            if not math.isfinite(numeric):
                raise ValueError(f"Feature '{name}' must be a finite numeric value.")
            if name.strip().lower().endswith("_p") and not 0 <= numeric <= 100:
                raise ValueError(f"Feature '{name}' must be between 0 and 100; received {numeric}.")
            values[name] = numeric
        elif spec.get("type") == "categorical":
            if _is_missing_input(value) or (isinstance(value, str) and not value.strip()):
                values[name] = np.nan
                continue
            category = str(value).strip()
            allowed = spec.get("categories") or []
            if allowed and category not in allowed:
                warnings.append(
                    f"Feature '{name}' value {category!r} was not observed during training; "
                    "the encoder will ignore this category."
                )
            values[name] = category
        else:
            values[name] = value
    return values, warnings


def predict(features, model_path=MODEL_PATH):
    import joblib

    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"No trained placement model was found at {path}.")
    bundle = joblib.load(path)
    required = list(bundle["features"])
    metadata = bundle.get("feature_metadata") or _legacy_metadata(bundle)
    values, warnings = _validated_prediction_inputs(features, required, metadata)
    input_frame = pd.DataFrame([values], columns=required)
    model = bundle["model"]
    prediction = model.predict(input_frame)[0]
    result = {
        "prediction": str(prediction),
        "note": "This is a model estimate, not a guarantee. Model scores are uncalibrated outputs, not actual placement chances.",
        "warnings": warnings,
    }
    if hasattr(model, "predict_proba"):
        result["model_scores"] = {
            str(label): float(score)
            for label, score in zip(model.classes_, model.predict_proba(input_frame)[0])
        }
    return result
