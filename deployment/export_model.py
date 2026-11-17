"""Export a fitted churn predictor for Gradio/Hugging Face.

Call `export_model(...)` from the existing training code, AFTER fitting.
No retraining, no hyperparameter tuning and no refitting of preprocessors.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

# Eight user-editable fields, selected based on the shared multi-model ranking.
EDITABLE_FEATURES = [
    "Contract",
    "Number of Referrals",
    "Tenure in Months",
    "Dependents",
    "Monthly Charge",
    "Age Category",
    "Payment Method",
    "Married",
]


def _slug(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    if not slug:
        raise ValueError("Model name must contain letters or numbers")
    return slug


def _json_safe(value: Any) -> Any:
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if value is None or pd.isna(value):
        return None
    return value


def export_model(
    *,
    model_name: str,
    fitted_model: Any,
    raw_feature_columns: Sequence[str],
    reference_customer: Mapping[str, Any] | pd.Series,
    fitted_preprocessor: Any | None = None,
    threshold: float = 0.5,
    editable_features: Sequence[str] = EDITABLE_FEATURES,
    output_dir: Path = MODEL_DIR,
) -> Path:
    """Save an already-fitted model and raw-input inference metadata.

    Parameters
    ----------
    fitted_model:
        Already-fitted estimator, supporting predict_proba.
    fitted_preprocessor:
        Already-fitted transformer with transform(), accepting raw input.
        If None, the fitted_model MUST directly accept raw DataFrames.
    raw_feature_columns:
        Exact, ordered raw columns expected by the fitted preprocessor/model.
    reference_customer:
        One internally consistent RAW profile with all required columns.
        Use a non-identifying profile; never export names/IDs/contact details.
    """
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    if not hasattr(fitted_model, "predict_proba"):
        raise TypeError("The fitted model must implement predict_proba")
    if fitted_preprocessor is not None and not hasattr(fitted_preprocessor, "transform"):
        raise TypeError("fitted_preprocessor must implement transform")

    columns = list(raw_feature_columns)
    if not columns or len(columns) != len(set(columns)):
        raise ValueError("raw_feature_columns must be nonempty and unique")
    row = dict(reference_customer)
    missing = [col for col in columns if col not in row]
    if missing:
        raise ValueError(f"Reference customer missing raw columns: {missing}")
    if not set(editable_features).intersection(columns):
        raise ValueError("None of the editable fields exist in raw feature columns")

    predictor = (
        Pipeline([("preprocess", fitted_preprocessor), ("model", fitted_model)])
        if fitted_preprocessor is not None
        else fitted_model
    )

    # Smoke-test inference BEFORE exporting. This catches incompatible pipelines.
    X_sample = pd.DataFrame([{col: row[col] for col in columns}], columns=columns)
    try:
        probabilities = predictor.predict_proba(X_sample)
    except Exception as exc:
        raise RuntimeError(
            "The model cannot predict from RAW inputs with this preprocessor. "
            "Export the fitted preprocessing object from modeling.py; "
            "do not reuse a preprocessing function that refits on inference data."
        ) from exc
    if probabilities.shape != (1, 2):
        raise ValueError("Expected binary predict_proba output with two columns")
    classes = list(predictor.classes_)
    if 1 not in classes and "1" not in classes:
        raise ValueError(f"Positive churn class 1 missing: {classes}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    slug = _slug(model_name)
    model_file = output_dir / f"{slug}.joblib"
    joblib.dump(predictor, model_file)

    metadata = {
        "model_name": model_name,
        "model_file": model_file.name,
        "feature_columns": columns,
        "editable_features": [col for col in editable_features if col in columns],
        "reference_profile": {col: _json_safe(row[col]) for col in columns},
        "threshold": float(threshold),
    }
    metadata_file = output_dir / f"{slug}.json"
    metadata_file.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return metadata_file
