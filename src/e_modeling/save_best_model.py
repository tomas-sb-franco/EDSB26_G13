import csv
import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timezone

from src.z_config.dir import MODELS_DIR, BEST_MODEL_ARTIFACTS_DIR, REPORTS_DIR

# We need two separate comparisons in this function:
# 1. Best within the model: Save a model-specific artifact only when its validation ROC-AUC improves over the previous best run of that same model.
# 2. Best overall: Compare the current run against the global best model, regardless of whether the current run became the best in its own model category.

# We also need an execution history CSV that records every run, including runs that don't improve either best score.


def save_best_model(
    model_name: str,
    fitted_model: object,
    fitted_steps: list[dict],
    results: pd.DataFrame,
    features: pd.DataFrame,
    model_params: dict,
    selected_features: list,
    threshold: float,
    threshold_metrics: pd.DataFrame,
) -> None:
    """
    Log every model execution and save:
        1. The best version of each model.
        2. The best model across all model types.

    Model selection is based on validation ROC-AUC.
    """

    # ------------------------------------------------------------------
    # 1. Create directories
    # ------------------------------------------------------------------

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    models_dir = MODELS_DIR / model_name.replace(" ", "_").lower()
    models_dir.mkdir(parents=True, exist_ok=True)
    BEST_MODEL_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 2. Retrieve validation results
    # ------------------------------------------------------------------

    # Retrieve validation results
    validation_row = results.loc[results["dataset"] == "validation"].iloc[0]

    # Retrieve and validate current ROC-AUC
    current_score = float(validation_row["roc_auc"])

    # ------------------------------------------------------------------
    # 3. Prepare metadata
    # ------------------------------------------------------------------

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    metrics = {
        metric: float(validation_row[metric])
        for metric in [
            "accuracy",
            "balanced_accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "pr_auc",
            "log_loss",
            "brier",
            "matthews_corrcoef",
        ]
    }

    best_run = {
        "model_name": model_name,
        "date": now,
        "threshold": threshold,
        "metric": "roc_auc",
        "roc_auc": current_score,
        "validation_metrics": metrics,
        "hyperparameters": model_params,
        "features": features,
        "selected_features": selected_features,
    }

    model_artifact = {
        "model_name": model_name,
        "model": fitted_model,
        "threshold": threshold,
        "pipeline": fitted_steps,
        "selected_features": selected_features,
        "metadata": best_run,
    }

    threshold_artifact = {
        "model_name": model_name,
        "date": now,
        "threshold": threshold,
        "optimization_metric": "f1",
        "threshold_metrics": threshold_metrics,
    }

    # ------------------------------------------------------------------
    # 4. Log EVERY execution to CSV (train + validation)
    # ------------------------------------------------------------------

    csv_path = REPORTS_DIR / "model_execution_history.csv"

    execution_records = []

    for _, row in results.iterrows():

        execution_record = {
            "date": now,
            "model_name": model_name,
            "dataset": row["dataset"],
            "roc_auc": row["roc_auc"],
            "accuracy": row["accuracy"],
            "balanced_accuracy": row["balanced_accuracy"],
            "precision": row["precision"],
            "recall": row["recall"],
            "f1": row["f1"],
            "pr_auc": row["pr_auc"],
            "log_loss": row["log_loss"],
            "brier": row["brier"],
            "matthews_corrcoef": row["matthews_corrcoef"],
            "threshold": threshold,
            "hyperparameters": json.dumps(model_params, default=str),
            "features": json.dumps(features, default=str),
            "selected_features": json.dumps(selected_features, default=str),
        }

        execution_records.append(execution_record)

    write_header = not csv_path.exists() or csv_path.stat().st_size == 0

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=execution_records[0].keys(),
        )

        if write_header:
            writer.writeheader()

        writer.writerows(execution_records)

    # ------------------------------------------------------------------
    # 5. Check whether this is the best version of this model
    # ------------------------------------------------------------------

    # Define model-specific metadata path
    model_json = models_dir / f"{model_name}_best.json"

    # By default, save the current results.
    should_save_model = True

    # If previous results exist, compare their ROC-AUC scores.
    if model_json.exists():
        try:
            with open(model_json, "r", encoding="utf-8") as f:
                previous_run = json.load(f)

            previous_score = previous_run.get("roc_auc", -np.inf)

            # Only save if the current model outperforms the previous one.
            should_save_model = current_score > previous_score

        # If the existing JSON is corrupted or unreadable, overwrite it.
        except (json.JSONDecodeError, OSError):
            should_save_model = True

    # ------------------------------------------------------------------
    # 6. Save model-specific best
    # ------------------------------------------------------------------

    if should_save_model:

        joblib.dump(model_artifact, models_dir / f"{model_name}_best.joblib")

        with open(model_json, "w", encoding="utf-8") as f:
            json.dump(
                best_run,
                f,
                indent=4,
                ensure_ascii=False,
                default=str,
            )

        # Save threshold-performance data alongside the winning model
        joblib.dump(
            threshold_artifact,
            models_dir / f"{model_name}_threshold_analysis.joblib",
        )

    # ------------------------------------------------------------------
    # 7. Check whether this is the best model across ALL model types
    # ------------------------------------------------------------------

    # Save global best model for deployment
    BEST_MODEL_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    global_json = BEST_MODEL_ARTIFACTS_DIR / "metadata.json"
    global_artifact = BEST_MODEL_ARTIFACTS_DIR / "churn_model.joblib"

    should_save_global = True

    if global_json.exists():
        try:
            with open(global_json, "r", encoding="utf-8") as f:
                global_run = json.load(f)

            global_score = float(global_run.get("roc_auc", -np.inf))

            should_save_global = current_score > global_score

        except (json.JSONDecodeError, OSError, TypeError, ValueError):
            should_save_global = True

    # ------------------------------------------------------------------
    # 8. Save global best (independent of model-specific best)
    # ------------------------------------------------------------------

    if should_save_global:

        # Save the model for deployment
        joblib.dump(model_artifact, global_artifact)

        # Save the metadata
        with open(global_json, "w", encoding="utf-8") as f:
            json.dump(
                best_run,
                f,
                indent=4,
                ensure_ascii=False,
                default=str,
            )

        # Save threshold-performance
        joblib.dump(
            threshold_artifact,
            models_dir / f"{model_name}_threshold_analysis.joblib",
        )

    # ------------------------------------------------------------------
    # 9. Log summary
    # ------------------------------------------------------------------

    print(f"\nModel: {model_name}")
    print(f"Validation ROC-AUC: {current_score:.4f}")
    print(f"Best in its category: {should_save_model}")
    print(f"Best across all models: {should_save_global}")
