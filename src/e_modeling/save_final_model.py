import csv
import json
import joblib
import pandas as pd

from datetime import datetime, timezone

from src.z_config.dir import FINAL_MODEL_ARTIFACTS_DIR, REPORTS_MODEL_HISTORY_DIR
from src.e_modeling.train_model import apply_model


def save_final_model(
    model_name: str,
    fitted_model: object,
    fitted_steps: list,
    results: pd.DataFrame,
    model_params: dict,
    selected_features: list,
    threshold: float,
    y_final: pd.Series,
    y_test: pd.Series,
    y_final_proba: pd.Series,
    y_test_proba: pd.Series,
    X_test: pd.DataFrame,
) -> None:
    """
    Save the final fitted model and record final training and test metrics.

    Unlike save_best_model(), this function does not compare models.
    Test metrics are recorded for reporting purposes only.
    """

    # --------------------------------------------------
    # 1. Create final model directory
    # --------------------------------------------------

    final_model_dir = FINAL_MODEL_ARTIFACTS_DIR

    final_model_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------
    # 2. Retrieve final training and test results
    # --------------------------------------------------

    train_row = results.loc[results["dataset"] == "final_train"].iloc[0]
    test_row = results.loc[results["dataset"] == "test"].iloc[0]

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    # --------------------------------------------------
    # 3. Extract metrics
    # --------------------------------------------------

    metric_columns = [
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

    train_metrics = {metric: float(train_row[metric]) for metric in metric_columns}

    test_metrics = {metric: float(test_row[metric]) for metric in metric_columns}

    # --------------------------------------------------
    # 4. Prepare metadata
    # --------------------------------------------------

    metadata = {
        "model_name": model_name,
        "date": now,
        "threshold": threshold,
        "hyperparameters": model_params,
        "selected_features": selected_features,
        "training_metrics": train_metrics,
        "test_metrics": test_metrics,
    }

    # --------------------------------------------------
    # 5. Prepare model artifact
    # --------------------------------------------------

    model_artifact = {
        "model_name": model_name,
        "model": fitted_model,
        "pipeline": fitted_steps,
        "threshold": threshold,
        "selected_features": selected_features,
        "hyperparameters": model_params,
        "metadata": metadata,
    }

    # --------------------------------------------------
    # 6. Save final model artifact
    # --------------------------------------------------

    joblib.dump(
        model_artifact,
        final_model_dir / "final_model.joblib",
    )

    # --------------------------------------------------
    # 7. Save metadata JSON
    # --------------------------------------------------

    with open(
        final_model_dir / "metadata.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            metadata,
            f,
            indent=4,
            ensure_ascii=False,
            default=str,
        )

    # --------------------------------------------------
    # 8. Save analytics artifact
    # --------------------------------------------------

    final_analytics_artifact = {
        "model_name": model_name,
        "date": now,
        "hyperparameters": model_params,
        "selected_features": selected_features,
        "threshold": threshold,
        "results": results,
        "y_final": y_final,
        "y_final_proba": y_final_proba,
        "y_test": y_test,
        "y_test_proba": y_test_proba,
        "X_test": X_test,
    }

    joblib.dump(
        final_analytics_artifact,
        FINAL_MODEL_ARTIFACTS_DIR / "analytics.joblib",
    )

    # --------------------------------------------------
    # 9. Log final execution to CSV
    # --------------------------------------------------

    csv_dir = REPORTS_MODEL_HISTORY_DIR

    csv_dir.mkdir(parents=True, exist_ok=True)

    csv_path = csv_dir / "model_execution_history.csv"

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
            "hyperparameters": json.dumps(
                model_params,
                default=str,
            ),
            "selected_features": json.dumps(
                selected_features,
                default=str,
            ),
        }

        execution_records.append(execution_record)

    write_header = not csv_path.exists() or csv_path.stat().st_size == 0

    with open(
        csv_path,
        "a",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=execution_records[0].keys(),
        )

        if write_header:
            writer.writeheader()

        writer.writerows(execution_records)

    # --------------------------------------------------
    # 10. Log summary
    # --------------------------------------------------

    print(f"\nFinal model saved successfully.")
    print(f"Model Name: {model_name}")
    print(f"Training ROC-AUC: {train_metrics['roc_auc']:.4f}")
    print(f"Test ROC-AUC: {test_metrics['roc_auc']:.4f}")
    print(f"Threshold: {threshold}")
    print(f"Artifact: {final_model_dir / 'final_model.joblib'}")
