import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime

from src.z_config.dir import MODELS_DIR, BEST_MODEL_ARTIFACTS_DIR
from src.z_config.models import MODEL_THRESHOLDS


def save_best_model(
    model_name: str,
    fitted_model: object,
    fitted_steps: list[dict],
    results: pd.DataFrame,
    x_train: pd.DataFrame,
    model_params: dict,
    selected_features: list,
) -> None:
    """
    Save the best-performing version of a model based on validation ROC-AUC.

    Saves:
        1. Model-specific fitted artifact.
        2. Model-specific JSON metadata.
        3. Global best artifact for deployment.
    """

    # Create model-specific directory
    models_dir = MODELS_DIR / model_name.replace(" ", "_").lower()
    models_dir.mkdir(parents=True, exist_ok=True)

    # Retrieve validation results
    validation_row = results.loc[results["dataset"] == "validation"].iloc[0]

    # Retrieve and validate current ROC-AUC
    current_score = float(validation_row["roc_auc"])

    # Define model-specific metadata path
    json_path = models_dir / f"{model_name}_best.json"

    # By default, save the current results.
    should_save = True

    # If previous results exist, compare their ROC-AUC scores.
    if json_path.exists():
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                previous_run = json.load(f)

            previous_score = previous_run.get("roc_auc", -np.inf)

            # Only save if the current model outperforms the previous one.
            should_save = current_score >= previous_score

        # If the existing JSON is corrupted or unreadable, overwrite it.
        except (json.JSONDecodeError, OSError):
            should_save = True

    # Stop if the current results should not replace the previous ones.
    if not should_save:
        return

    # Prepare metadata
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    threshold = MODEL_THRESHOLDS.get(model_name, 0.5)

    best_run = {
        "model": model_name,
        "date": now,
        "threshold": threshold,
        "metric": "roc_auc",
        "roc_auc": current_score,
        "validation_metrics": {
            "accuracy": float(validation_row["accuracy"]),
            "balanced_accuracy": float(validation_row["balanced_accuracy"]),
            "precision": float(validation_row["precision"]),
            "recall": float(validation_row["recall"]),
            "f1": float(validation_row["f1"]),
            "roc_auc": float(validation_row["roc_auc"]),
            "pr_auc": float(validation_row["pr_auc"]),
            "log_loss": float(validation_row["log_loss"]),
            "brier": float(validation_row["brier"]),
            "matthews_corrcoef": float(validation_row["matthews_corrcoef"]),
        },
        "hyperparameters": model_params,
        "features": x_train.columns.tolist(),
        "selected_features": selected_features,
        #        "feature_set": feature_set, # placeholder to include features selected in this trial
        "pipeline": fitted_steps,
    }

    artifact = {
        "model": model_name,
        "threshold": threshold,
        "model": fitted_model,
        "pipeline": fitted_steps,
        "metadata": best_run,
        "selected_features": selected_features,
    }

    # Save fitted model and preprocessing pipeline
    joblib.dump(
        artifact,
        models_dir / f"{model_name}_best_model.joblib",
    )

    # Save metadata
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            best_run,
            f,
            indent=4,
            ensure_ascii=False,
            default=str,
        )

    # Save global best model for deployment
    BEST_MODEL_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    global_json = BEST_MODEL_ARTIFACTS_DIR / "metadata.json"

    # 1. Load the current best model's score from the global metadata file
    try:
        with open(global_json, "r", encoding="utf-8") as f:
            global_score = json.load(f).get("roc_auc", -np.inf)
    except (FileNotFoundError, json.JSONDecodeError):
        global_score = -np.inf

    # 2. Save the current model as the best model if its score is better than the global best score
    if current_score >= global_score:
        joblib.dump(artifact, BEST_MODEL_ARTIFACTS_DIR / "churn_model.joblib")

        with open(global_json, "w", encoding="utf-8") as f:
            json.dump(best_run, f, indent=4, ensure_ascii=False, default=str)
