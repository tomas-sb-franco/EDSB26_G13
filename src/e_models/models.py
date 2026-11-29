from datetime import date, datetime

import numpy as np
import pandas as pd
import json

from sklearn import metrics

from src.z_config.model_stats import MODEL_STATS
from src.z_config.models import MODEL_CONFIGS, MODEL_THRESHOLDS
from src.z_config.dir import BEST_MODEL_DIR


def train_model(
    model_name,
    x_train,
    y_train,
    x_validation,
    y_validation,
    feature_set="KEEP_ONLY",
):
    """
    Train and evaluate a model defined in MODEL_CONFIGS.
    The best model configuration is tracked separately for each model
    family. A JSON file is updated only when a newly trained model
    achieves a higher validation ROC-AUC than the previous best run.

    Parameters
    ----------
    model_name : str
        The name of the model to train.
    x_train : pd.DataFrame
        The training features.
    y_train : pd.Series
        The training target.
    x_validation : pd.DataFrame
        The validation features.
    y_validation : pd.Series
        The validation target.

    Returns
    -------
    fitted : dict
        A dictionary containing the fitted model.
    results : pd.DataFrame
        A DataFrame containing the evaluation results.
    """

    # Validate that the requested model exists in the configuration registry
    if model_name not in MODEL_CONFIGS:
        raise ValueError(f"Model '{model_name}' not found in MODEL_CONFIGS.")

    # Get the current date and time
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Initialise benchmark results table
    results = pd.DataFrame(columns=MODEL_STATS)

    # Retrieve model class and hyperparameters from configuration
    model_class = MODEL_CONFIGS[model_name]["class"]
    model_params = MODEL_CONFIGS[model_name]["params"]

    # Instantiate the model with the specified hyperparameters
    model = model_class(**model_params)

    # Squeeze the target variables to 1D arrays required by Scikit-Learn
    y_train = y_train.squeeze()
    y_validation = y_validation.squeeze()

    # Train model
    model.fit(x_train, y_train)

    # Store fitted model
    fitted = {model_name: model}

    # Evaluate model on both train and validation datasets
    for dataset_name, x, y in [
        ("train", x_train, y_train),
        ("validation", x_validation, y_validation),
    ]:

        # Predicted probabilities of the positive class
        p = model.predict_proba(x)[:, 1]

        # Binary predictions using the model-specific threshold
        threshold = MODEL_THRESHOLDS.get(model_name, 0.5)
        flagged = p >= threshold

        # Compute and store evaluation metrics
        results.loc[len(results)] = [
            now,
            model_name,
            dataset_name,
            float(metrics.accuracy_score(y, flagged)),
            float(metrics.balanced_accuracy_score(y, flagged)),
            float(metrics.precision_score(y, flagged, zero_division=0)),
            float(metrics.recall_score(y, flagged)),
            float(metrics.f1_score(y, flagged, zero_division=0)),
            float(metrics.roc_auc_score(y, p)),
            float(metrics.average_precision_score(y, p)),
            float(metrics.log_loss(y, p)),
            float(metrics.brier_score_loss(y, p)),
            float(metrics.matthews_corrcoef(y, flagged)),  # test
            "",
        ]

        results = results.round(3)

    # Persist best hyperparameters for this model family
    models_dir = BEST_MODEL_DIR
    models_dir.mkdir(parents=True, exist_ok=True)

    validation_row = results.loc[results["dataset"] == "validation"].iloc[0]

    current_score = float(validation_row["roc_auc"])

    json_path = models_dir / f"{model_name}_best.json"

    save_json = False

    if not json_path.exists():
        save_json = True

    else:
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                previous_run = json.load(f)

            previous_score = previous_run.get("roc_auc", -np.inf)

            if current_score > previous_score:
                save_json = True

        except Exception:
            save_json = True

    if save_json:

        best_run = {
            "model": model_name,
            "date": now,
            "feature_set": feature_set,
            "features": x_train.columns.tolist(),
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
        }

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(
                best_run,
                f,
                indent=4,
                ensure_ascii=False,
                default=str,
            )

    return fitted, results
