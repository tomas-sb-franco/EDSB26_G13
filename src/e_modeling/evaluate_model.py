from sklearn import metrics
from datetime import datetime, timezone
import pandas as pd

from src.z_config.model_stats import MODEL_STATS
from src.z_config.models import MODEL_THRESHOLDS
from src.e_modeling.train_model import apply_model


def evaluate_model(
    model_name: str,
    fitted_model: object,
    datasets: dict[str, tuple[pd.DataFrame, pd.Series]],
    threshold: float = None,
):
    """
    Evaluate a fitted model on multiple datasets and return evaluation metrics.

    Args:
        model_name (str): The name of the model to be evaluated.
        fitted_model (object): The fitted model to be evaluated.
        datasets (dict): A dictionary containing dataset names as keys and tuples of (X, y) as values.
        threshold (float, optional): The threshold for binary classification. If None, the default threshold from MODEL_THRESHOLDS will be used.

    Returns:
        pd.DataFrame: A DataFrame containing evaluation metrics for each dataset.
    """

    # threshold may be given as an argument (e.g. Final model evaluation)
    # configured in the model config or it may be None (e.g. during development phase)
    if threshold is None:
        threshold = MODEL_THRESHOLDS.get(model_name, 0.5)

    now = datetime.now(timezone.utc)

    records = []

    for dataset_name, (X, y) in datasets.items():

        y = y.squeeze()

        # Predicted probabilities
        p = apply_model(X, fitted_model)

        # Binary predictions
        flagged = p >= threshold

        records.append(
            {
                "date": now,
                "model_name": model_name,
                "dataset": dataset_name,
                "accuracy": float(metrics.accuracy_score(y, flagged)),
                "balanced_accuracy": float(metrics.balanced_accuracy_score(y, flagged)),
                "precision": float(
                    metrics.precision_score(y, flagged, zero_division=0)
                ),
                "recall": float(metrics.recall_score(y, flagged)),
                "f1": float(metrics.f1_score(y, flagged, zero_division=0)),
                "roc_auc": float(metrics.roc_auc_score(y, p)),
                "pr_auc": float(metrics.average_precision_score(y, p)),
                "log_loss": float(metrics.log_loss(y, p)),
                "brier": float(metrics.brier_score_loss(y, p)),
                "matthews_corrcoef": float(metrics.matthews_corrcoef(y, flagged)),
                "notes": "",
            }
        )

    results = pd.DataFrame(records, columns=MODEL_STATS).round(3)

    return results
