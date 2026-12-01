from sklearn import metrics
from datetime import datetime, timezone
import pandas as pd

from src.z_config.model_stats import MODEL_STATS
from src.z_config.models import MODEL_THRESHOLDS
from src.e_modeling.train_model import apply_model


def evaluate_model(
    model_name: str,
    fitted_model: object,
    X: pd.DataFrame,
    y: pd.Series,
    dataset_name: str,
    threshold: float = None,
):
    """
    Evaluate a fitted model on a given dataset.

    Args:
        model_name (str): The name of the model to evaluate.
        fitted_model (object): The fitted model.
        X (pd.DataFrame): The data.
        y (pd.Series): The labels.
        dataset_name (str): The name of the dataset (e.g., 'train', 'validation', 'test').

    Returns:
        pd.DataFrame: A DataFrame containing the evaluation metrics for each dataset.
    """

    now = datetime.now(timezone.utc)

    results = pd.DataFrame(columns=MODEL_STATS)

    if threshold is None:
        threshold = MODEL_THRESHOLDS.get(model_name, 0.5)

    y = y.squeeze()

    # Predicted probabilities
    p = apply_model(X, fitted_model)

    # Binary predictions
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

    return results.round(3)
