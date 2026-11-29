from sklearn import metrics
from datetime import datetime
import pandas as pd

from src.z_config.model_stats import MODEL_STATS
from src.z_config.models import MODEL_THRESHOLDS
from src.e_modeling.train_model import apply_model


def evaluate_model(
    model_name,
    fitted_model,
    x_train,
    y_train,
    x_validation,
    y_validation,
):
    """
    Evaluate a fitted model on both training and validation datasets.

    Args:
        model_name (str): The name of the model to evaluate.
        fitted_model (object): The fitted model.
        x_train (pd.DataFrame): The training data.
        y_train (pd.Series): The training labels.
        x_validation (pd.DataFrame): The validation data.
        y_validation (pd.Series): The validation labels.

    Returns:
        pd.DataFrame: A DataFrame containing the evaluation metrics for each dataset.
    """

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    results = pd.DataFrame(columns=MODEL_STATS)

    threshold = MODEL_THRESHOLDS.get(model_name)

    if threshold is None:
        raise ValueError(f"No threshold configured for model: '{model_name}'")

    for dataset_name, x, y in [
        ("train", x_train, y_train),
        ("validation", x_validation, y_validation),
    ]:
        y = y.squeeze()

        # Predicted probabilities
        p = apply_model(x, fitted_model)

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
