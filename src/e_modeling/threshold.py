import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score


def find_best_threshold(
    y_true,
    y_proba,
    verbose=False,
):
    """
    Find the best threshold for a binary classification model based on F1 score.

    Parameters:
    - y_true: array-like of shape (n_samples,) - True binary labels.
    - y_proba: array-like of shape (n_samples,) - Predicted probabilities for the positive class.
    - verbose: bool, optional (default=False) - If True, print the best threshold and F1 score.

    Returns:
    - best_threshold: float - The best threshold.
    - best_score: float - The best F1 score.
    - threshold_metrics: pd.DataFrame - A DataFrame containing the F1 score, precision, and recall for each threshold.
    """

    y_true = np.asarray(y_true).ravel()
    y_proba = np.asarray(y_proba).ravel()

    thresholds = np.arange(0.05, 0.96, 0.01)

    records = []

    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)

        records.append(
            {
                "threshold": float(threshold),
                "f1": f1_score(y_true, y_pred, zero_division=0),
                "precision": precision_score(y_true, y_pred, zero_division=0),
                "recall": recall_score(y_true, y_pred, zero_division=0),
            }
        )

    threshold_metrics = pd.DataFrame(records)

    best_index = threshold_metrics["f1"].idxmax()

    best_threshold = float(threshold_metrics.loc[best_index, "threshold"])
    best_score = float(threshold_metrics.loc[best_index, "f1"])

    if verbose:
        print(f"Best threshold: {best_threshold:.2f}")
        print(f"Validation F1: {best_score:.3f}")

    return best_threshold, best_score, threshold_metrics
