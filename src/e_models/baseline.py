from importlib.util import find_spec
from datetime import date
import pandas as pd
import numpy as np
from sklearn import metrics
from sklearn.dummy import DummyClassifier
from src.config import MODEL_STATS


def dummy_classifier(x_train, y_train, x_validation, y_validation):
    """
    Trains and evaluates a Dummy Classifier.

    Parameters
    ----------
    x_train : pd.DataFrame
        Training features.
    y_train : pd.Series
        Training target.
    x_validation : pd.DataFrame
        Validation features.
    y_validation : pd.Series
        Validation target.

    Returns
    -------
    tuple
        - fitted : dict: dictionary containing the fitted Dummy Classifier.
        - results : pd.DataFrame: evaluation metrics for the Dummy Classifier.
    """
    today = date.today().isoformat()

    results = pd.DataFrame(columns=MODEL_STATS)
    fitted = {}

    name = "Baseline (base rate)"
    model = DummyClassifier(strategy="prior").fit(
        x_train, y_train
    )  # prior strategy predicts the class that has the highest prior probability in the training set
    fitted[name] = model

    for dataset, x, y in [
        ("train", x_train, y_train),
        ("validation", x_validation, y_validation),
    ]:
        p = np.asarray(model.predict_proba(x))[:, 1]
        flagged = p >= 0.5
        results.loc[len(results)] = [
            today,
            name,
            dataset,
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

    return fitted, results
