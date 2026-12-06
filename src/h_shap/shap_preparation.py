import numpy as np
import pandas as pd

from src.e_modeling.model_pipeline import apply_model_pipeline


def prepare_shap_data(
    X: pd.DataFrame,
    fitted_steps: list,
    selected_features: list,
) -> pd.DataFrame:
    """
    Apply the fitted preprocessing pipeline to the selected features.
    """

    X = X[selected_features].copy()

    X_processed = apply_model_pipeline(
        X,
        fitted_steps,
    )

    if not isinstance(X_processed, pd.DataFrame):

        X_processed = pd.DataFrame(
            X_processed,
            columns=selected_features,
            index=X.index,
        )

    return X_processed


def create_prediction_function(
    model,
    feature_names: list,
):
    """
    Return a prediction function for the probability of churn (class 1).
    """

    if not hasattr(model, "predict_proba"):
        raise TypeError("The selected model does not support predict_proba().")

    if not hasattr(model, "classes_"):
        raise AttributeError("The selected model does not expose classes_.")

    classes = list(model.classes_)

    if 1 not in classes:
        raise ValueError("Class 1 (Churned) was not found in model.classes_.")

    churn_index = classes.index(1)

    def predict_function(data):

        if isinstance(data, pd.DataFrame):
            X = data.copy()

        else:
            X = pd.DataFrame(
                data,
                columns=feature_names,
            )

        return model.predict_proba(X)[:, churn_index]

    return predict_function
