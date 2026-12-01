from src.z_config.models import MODEL_CONFIGS

import pandas as pd


def fit_model(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_params: dict = None,
    verbose: bool = False,
) -> dict:
    """
    Fit a model defined in MODEL_CONFIGS.

    Args:
        model_name (str): The name of the model to fit.
        X_train (pd.DataFrame): The training data.
        y_train (pd.Series): The training labels.

    Returns:
        dict: A dictionary containing the fitted model.
    """

    if model_name not in MODEL_CONFIGS:
        raise ValueError(f"Model '{model_name}' not found in MODEL_CONFIGS.")

    if verbose:
        print(f"\nFitting model '{model_name}'...")

    # Retrieve model class and hyperparameters from configuration and instantiate the model
    model_class = MODEL_CONFIGS[model_name]["class"]

    # Use provided parameters or configuration defaults
    if model_params is None:
        model_params = MODEL_CONFIGS[model_name]["params"]

    model = model_class(**model_params)

    if verbose:
        print(f"Model parameters: {model_params}")

    # Squeeze the target variable to a 1D array required by Scikit-Learn
    y_train = y_train.squeeze()

    # Train the model
    model.fit(X_train, y_train)

    return model


def apply_model(x: pd.DataFrame, model: object, verbose: bool = False) -> pd.Series:
    """
    Apply a fitted model to new data.

    Args:
        x (pd.DataFrame): The new data to apply the model to.
        model (object): The fitted model.

    Returns:
        pd.Series: The predicted probabilities for the positive class.
    """

    if verbose:
        print(f"Applying model '{model.__class__.__name__}'...")

    p = model.predict_proba(x)[:, 1]
    return p
