import pandas as pd


def fit_model(
    model_class: object,
    model_params: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    verbose: bool = False,
) -> dict:
    """
    Fit a model using the supplied model class and hyperparameters.
    """

    if verbose:
        print(f"\nFitting model '{model_class.__name__}'...")

    model = model_class(**model_params)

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
