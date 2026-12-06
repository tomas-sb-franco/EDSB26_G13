import pandas as pd


def fit_model_pipeline(
    X: pd.DataFrame, model_pipeline: list, verbose: bool = False
) -> tuple[pd.DataFrame, list]:
    """
    Fit a model pipeline on the given data.

    Args:
        X (pd.DataFrame): The input data.
        model_pipeline (list): The pipeline of transformations to apply.
        verbose (bool): Whether to print verbose output.

    Returns:
        tuple: A tuple containing the transformed data and the fitted steps.
    """

    X = X.copy()
    fitted_steps = []

    for step in model_pipeline:
        if verbose:
            print(f"\nFit pipeline > step: {step['name']}")

        # Fit the transformation and retrieve fitted parameters
        params = step["fit"](X, **step["params"])

        # Apply the transformation using the fitted parameters
        X = step["apply"](X, **params)

        # Store the fitted transformation for future application
        fitted_steps.append(
            {"name": step["name"], "apply": step["apply"], "fitted_params": params}
        )

    return X, fitted_steps


def apply_model_pipeline(X, fitted_steps, verbose=False):
    """
    Apply a fitted model pipeline to the given data.

    Args:
        X (pd.DataFrame): The input data.
        fitted_steps (list): A list of fitted transformation steps.
        verbose (bool): Whether to print verbose output.

    Returns:
        pd.DataFrame: The transformed data.
    """

    X = X.copy()

    for step in fitted_steps:

        if verbose:
            print(f"\nApply pipeline > step: {step['name']}")

        # Apply each previously fitted transformation
        X = step["apply"](X, **step["fitted_params"])

    return X
