from src.z_config.models import MODEL_CONFIGS


def fit_model_pipeline(X, model_name, verbose=False):
    """
    Fit a model pipeline on the given data.

    Args:
        X (pd.DataFrame): The input data.
        model_name (str): The name of the model.
        verbose (bool): Whether to print verbose output.

    Returns:
        tuple: A tuple containing the transformed data and the fitted steps.
    """

    if model_name not in MODEL_CONFIGS:
        raise ValueError(f"Model '{model_name}' not found in MODEL_CONFIGS.")

    model_pipeline = MODEL_CONFIGS[model_name].get("pipeline", [])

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


if __name__ == "__main__":

    # Example usage
    from pipeline.preprocessing import preprocessing
    from src.z_config.pipelines import LR_PIPELINE

    # Load and preprocess the data
    X_train, X_validation, X_test, y_train, y_validation, y_test = preprocessing()

    # Fit the pipeline on the training data
    X_train_transformed, fitted_steps = fit_model_pipeline(
        X_train, "Logistic Regression", verbose=True
    )

    # To apply the fitted pipeline to new data (e.g., X_validation)
    X_validation_transformed = apply_model_pipeline(
        X_validation, fitted_steps, verbose=True
    )
