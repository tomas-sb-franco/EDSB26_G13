# Fit pipeline
def fit_pipeline(X, pipeline, y=None):
    X = X.copy()
    fitted_steps = []

    for step in pipeline:

        # Fit the transformation and retrieve fitted parameters
        params = step["fit"](X, **step["params"])

        # Apply the transformation using the fitted parameters
        X = step["apply"](X, **params)

        # Store the fitted transformation for future application
        fitted_steps.append(
            {"name": step["name"], "apply": step["apply"], "fitted_params": params}
        )

    return X, fitted_steps


# Apply pipeline
def apply_pipeline(X, fitted_steps):

    X = X.copy()

    for step in fitted_steps:

        # Apply each previously fitted transformation
        X = step["apply"](X, **step["fitted_params"])

    return X


if __name__ == "__main__":

    from src.z_config.pipelines import PIPELINES

    #    from pathlib import Path
    import pandas as pd
    import pandas as pd

    #  Example usage
    df = pd.DataFrame(
        {
            "feature1": [1, 2, 3, 4, 5],
            "feature2": ["A", "B", "A", "B", "C"],
            "target": [0, 1, 0, 1, 0],
        }
    )

    pipeline = PIPELINES["LR"]  # Use the LR pipeline as an example
    X_transformed, fitted_steps = fit_pipeline(df.drop(columns="target"), pipeline)
    print("Transformed DataFrame:")
    print(X_transformed)

    # Apply the fitted pipeline to new data
    new_df = pd.DataFrame({"feature1": [6, 7], "feature2": ["A", "C"]})
    new_transformed = apply_pipeline(new_df, fitted_steps)
    print("New Transformed DataFrame:")
    print(new_transformed)
