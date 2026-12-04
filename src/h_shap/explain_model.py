import joblib

from src.f_inference.load_model import load_model

from src.h_shap.shap_preparation import (
    prepare_shap_data,
    create_prediction_function,
)

from src.h_shap.shap_explainer import (
    build_shap_explainer,
    calculate_shap_values,
)

from src.h_shap.shap_plots import (
    save_feature_importance,
    save_beeswarm,
    save_dependence_plots,
)

from src.z_config.dir import (
    FINAL_MODEL_ARTIFACTS_DIR,
    REPORTS_SHAP_OUTPUT_DIR,
)

from src.z_config.shap import (
    SHAP_RANDOM_STATE,
    SHAP_BACKGROUND_SIZE,
    SHAP_MAX_SAMPLES,
    SHAP_MAX_FEATURES,
)


def explain_model(
    model,
    model_name: str,
    fitted_steps: list,
    selected_features: list,
    X_background,
    X_test,
    verbose: bool = False,
):
    """
    Coordinate the SHAP analysis of the final trained model.

    Background data comes from Train + Validation.
    Explanations are generated for the held-out test dataset.
    """

    # Exclude baseline models
    if model_name == "Baseline (base rate)":

        print(
            "SHAP analysis skipped: baseline models "
            "do not learn feature relationships."
        )

        return None

    # Create output directory
    REPORTS_SHAP_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Prepare background and test data
    X_background_processed = prepare_shap_data(
        X_background,
        fitted_steps,
        selected_features,
    )

    X_test_processed = prepare_shap_data(
        X_test,
        fitted_steps,
        selected_features,
    )

    # Sample observations
    X_background_processed = X_background_processed.sample(
        n=min(
            SHAP_BACKGROUND_SIZE,
            len(X_background_processed),
        ),
        random_state=SHAP_RANDOM_STATE,
    )

    X_test_processed = X_test_processed.sample(
        n=min(
            SHAP_MAX_SAMPLES,
            len(X_test_processed),
        ),
        random_state=SHAP_RANDOM_STATE,
    )

    # Create prediction function
    predict_function = create_prediction_function(
        model,
        X_background_processed.columns.tolist(),
    )

    # Build explainer
    explainer, explainer_name = build_shap_explainer(
        model,
        model_name,
        X_background_processed,
        predict_function,
    )

    # Calculate SHAP values
    shap_values = calculate_shap_values(
        explainer,
        explainer_name,
        X_test_processed,
        model,
    )

    # Generate feature importance
    importance_df = save_feature_importance(
        shap_values,
        REPORTS_SHAP_OUTPUT_DIR,
    )

    # Generate beeswarm plot
    save_beeswarm(
        shap_values,
        REPORTS_SHAP_OUTPUT_DIR,
    )

    # Generate dependence plots
    save_dependence_plots(
        shap_values,
        importance_df,
        REPORTS_SHAP_OUTPUT_DIR,
    )

    # Log summary
    if verbose:

        print("\nSHAP analysis completed.")
        print(f"Model: {model_name}")
        print(f"Explainer: {explainer_name}")

        print("\nTop features:")

        print(importance_df.head(SHAP_MAX_FEATURES).to_string(index=False))

        print(f"\nOutputs saved to: {REPORTS_SHAP_OUTPUT_DIR}")

    return shap_values


def run_shap_analysis(
    verbose: bool = True,
):
    """
    Load the final model and saved SHAP data,
    then execute the SHAP analysis.
    """

    # Load final model
    (
        model_name,
        model,
        fitted_steps,
        selected_features,
        _metadata,
        _threshold,
    ) = load_model()

    # Load SHAP data artifact
    shap_data_path = FINAL_MODEL_ARTIFACTS_DIR / "shap_data.joblib"

    shap_data = joblib.load(shap_data_path)

    # Retrieve background and test data
    X_background = shap_data["X_background"]
    X_test = shap_data["X_test"]

    # Execute SHAP analysis
    return explain_model(
        model=model,
        model_name=model_name,
        fitted_steps=fitted_steps,
        selected_features=selected_features,
        X_background=X_background,
        X_test=X_test,
        verbose=verbose,
    )


if __name__ == "__main__":

    run_shap_analysis(
        verbose=True,
    )
