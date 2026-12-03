from pipeline.preprocessing import preprocessing

# from pipeline.featuring import featuring
from src.b_eda.profiling_data import profile_data
from pipeline.feature_selection import apply_feature_selection
from pipeline.modeling import run_development, run_final_model
from src.z_config.models import MODELS_SELECTED, MODEL_CONFIGS
from src.e_modeling.quality_gate import run_quality_gate


def main():
    """
    Main function to orchestrate pipeline steps: preprocessing, feature selection and modeling.
    """

    # ------------------------------------------------------------------------------------------
    # 1. Load, clean, and apply feature engineering and split the data
    # ------------------------------------------------------------------------------------------
    X_train_t, X_val_t, X_test, y_train, y_val, y_test = preprocessing(
        verbose=True
    )  # we are using '_t' suffix to indicate temporary variables

    # ------------------------------------------------------------------------------------------
    # 2. Call the eda function with the DataFrame returned from preprocessing (optional)
    # ------------------------------------------------------------------------------------------
    # df = profile_data(df, "preprocessed")

    # ------------------------------------------------------------------------------------------
    # 3. For each selected model in config train, evaluate and save the best model
    # ------------------------------------------------------------------------------------------

    for model_name in MODELS_SELECTED:

        # Create copies of the training and validation sets to avoid modifying the original data
        X_train, X_val = X_train_t.copy(), X_val_t.copy()

        # Get the model configuration
        model_config = MODEL_CONFIGS.get(model_name, {})
        if not model_config:
            raise ValueError(
                f"Model configuration for '{model_name}' not found in MODEL_CONFIGS."
            )

        print(f"\n\n{'='*20} Processing model: {model_name} {'='*20}\n")

        # Apply model-specific feature selection
        X_train, selected_features = apply_feature_selection(
            X_train, model_name=model_name, verbose=True
        )
        X_val = X_val[selected_features]

        # Fit model pipeline, train model, evaluate and save (train + validation)
        fitted_model, fitted_steps, train_metrics, val_metrics = run_development(
            model_name,
            X_train,
            y_train,
            X_val,
            y_val,
            selected_features,
            verbose=True,
        )

    # Create copies of the training, validation and test sets to avoid modifying the original data
    X_train, X_val = X_train_t.copy(), X_val_t.copy()

    # ------------------------------------------------------------------------------------------
    # 4. Train the final model using the best hyperparameters and selected features
    # ------------------------------------------------------------------------------------------
    run_final_model(
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
        verbose=True,
    )

    # ------------------------------------------------------------------------------------------
    # 5. Run the quality gate to evaluate the final model against predefined quality requirements
    # ------------------------------------------------------------------------------------------
    quality_gate_passed = run_quality_gate(y_test)

    if not quality_gate_passed:
        raise SystemExit(
            "Final model did not meet the quality gate requirements. Please review the model performance."
        )

    # Call the tuning function with the DataFrame returned from preprocessing to optimize models hyperparameters
    #  df = tuning()

    # Call the model_evaluation with the DataFrame returned from preprocessing and hyperparametrs optmized during tuning to
    # optimze threshold and crate AUC/ROC figures.
    # df = model_evaluation()

    # Call the app function
    #  ???


if __name__ == "__main__":
    main()
