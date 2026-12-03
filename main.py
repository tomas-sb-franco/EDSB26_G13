from pipeline.preprocessing import preprocessing
from src.b_eda.profiling_data import profile_data
from src.z_config.models import MODELS_SELECTED, MODEL_CONFIGS
from pipeline.feature_selection import apply_feature_selection
from pipeline.modeling import run_development
from src.e_modeling.save_final_model import save_final_model
from src.e_modeling.save_best_model import save_best_model
from src.e_modeling.load_best_model_metadata import load_best_model_metadata
from pipeline.modeling import run_final_model 
from src.e_modeling.quality_gate import run_quality_gate

def main():
    """
    Main function to orchestrate pipeline steps: preprocessing, feature selection and modeling.
    """

    # ------------------------------------------------------------------------------------------
    # 1. Load, clean, and apply feature engineering and split the data
    # ------------------------------------------------------------------------------------------
    X_train_base, X_val_base, X_test, y_train, y_val, y_test = preprocessing(verbose=True)

    # ------------------------------------------------------------------------------------------
    # 2. Call the eda function with the DataFrame returned from preprocessing (optional)
    # ------------------------------------------------------------------------------------------
    # df = profile_data(df, "preprocessed")

    # ------------------------------------------------------------------------------------------
    # 3. For each selected model in config train, evaluate and save the best model
    # ------------------------------------------------------------------------------------------

    for model_name in MODELS_SELECTED:

        # Create copies of the training and validation sets to avoid modifying the original data
        X_train, X_val = X_train_base.copy(), X_val_base.copy()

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
        development_result = run_development(
            model_name,
            X_train,
            y_train,
            X_val,
            y_val,
            verbose=True,
        )

        # Save model if it is the best based on evaluation metrics
        save_best_model(
            model_name=model_name,
            fitted_model=development_result["model"],
            fitted_steps=development_result["pipeline"],
            results=development_result["results"],
            features=development_result["features"],
            model_params=development_result["hyperparameters"],
            selected_features=selected_features,
            threshold=development_result["threshold"],
            threshold_metrics=development_result["threshold_metrics"],
        )

    # Create copies of the training, validation and test sets to avoid modifying the original data
    X_train, X_val = X_train_base.copy(), X_val_base.copy()

    # ----------------------------------------------------------------
    # 4. Load the best model metadata to get the selected features for the final model
    # ---------------------------------------------------------------
    best_metadata = load_best_model_metadata()
    model_name = best_metadata["model"]
    model_params = best_metadata["hyperparameters"]
    selected_features = best_metadata["selected_features"]
    threshold = best_metadata["threshold"]

    # ----------------------------------------------------------------
    # 5. Feature Selection for Final model to be performed before calling run_final_model
    # ---------------------------------------------------------------

    X_train = X_train[selected_features]
    X_val = X_val[selected_features]
    X_test = X_test[selected_features]


    # ------------------------------------------------------------------------------------------
    # 6. Train the final model using the best hyperparameters and selected features
    # ------------------------------------------------------------------------------------------
    final_result = run_final_model(
        model_name=model_name,
        model_params=model_params,
        threshold=threshold,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        verbose=True,
    )

    # ------------------------------------------------------------------------------------------
    # 5. Evaluate the final model on the training, validation, and test datasets
    # ------------------------------------------------------------------------------------------
    save_final_model(
        model_name=final_result["model_name"],
        fitted_model=final_result["model"],
        fitted_steps=final_result["pipeline"],
        results=final_result["results"],
        features=final_result["features"],
        model_params=final_result["hyperparameters"],
        selected_features=selected_features,
        threshold=final_result["threshold"],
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
