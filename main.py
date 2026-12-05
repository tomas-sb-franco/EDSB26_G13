from pipeline.preprocessing import preprocessing

from src.b_eda.profiling_data import profile_data
from src.z_config.models import MODELS_SELECTED, MODEL_CONFIGS
from pipeline.feature_selection import apply_feature_selection
from pipeline.modeling import run_development
from src.e_modeling.save_final_model import save_final_model
from src.e_modeling.save_best_model import save_best_model
from src.e_modeling.load_best_model_metadata import load_best_model_metadata
from pipeline.modeling import run_final_model
from src.h_shap.save_shap_data import save_shap_data
from src.h_shap.explain_model import run_shap_analysis
from src.g_analytics.run_analytics import run_analytics
from src.e_modeling.quality_gate import run_quality_gate


def main():
    """
    Main function to orchestrate pipeline steps:
        1. Load, clean, and apply feature engineering and split the data
        2. Call the eda function with the DataFrame returned from preprocessing (optional)
        3. For each selected model: train, evaluate and save the best model (train -> val)
        4. Load the best model metadata
        5. Feature Selection for Final Model run (train + val -> test)
        6. Train the final model using the best hyperparameters
        7. Save the final model and its artifacts
        8. SHAP: Save data required for model explainability
        9. Run the quality gate to evaluate the final model against predefined quality requirements
        10. Run Analytics and generate reports (optional)
    """

    # ------------------------------------------------------------------------------------------
    # 1. Load, clean, and apply feature engineering and split the data
    # ------------------------------------------------------------------------------------------
    X_train_base, X_val_base, X_test, y_train, y_val, y_test = preprocessing(
        verbose=True
    )

    # ------------------------------------------------------------------------------------------
    # 2. Call the eda function with the DataFrame returned from preprocessing (optional)
    # ------------------------------------------------------------------------------------------
    # df = profile_data(df, "preprocessed")

    # ------------------------------------------------------------------------------------------
    # 3. For each selected model: train, evaluate and save the best model (train -> val)
    # ------------------------------------------------------------------------------------------

    for model_name in MODELS_SELECTED:

        # Create copies of the training and validation sets to avoid modifying the original data
        X_train, X_val = X_train_base.copy(), X_val_base.copy()

        model_config = MODEL_CONFIGS.get(model_name, {})
        if not model_config:
            raise ValueError(
                f"Model configuration for '{model_name}' not found in MODEL_CONFIGS."
            )

        # Get the model class and hyperparameters
        model_class = model_config["class"]
        model_params = model_config["params"]
        model_pipeline = model_config["pipeline"]

        # if not model_pipeline or not model_params or not model_class:
        #     raise ValueError(
        #         f"Incomplete model configuration for '{model_name}'. Ensure 'class', 'params', and 'pipeline' are defined."
        #     )

        print(f"\n\n{'='*20} Processing model: {model_name} {'='*20}\n")

        # Apply model-specific feature selection
        X_train, selected_features = apply_feature_selection(
            X_train, model_name=model_name, verbose=True
        )
        X_val = X_val[selected_features]

        # Fit model pipeline, train model, evaluate and save (train + validation)
        development_result = run_development(
            model_name=model_name,
            model_class=model_class,
            model_params=model_params,
            model_pipeline=model_pipeline,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            verbose=True,
        )

        # Save model if it is the best based on evaluation metrics
        save_best_model(
            model_name=development_result["model_name"],
            fitted_model=development_result["model"],
            fitted_steps=development_result["pipeline"],
            results=development_result["results"],
            model_params=development_result["hyperparameters"],
            selected_features=selected_features,
            threshold=development_result["threshold"],
            threshold_metrics=development_result["threshold_metrics"],
            y_train=development_result["y_train"],
            y_val=development_result["y_val"],
            y_train_proba=development_result["y_train_proba"],
            y_val_proba=development_result["y_val_proba"],
        )

    # Create copies of the training, validation and test sets to avoid modifying the original data
    X_train, X_val = X_train_base.copy(), X_val_base.copy()

    # ----------------------------------------------------------------
    # 4. Load the best model metadata
    # ---------------------------------------------------------------
    best_metadata = load_best_model_metadata()

    final_model_name = best_metadata["model_name"]
    final_model_params = best_metadata["hyperparameters"]
    final_selected_features = best_metadata["selected_features"]
    final_threshold = best_metadata["threshold"]

    final_model_config = MODEL_CONFIGS[final_model_name]
    final_model_class = final_model_config["class"]
    final_model_pipeline = final_model_config["pipeline"]

    # ----------------------------------------------------------------
    # 5. Apply features selected for Final Model run (train + val -> test)
    # ---------------------------------------------------------------

    X_train = X_train[final_selected_features]
    X_val = X_val[final_selected_features]
    X_test = X_test[final_selected_features]

    # ------------------------------------------------------------------------------------------
    # 6. Train the final model using the best hyperparameters
    # ------------------------------------------------------------------------------------------
    final_result = run_final_model(
        model_name=final_model_name,
        model_class=final_model_class,
        model_params=final_model_params,
        model_pipeline=final_model_pipeline,
        threshold=final_threshold,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        verbose=True,
    )

    # ------------------------------------------------------------------------------------------
    # 7. Save the final model and its artifacts
    # ------------------------------------------------------------------------------------------
    save_final_model(
        model_name=final_result["model_name"],
        fitted_model=final_result["model"],
        fitted_steps=final_result["pipeline"],
        results=final_result["results"],
        model_params=final_result["hyperparameters"],
        selected_features=final_selected_features,
        threshold=final_result["threshold"],
        y_final=final_result["y_final"],
        y_test=final_result["y_test"],
        y_final_proba=final_result["y_final_proba"],
        y_test_proba=final_result["y_test_proba"],
        X_test=final_result["X_test"],
    )

    # ----------------------------------------------------------------
    # 8. SHAP
    # ----------------------------------------------------------------

    # Save data required for model explainability
    save_shap_data(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        selected_features=final_selected_features,
    )

    # Run SHAP analysis
    run_shap_analysis(verbose=True)

    # ------------------------------------------------------------------------------------------
    # 9. Run the quality gate to evaluate the final model against predefined quality requirements
    # ------------------------------------------------------------------------------------------
    quality_gate_passed = run_quality_gate(y_test)

    if not quality_gate_passed:
        raise SystemExit(
            "Final model did not meet the quality gate requirements. Please review the model performance."
        )

    # ------------------------------------------------------------------------------------------
    # 10. Run Analytics and generate reports (optional)
    # ------------------------------------------------------------------------------------------
    # run_analytics()

    # Next improvements:
    #   Plots: ROC/AUC, PR Curve, Confusion Matrix, Metrics, Feature Importance, ...
    #   Hyperparameter tuning: Grid Search, Random Search, Bayesian Optimization, ...
    #   Model explainability: SHAP, LIME, ...


if __name__ == "__main__":
    main()
