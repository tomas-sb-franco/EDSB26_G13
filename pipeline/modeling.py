import json
import pandas as pd


from src.z_config.dir import BEST_MODEL_ARTIFACTS_DIR
from src.z_config.models import MODEL_CONFIGS
from src.e_modeling.model_pipeline import fit_model_pipeline, apply_model_pipeline
from src.e_modeling.train_model import fit_model, apply_model
from src.e_modeling.threshold import find_best_threshold
from src.e_modeling.evaluate_model import evaluate_model
from src.e_modeling.save_best_model import save_best_model
from src.e_modeling.save_final_model import save_final_model


def run_development(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    selected_features: list = None,
    verbose: bool = False,
):
    """
    Run the development phase of the modeling process.

    Args:
        model_name (str): The name of the model to be developed.
        model_params (dict): The parameters for the model.
        X_train (pd.DataFrame): The training features.
        y_train (pd.Series): The training target variable.
        X_val (pd.DataFrame): The validation features.
        y_val (pd.Series): The validation target variable.

    Returns:
        fitted_model (object): The fitted model.
        train_metrics (pd.DataFrame): Evaluation metrics for the training dataset.
        val_metrics (pd.DataFrame): Evaluation metrics for the validation dataset.

    """

    # Retrieve model configuration
    model_config = MODEL_CONFIGS[model_name]
    model_params = model_config.get("params", {})

    features = X_train.columns.tolist()

    # 1. Fit transformations using training data only
    X_train_transformed, fitted_steps = fit_model_pipeline(
        X_train, model_name, verbose=verbose
    )

    # 2. Apply the same transformations to validation data
    X_val_transformed = apply_model_pipeline(X_val, fitted_steps, verbose=verbose)

    # 3. Fit model
    fitted_model = fit_model(model_name, X_train_transformed, y_train, verbose=True)

    # --------------------------------------------------
    # New_Step: Find the best threshold using validation data
    # --------------------------------------------------

    # Get validation probabilities
    y_val_proba = apply_model(X_val_transformed, fitted_model)

    # Find the best threshold based on F1 score
    best_threshold, best_score, threshold_metrics = find_best_threshold(
        y_val,
        y_val_proba,
        verbose=verbose,
    )
    # --------------------------------------------------

    # 4. Evaluate training data
    train_metrics = evaluate_model(
        model_name, fitted_model, X_train_transformed, y_train, "train"
    )

    # 5. Evaluate validation data
    val_metrics = evaluate_model(
        model_name, fitted_model, X_val_transformed, y_val, "validation"
    )

    results = pd.concat(
        [train_metrics, val_metrics],
        ignore_index=True,
    )

    # Save model if it is the best based on evaluation metrics
    save_best_model(
        model_name,
        fitted_model,
        fitted_steps,
        results,
        features,
        model_params,
        selected_features,
        best_threshold,
        threshold_metrics,
    )

    return fitted_model, fitted_steps, train_metrics, val_metrics


def run_final_model(
    model_name,
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    selected_features=None,
    verbose=False,
):

    # --------------------------------------------------
    # 1. Retrieve global-best metadata
    # --------------------------------------------------

    metadata_path = BEST_MODEL_ARTIFACTS_DIR / "metadata.json"

    with open(metadata_path, "r", encoding="utf-8") as f:
        best_metadata = json.load(f)

    model_name = best_metadata["model"]
    model_params = best_metadata["hyperparameters"]
    selected_features = best_metadata["selected_features"]
    threshold = best_metadata["threshold"]

    if verbose:
        print(f"\nSelected final model: {model_name}")
        print(f"Selected features: {len(selected_features)}")

    # --------------------------------------------------
    # 2. Apply selected features
    # --------------------------------------------------

    X_train_selected = X_train[selected_features]
    X_val_selected = X_val[selected_features]
    X_test_selected = X_test[selected_features]

    # --------------------------------------------------
    # 3. Combine train + validation
    # --------------------------------------------------

    X_final = pd.concat([X_train_selected, X_val_selected], axis=0)
    y_final = pd.concat([y_train, y_val], axis=0)

    features = X_final.columns.tolist()

    # --------------------------------------------------
    # 4. Refit model pipeline on train + validation
    # --------------------------------------------------

    X_final_transformed, fitted_steps = fit_model_pipeline(
        X_final,
        model_name,
        verbose=verbose,
    )

    X_test_transformed = apply_model_pipeline(
        X_test_selected,
        fitted_steps,
        verbose=verbose,
    )

    # --------------------------------------------------
    # 5. Fit final model
    # --------------------------------------------------

    final_model = fit_model(
        model_name,
        X_final_transformed,
        y_final,
        model_params=model_params,
        verbose=verbose,
    )

    # --------------------------------------------------
    # 6. Evaluate final training data
    # --------------------------------------------------

    train_metrics = evaluate_model(
        model_name,
        final_model,
        X_final_transformed,
        y_final,
        "final_train",
        threshold=threshold,
    )

    # --------------------------------------------------
    # 7. Evaluate untouched test data
    # --------------------------------------------------

    test_metrics = evaluate_model(
        model_name,
        final_model,
        X_test_transformed,
        y_test,
        "test",
        threshold=threshold,
    )

    results = pd.concat(
        [train_metrics, test_metrics],
        ignore_index=True,
    )

    # --------------------------------------------------
    # 8. Save final model
    # --------------------------------------------------

    save_final_model(
        model_name=model_name,
        fitted_model=final_model,
        fitted_steps=fitted_steps,
        results=results,
        features=features,
        model_params=model_params,
        selected_features=selected_features,
        threshold=threshold,
    )

    return final_model
