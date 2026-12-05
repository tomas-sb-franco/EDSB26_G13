import pandas as pd

from src.e_modeling.model_pipeline import fit_model_pipeline, apply_model_pipeline
from src.e_modeling.train_model import fit_model, apply_model
from src.e_modeling.threshold import find_best_threshold
from src.e_modeling.evaluate_model import evaluate_model


def run_development(
    model_name: str,
    model_class: object,
    model_params: dict,
    model_pipeline: list,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    verbose: bool = False,
):
    """
    Run the development phase of the modeling process.

    Args:
        model_name (str): Name of the model.
        X_train (pd.DataFrame): Training features.
        y_train (pd.Series): Training target.
        X_val (pd.DataFrame): Validation features.
        y_val (pd.Series): Validation target.
        verbose (bool): Enable verbose logging.

    Returns:
        dict: A dictionary containing the fitted model, fitted steps, evaluation results, selected features, hyperparameters, best threshold, and threshold metrics.
    """

    # --------------------------------------------------
    # 1. Fit model pipeline on training data
    # --------------------------------------------------

    X_train_transformed, fitted_steps = fit_model_pipeline(
        X_train, model_pipeline, verbose=verbose
    )

    # --------------------------------------------------
    # 2. Apply the same transformations to validation data
    # --------------------------------------------------
    X_val_transformed = apply_model_pipeline(X_val, fitted_steps, verbose=verbose)

    # --------------------------------------------------
    # 3. Fit the model on the transformed training data
    # --------------------------------------------------
    fitted_model = fit_model(
        model_class, model_params, X_train_transformed, y_train, verbose=True
    )

    # Get train and validation probabilities
    y_train_proba = apply_model(X_train_transformed, fitted_model)
    y_val_proba = apply_model(X_val_transformed, fitted_model)

    # --------------------------------------------------
    # 4. Find the best threshold based on F1 score
    # --------------------------------------------------

    # Find the best threshold based on F1 score
    best_threshold, best_score, threshold_metrics = find_best_threshold(
        y_val,
        y_val_proba,
        verbose=verbose,
    )

    # --------------------------------------------------
    # 5. Evaluate model on training and validation data
    # --------------------------------------------------

    results = evaluate_model(
        model_name=model_name,
        fitted_model=fitted_model,
        datasets={
            "train": (X_train_transformed, y_train),
            "validation": (X_val_transformed, y_val),
        },
    )

    return {
        "model_name": model_name,
        "model": fitted_model,
        "pipeline": fitted_steps,
        "results": results,
        "hyperparameters": model_params,
        "threshold": best_threshold,
        "threshold_score": best_score,
        "threshold_metrics": threshold_metrics,
        "y_train": y_train,
        "y_train_proba": y_train_proba,
        "y_val": y_val,
        "y_val_proba": y_val_proba,
    }


def run_final_model(
    model_name: str,
    model_class: object,
    model_params: dict,
    model_pipeline: list,
    threshold: float,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    verbose=False,
):

    # --------------------------------------------------
    # 3. Combine train + validation
    # --------------------------------------------------

    X_final = pd.concat([X_train, X_val], axis=0)
    y_final = pd.concat([y_train, y_val], axis=0)

    # --------------------------------------------------
    # 4. Refit model pipeline on train + validation
    # --------------------------------------------------

    X_final_transformed, fitted_steps = fit_model_pipeline(
        X_final,
        model_pipeline,
        verbose=verbose,
    )

    X_test_transformed = apply_model_pipeline(
        X_test,
        fitted_steps,
        verbose=verbose,
    )

    # --------------------------------------------------
    # 5. Fit final model
    # --------------------------------------------------

    final_model = fit_model(
        model_class,
        model_params,
        X_final_transformed,
        y_final,
        verbose=verbose,
    )

    # Get final and test probabilities
    y_final_proba = apply_model(X_final_transformed, final_model)
    y_test_proba = apply_model(X_test_transformed, final_model)

    # --------------------------------------------------
    # 6. Final evaluation
    # --------------------------------------------------

    results = evaluate_model(
        model_name=model_name,
        fitted_model=final_model,
        threshold=threshold,
        datasets={
            "final_train": (X_final_transformed, y_final),
            "test": (X_test_transformed, y_test),
        },
    )

    return {
        "model_name": model_name,
        "model": final_model,
        "pipeline": fitted_steps,
        "results": results,
        "hyperparameters": model_params,
        "threshold": threshold,
        "y_final": y_final,
        "y_test": y_test,
        "y_final_proba": y_final_proba,
        "y_test_proba": y_test_proba,
        "X_test": X_test,
    }
