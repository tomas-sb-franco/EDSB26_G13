
"""
MODEL TRAINING AND VALIDATION
=============================

Data split:
    Training:   70%
    Validation: 15%
    Test:       15% (reserved for final evaluation)

Feature sets:
    KEEP_ONLY       -> Features classified as KEEP
    KEEP_AND_MAYBE  -> KEEP + TRY WITH AND WITHOUT

Preprocessing:
    Logistic Regression and KNN:
        Outlier treatment, Yeo-Johnson, Encoding, Scaling

    Decision Tree, Random Forest and HistGradientBoosting:
        Encoding only

    Baseline:
        No feature preprocessing

Models are trained on the training set and evaluated
on the training and hold-out validation sets.
"""

from pathlib import Path
import sys
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    SPLIT_DATA_DIR,
    NUMERICAL_FEATURES_DIR,
    REPORTS_DIR,
    MODELS_SELECTED,
    MODEL_PREPROCESSING,
)

from src.c_features.outliers import fit_outliers, apply_outliers
from src.c_features.power_transformer import fit_skewness, apply_skewness
from src.c_features.encoding import fit_encoder, apply_encoder
from src.c_features.scaling import fit_scaler, apply_scaler
from src.e_models.models import train_model


def preprocess_model(x_train, x_validation, model_name):

    x_train = x_train.copy()
    x_validation = x_validation.copy()

    preprocessing = MODEL_PREPROCESSING[model_name]

    if preprocessing == "none":
        return x_train, x_validation

    if preprocessing == "full":

        bounds = fit_outliers(x_train)
        x_train = apply_outliers(x_train, bounds)
        x_validation = apply_outliers(x_validation, bounds)

        transformers = fit_skewness(x_train)
        x_train = apply_skewness(x_train, transformers, save=False)
        x_validation = apply_skewness(
            x_validation, transformers, save=False
        )

    encoder, encoded_cols = fit_encoder(x_train)

    if encoded_cols:
        x_train = apply_encoder(
            x_train, encoder, encoded_cols, save=False
        )
        x_validation = apply_encoder(
            x_validation, encoder, encoded_cols, save=False
        )

    if preprocessing == "full":

        scaler, scaled_cols = fit_scaler(x_train)

        x_train = apply_scaler(
            x_train, scaler, scaled_cols, save=False
        )
        x_validation = apply_scaler(
            x_validation, scaler, scaled_cols, save=False
        )

    remaining = x_train.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    if remaining:
        raise ValueError(f"Unencoded categorical columns: {remaining}")

    return x_train, x_validation


def modeling():

    # 1. Load training and validation datasets
    x_train = pd.read_csv(
        SPLIT_DATA_DIR / "Telco_customer_X_train.csv", sep=";"
    )
    y_train = pd.read_csv(
        SPLIT_DATA_DIR / "Telco_customer_y_train.csv", sep=";"
    ).squeeze("columns")

    x_validation = pd.read_csv(
        SPLIT_DATA_DIR / "Telco_customer_X_validation.csv", sep=";"
    )
    y_validation = pd.read_csv(
        SPLIT_DATA_DIR / "Telco_customer_y_validation.csv", sep=";"
    ).squeeze("columns")

    # 2. Load Feature Selection results
    fs_summary = pd.read_csv(
        NUMERICAL_FEATURES_DIR / "feature_selection_summary.csv",
        sep=";"
    )

    keep_vars = fs_summary.loc[
        fs_summary["What to do?"] == "KEEP", "Predictor"
    ].tolist()

    maybe_vars = fs_summary.loc[
        fs_summary["What to do?"] == "TRY WITH AND WITHOUT",
        "Predictor"
    ].tolist()

    # 3. Define feature sets
    feature_sets = {
        "KEEP_ONLY": keep_vars,
        "KEEP_AND_MAYBE": keep_vars + maybe_vars,
    }

    all_results = []

    # 4. Train and validate models
    for feature_set, features in feature_sets.items():

        print(f"\nFeature set: {feature_set}")
        print(f"Number of features: {len(features)}")

        for model_name in MODELS_SELECTED:

            print(f"Training: {model_name}")

            x_train_selected = x_train[features].copy()
            x_validation_selected = x_validation[features].copy()

            # Fit preprocessing on training data only
            x_train_processed, x_validation_processed = (
                preprocess_model(
                    x_train_selected,
                    x_validation_selected,
                    model_name
                )
            )

            # Train and evaluate
            fitted, results = train_model(
                model_name=model_name,
                x_train=x_train_processed,
                y_train=y_train,
                x_validation=x_validation_processed,
                y_validation=y_validation,
                feature_set=feature_set,
            )

            # Identify experiment in results
            results["feature_set"] = feature_set
            results["n_features"] = len(features)

            all_results.append(results)

    # 5. Combine results
    final_results = pd.concat(
        all_results, ignore_index=True
    )

    # 6. Save results
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    final_results.to_csv(
        REPORTS_DIR / "modeling_results.csv",
        sep=";",
        index=False
    )

    # 7. Compare validation results
    validation_results = final_results.loc[
        final_results["dataset"] == "validation"
    ].sort_values("roc_auc", ascending=False)

    print("\nModeling completed.")
    print("\nValidation results:")

    print(
        validation_results[
            ["model", "feature_set", "roc_auc",
             "pr_auc", "f1", "recall"]
        ].to_string(index=False)
    )


    # 8. Compare training and validation performance
    metrics_to_compare = [
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
        "log_loss",
        "brier",
        "matthews_corrcoef",
    ]

    comparison = final_results.pivot(
        index=["model", "feature_set"],
        columns="dataset",
        values=metrics_to_compare,
    )

    # Flatten column names
    comparison.columns = [
        f"{metric}_{dataset}"
        for metric, dataset in comparison.columns
    ]

    comparison = comparison.reset_index()

    # Calculate training-validation gaps
    for metric in metrics_to_compare:
        comparison[f"{metric}_gap"] = (
            comparison[f"{metric}_train"]
            - comparison[f"{metric}_validation"]
        )

    # Sort by validation ROC-AUC
    comparison = comparison.sort_values(
        "roc_auc_validation",
        ascending=False,
    )

    # Save comparison
    comparison.to_csv(
        REPORTS_DIR / "modeling_comparison.csv",
        sep=";",
        index=False,
    )

    # Display main metrics
    columns_to_display = [
        "model",
        "feature_set",
        "roc_auc_train",
        "roc_auc_validation",
        "roc_auc_gap",
        "f1_train",
        "f1_validation",
        "f1_gap",
        "pr_auc_train",
        "pr_auc_validation",
        "pr_auc_gap",
    ]

    print("\nTraining vs Validation Comparison:")

    print(
        comparison[columns_to_display]
        .round(3)
        .to_string(index=False)
    )


    return final_results


if __name__ == "__main__":
    modeling()
