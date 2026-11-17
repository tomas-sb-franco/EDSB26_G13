from pathlib import Path
import sys
import pandas as pd
from datetime import datetime
import json

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    SPLIT_DATA_DIR,
    NUMERICAL_FEATURES_DIR,
    REPORTS_DIR,
    MODELS_SELECTED,
    MODEL_PREPROCESSING,
    MODEL_CONFIGS,
    MODEL_THRESHOLDS
)

from src.c_features.outliers import fit_outliers, apply_outliers
from src.c_features.power_transformer import fit_skewness, apply_skewness
from src.c_features.encoding import fit_encoder, apply_encoder
from src.c_features.scaling import fit_scaler, apply_scaler
from src.e_models.models import train_model
from deployment.preprocessing import ChurnPreprocessor
from deployment.export_model import export_model



"""
MODEL TRAINING, VALIDATION AND DEPLOYMENT
=========================================

This module trains, evaluates, compares and optionally exports
machine learning models for customer churn prediction.

The procedure compares different feature subsets and applies
model-specific preprocessing before training and validation.


1. DATA SPLIT
-------------
The dataset is divided into:

    Training:   70%
    Validation: 15%
    Test:       15% (reserved for final evaluation)

Models are fitted exclusively on the training dataset.

The validation dataset is used to assess predictive performance
and compare models and feature sets.

The test dataset is not loaded or used in this module.


2. FEATURE SETS
---------------
Three feature sets are evaluated:

    ALL_FEATURES:
        All available predictors, without feature selection.

    KEEP_ONLY:
        Features classified as KEEP by the feature
        selection procedure.

    KEEP_AND_MAYBE:
        Features classified as KEEP or
        TRY WITH AND WITHOUT.

Feature selection results are loaded from
feature_selection_summary.csv.

Each selected model is trained and evaluated separately
for each of the three feature sets.    


3. MODEL-SPECIFIC PREPROCESSING
------------------------------
Preprocessing depends on MODEL_PREPROCESSING in src.config.

Three preprocessing modes are supported:

    FULL:
        - Outlier treatment using IQR-based bounds
        - Power transformation using Yeo-Johnson
        - Categorical encoding
        - Feature scaling

    ENCODING:
        - Categorical encoding only

    NONE:
        - No preprocessing


Preprocessing is fitted exclusively on training data.

The fitted transformations are then applied to validation
data, preventing information leakage from validation into
the preprocessing procedure.

The ChurnPreprocessor class stores the fitted preprocessing
objects and ensures that the same transformations can be
reused during inference and deployment.


4. MODEL TRAINING AND VALIDATION
--------------------------------
For each combination of model and feature set:

    1. Select the corresponding predictors.
    2. Fit the model-specific preprocessing on training data.
    3. Transform training and validation data.
    4. Train the model using the training dataset.
    5. Evaluate performance on training and validation data.
    6. Store the resulting metrics.

Models and their hyperparameters are defined in src.config.

Classification thresholds are defined individually for each
model in MODEL_THRESHOLDS (src.config). They can be optimized
in the model_evaluation pipeline.


5. PERFORMANCE EVALUATION
-------------------------
The following metrics are compared:

    - Accuracy
    - Balanced Accuracy
    - Precision
    - Recall
    - F1-score
    - ROC-AUC
    - PR-AUC
    - Log Loss
    - Brier Score
    - Matthews Correlation Coefficient

The evaluation results are saved to:

    reports/modeling_results.csv

Validation results are ranked by ROC-AUC.

6. MODEL EXPORT FOR DEPLOYMENT
------------------------------
Model export is controlled by:

    EXPORT_FOR_DEPLOYMENT
    DEPLOYMENT_FEATURE_SET

When EXPORT_FOR_DEPLOYMENT is True, trained models are
exported only for the specified feature set.

For each exported model, the procedure provides:

    - The fitted machine learning model
    - The fitted ChurnPreprocessor
    - The original input feature names
    - A complete training observation as a reference profile
    - The model-specific classification threshold

The export_model function saves the deployment artifacts
required by the inference application.

These artifacts allow the Gradio application to receive
customer information, apply the same preprocessing used
during training, and generate churn predictions.

7. OUTPUTS
----------
The main outputs are:

    modeling_results.csv:
        Training and validation metrics for all experiments.

    modeling_comparison.csv:
        Training-validation metric comparisons and gaps.

    modeling_history.csv:
        Historical record of modeling executions.

    Deployment artifacts:
        Exported models, fitted preprocessing objects
        and associated metadata for Gradio inference.

"""



# ==========================================================
# DEPLOYMENT CONFIGURATION
# ==========================================================

# pensar em colcoar isto no config

EXPORT_FOR_DEPLOYMENT = True
DEPLOYMENT_FEATURE_SET = "KEEP_AND_MAYBE"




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


    # timestamp

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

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
        "ALL_FEATURES": x_train.columns.tolist(),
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
            fitted_preprocessor = ChurnPreprocessor(model_name)

            x_train_processed = fitted_preprocessor.fit_transform(
                x_train_selected
            )

            x_validation_processed = fitted_preprocessor.transform(
                x_validation_selected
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


            # ==========================================================
            # EXPORT MODEL FOR GRADIO / HUGGING FACE
            # ==========================================================

            if EXPORT_FOR_DEPLOYMENT and feature_set == DEPLOYMENT_FEATURE_SET:

                # Select one complete training customer as reference
                eligible = x_train_selected.dropna()

                if eligible.empty:
                    raise ValueError(
                        "Cannot export reference profile: "
                        "no complete training rows available."
                    )

                reference_customer = eligible.iloc[0]

                # Export trained model and fitted preprocessing
               
              
                metadata_path = export_model(
                    model_name=model_name,
                    fitted_model=fitted[model_name],
                    fitted_preprocessor=fitted_preprocessor,
                    raw_feature_columns=features,
                    reference_customer=reference_customer,
                    threshold=MODEL_THRESHOLDS.get(model_name, 0.5),
                )

                print(f"Exported for Gradio: {metadata_path}")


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

    final_results = pd.concat(all_results, ignore_index=True)

    
    # ==========================================================
    # 9 MODELING HISTORY - ACCUMULATE RESULTS FROM ALL RUNS
    # ==========================================================

    history = final_results.copy()

    # Identify execution
    history.insert(0, "run_id", run_id)
    history.insert(1, "run_timestamp", run_timestamp)

    # Store model configuration and feature information
    history["features"] = history["feature_set"].map(
        lambda feature_set: json.dumps(
            feature_sets[feature_set],
            ensure_ascii=False
        )
    )

    history["hyperparameters"] = history["model"].map(
        lambda model_name: json.dumps(
            MODEL_CONFIGS[model_name]["params"],
            ensure_ascii=False,
            default=str
        )
    )

    history["threshold"] = history["model"].map(
        lambda model_name: MODEL_THRESHOLDS.get(model_name, 0.5)
    )

    # Save historical results without overwriting previous runs
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    history_path = REPORTS_DIR / "modeling_history.csv"

    history.to_csv(
        history_path,
        sep=";",
        index=False,
        mode="a",
        header=not history_path.exists(),
        encoding="utf-8-sig"
    )

    return final_results


if __name__ == "__main__":
    modeling()
