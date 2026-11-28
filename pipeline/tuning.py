

"""
HYPERPARAMETER TUNING
=====================

This module performs hyperparameter optimization for customer
churn prediction models using RandomizedSearchCV.

The objective is to identify model configurations that provide
good predictive performance and generalize well to unseen data.


1. DATA SPLIT
-------------
The dataset is divided into:

    Training:   70%
    Validation: 15%
    Test:       15%

Each hyperparameter configuration is fitted on the training dataset (70%)
and evaluated on the validation dataset (15%).

Test dataset is not loaded or used in
this module.


2. FEATURE SETS
---------------
Three feature sets are evaluated:

    ALL_FEATURES:
        All available predictors.

    KEEP_ONLY:
        Features classified as KEEP during feature selection.

    KEEP_AND_MAYBE:
        Features classified as KEEP or TRY WITH AND WITHOUT.

Feature selection results are loaded from:

    data/c_numerical_features/feature_selection_summary.csv

Each model is tuned separately for each feature set.


3. MODELS AND HYPERPARAMETER SEARCH SPACES
-----------------------------------------
The models selected for tuning are defined in:

    MODELS_TO_TUNE (src.config)

Model classes and default hyperparameters are
obtained from:

    MODEL_CONFIGS (src.config)

The hyperparameter search spaces are defined in:

    MODEL_PARAM_GRIDS (src.config)

Each model is initialized using its configured parameters.
RandomizedSearchCV then overrides the hyperparameters
included in the search space.


4. MODEL-SPECIFIC PREPROCESSING
------------------------------
Preprocessing is determined by:

MODEL_PREPROCESSING (src.config)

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

5. HOLD-OUT VALIDATION
----------------------
Hyperparameter tuning uses a hold-out validation
approach implemented through PredefinedSplit.

Each hyperparameter configuration is trained on the
training dataset (70%) and evaluated on the
validation dataset (15%).

No k-fold cross-validation is performed.

RandomizedSearchCV uses refit=False to prevent
automatic retraining on the combined training and
validation datasets after hyperparameter selection.


6. RANDOMIZED HYPERPARAMETER SEARCH
-----------------------------------
Hyperparameter optimization uses RandomizedSearchCV.

The number of sampled configurations is controlled by:

    n_iter (default: 60)


7. OPTIMIZATION METRICS
-----------------------
Two scoring metrics are evaluated:

    ROC-AUC:
        Measures the ability of the model to distinguish
        between churn and non-churn customers across
        classification thresholds.

    F1-score:
        Harmonic mean of precision and recall, calculated
        using the estimator's default prediction rule
        (typically a classification threshold of 0.5).

For each model and feature set, the procedure identifies:

    - The configuration with the highest validation ROC-AUC.
    - The configuration with the highest validation F1-score.

These configurations may have different hyperparameters.

Model-specific classification thresholds defined in
MODEL_THRESHOLDS (src.config) are not used during
hyperparameter tuning.


8. TUNING RESULTS
-----------------
For each tested hyperparameter configuration, the
following information is collected:

    - Model name
    - Feature set
    - Number of selected features
    - Hyperparameter values
    - Training ROC-AUC
    - Validation ROC-AUC
    - Validation ROC-AUC ranking
    - Train-validation ROC-AUC gap
    - Training F1-score
    - Validation F1-score
    - Validation F1-score ranking
    - Train-validation F1-score gap

Performance gaps are calculated as:

    Gap = Training score - Validation score

These gaps help identify potential overfitting during
hyperparameter optimization.

All tested configurations are saved to:

    reports/tuning_holdout/tuning_all_holdout_results.csv


9. BEST HYPERPARAMETER CONFIGURATIONS
------------------------------------
For each model, feature set and optimization metric,
the procedure stores:

    - Model name
    - Feature set
    - Number of selected features
    - Optimization metric (ROC-AUC or F1)
    - Training ROC-AUC
    - Validation ROC-AUC
    - Train-validation ROC-AUC gap
    - Training F1-score
    - Validation F1-score
    - Train-validation F1-score gap
    - Best hyperparameters

The summary is saved to:

    reports/tuning_holdout/tuning_best_results.csv

Each best configuration is also exported to an
individual JSON file saved to:

    reports/tuning/

    
10. RELATIONSHIP WITH MODEL TRAINING
------------------------------------
This module identifies suitable hyperparameter
configurations but does not update MODEL_CONFIGS
automatically.

Selected hyperparameters must be incorporated into
the model configuration before running the
modeling pipeline.


11. IMPORTANT METHODOLOGICAL CONSIDERATIONS

This module does not:

    - Evaluate models on the test dataset.
    - Automatically update MODEL_CONFIGS.
    - Export trained models for deployment.
"""

from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV, ParameterGrid, PredefinedSplit

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    SPLIT_DATA_DIR,
    NUMERICAL_FEATURES_DIR,
    REPORTS_DIR,
    MODEL_PREPROCESSING,
    MODEL_CONFIGS,
    MODEL_PARAM_GRIDS,
    MODELS_TO_TUNE,
    RANDOM_SEED,
)

from src.c_features.outliers import fit_outliers, apply_outliers
from src.c_features.power_transformer import fit_skewness, apply_skewness
from src.c_features.encoding import fit_encoder, apply_encoder
from src.c_features.scaling import fit_scaler, apply_scaler


class ModelPreprocessor(BaseEstimator, TransformerMixin):
    """
    Apply preprocessing inside each cross-validation fold.

    full:
        Outlier treatment + Yeo-Johnson + Encoding + Scaling

    encoding:
        Encoding only

    none:
        No preprocessing
    """

    def __init__(self, preprocessing="encoding"):
        self.preprocessing = preprocessing

    def fit(self, X, y=None):

        x = X.copy()

        if self.preprocessing == "none":
            return self

        if self.preprocessing == "full":

            self.bounds_ = fit_outliers(x)
            x = apply_outliers(x, self.bounds_)

            self.transformers_ = fit_skewness(x)
            x = apply_skewness(
                x, self.transformers_, save=False
            )

        self.encoder_, self.encoded_cols_ = fit_encoder(x)

        if self.encoded_cols_:
            x = apply_encoder(
                x, self.encoder_, self.encoded_cols_,
                save=False
            )

        if self.preprocessing == "full":
            self.scaler_, self.scaled_cols_ = fit_scaler(x)

        return self

    def transform(self, X):

        x = X.copy()

        if self.preprocessing == "none":
            return x

        if self.preprocessing == "full":

            x = apply_outliers(x, self.bounds_)

            x = apply_skewness(
                x, self.transformers_, save=False
            )

        if self.encoded_cols_:
            x = apply_encoder(
                x, self.encoder_, self.encoded_cols_,
                save=False
            )

        if self.preprocessing == "full":
            x = apply_scaler(
                x, self.scaler_, self.scaled_cols_,
                save=False
            )

        remaining = x.select_dtypes(
            include=["object", "category", "string"]
        ).columns.tolist()

        if remaining:
            raise ValueError(
                f"Unencoded categorical columns: {remaining}"
            )

        return x


def tuning(n_iter=60):
    """
    Tune model hyperparameters using hold-out validation.

    Training dataset:   70%
    Validation dataset: 15%
    Test dataset:       15% (not used)

    Each hyperparameter configuration is fitted on the
    training dataset and evaluated on the validation dataset.

    Returns
    -------
    pd.DataFrame
        Best hold-out validation results for each model,
        feature set and optimization metric.
    """

    # 1. Load training and validation data
    x_train = pd.read_csv(
        SPLIT_DATA_DIR / "Telco_customer_x_train.csv",
        sep=";"
    )

    y_train = pd.read_csv(
        SPLIT_DATA_DIR / "Telco_customer_y_train.csv",
        sep=";"
    ).squeeze("columns")

    x_validation = pd.read_csv(
        SPLIT_DATA_DIR / "Telco_customer_X_validation.csv",
        sep=";"
    )

    y_validation = pd.read_csv(
        SPLIT_DATA_DIR / "Telco_customer_y_validation.csv",
        sep=";"
    ).squeeze("columns")

    # 2. Define hold-out validation split
    test_fold = np.concatenate([
        np.full(len(x_train), -1, dtype=int),
        np.zeros(len(x_validation), dtype=int),
    ])

    holdout_split = PredefinedSplit(test_fold=test_fold)

    y = pd.concat(
        [y_train, y_validation],
        ignore_index=True
    )

    # 3. Load feature selection results
    fs_summary = pd.read_csv(
        NUMERICAL_FEATURES_DIR / "feature_selection_summary.csv",
        sep=";"
    )

    keep_vars = fs_summary.loc[
        fs_summary["What to do?"] == "KEEP",
        "Predictor"
    ].tolist()

    maybe_vars = fs_summary.loc[
        fs_summary["What to do?"] == "TRY WITH AND WITHOUT",
        "Predictor"
    ].tolist()

    feature_sets = {
        "ALL_FEATURES": x_train.columns.tolist(),
        "KEEP_ONLY": keep_vars,
        "KEEP_AND_MAYBE": keep_vars + maybe_vars,
    }

    # 4. Define scoring metrics
    scoring = {
        "roc_auc": "roc_auc",
        "f1": "f1",
    }

    # 5. Output directory
    tuning_dir = REPORTS_DIR / "tuning_holdout"
    tuning_dir.mkdir(parents=True, exist_ok=True)

    all_results = []
    all_holdout_results = []

    # 6. Iterate over feature sets
    for feature_set, features in feature_sets.items():

        print(f"\nFeature set: {feature_set}")
        print(f"Number of features: {len(features)}")

        X = pd.concat(
            [
                x_train[features],
                x_validation[features],
            ],
            ignore_index=True
        )

        # 7. Iterate over models
        for model_name in MODELS_TO_TUNE:

            if model_name not in MODEL_PARAM_GRIDS:
                continue

            print(f"\nTuning: {model_name}")

            model_config = MODEL_CONFIGS[model_name]

            model_params = model_config["params"].copy()

            # Avoid nested parallelism for Random Forest
            if model_name == "Random Forest":
                model_params["n_jobs"] = 1

            model = model_config["class"](**model_params)

            pipeline = Pipeline([
                (
                    "preprocessing",
                    ModelPreprocessor(
                        preprocessing=MODEL_PREPROCESSING[model_name]
                    )
                ),
                ("model", model),
            ])

            # 8. Hyperparameter search space
            search_space = MODEL_PARAM_GRIDS[model_name]

            if isinstance(search_space, list):
                param_grid = [
                    {
                        f"model__{param}": values
                        for param, values in grid.items()
                    }
                    for grid in search_space
                ]
            else:
                param_grid = {
                    f"model__{param}": values
                    for param, values in search_space.items()
                }

            total_combinations = len(
                ParameterGrid(param_grid)
            )

            # 9. Randomized Search with hold-out validation
            search = RandomizedSearchCV(
                estimator=pipeline,
                param_distributions=param_grid,
                n_iter=min(n_iter, total_combinations),
                scoring=scoring,
                refit=False,
                cv=holdout_split,
                random_state=RANDOM_SEED,
                n_jobs=-1,
                error_score="raise",
                return_train_score=True,
            )

            search.fit(X, y)

            # 10. All hold-out results
            holdout_results = pd.DataFrame(
                search.cv_results_
            )

            result_columns = [
                "params",
                "mean_train_roc_auc",
                "mean_test_roc_auc",
                "rank_test_roc_auc",
                "mean_train_f1",
                "mean_test_f1",
                "rank_test_f1",
            ]

            holdout_summary = holdout_results[
                result_columns
            ].copy()

            holdout_summary = holdout_summary.rename(
                columns={
                    "mean_train_roc_auc": "train_roc_auc",
                    "mean_test_roc_auc": "validation_roc_auc",
                    "rank_test_roc_auc": "rank_validation_roc_auc",
                    "mean_train_f1": "train_f1",
                    "mean_test_f1": "validation_f1",
                    "rank_test_f1": "rank_validation_f1",
                }
            )

            # Calculate train-validation performance gaps
            holdout_summary["roc_auc_gap"] = (
                holdout_summary["train_roc_auc"]
                - holdout_summary["validation_roc_auc"]
            )

            holdout_summary["f1_gap"] = (
                holdout_summary["train_f1"]
                - holdout_summary["validation_f1"]
            )

            holdout_summary.insert(0, "model", model_name)
            holdout_summary.insert(1, "feature_set", feature_set)
            holdout_summary.insert(2, "n_features", len(features))

            all_holdout_results.append(holdout_summary)

            # 11. Best configuration for each metric
            for metric in scoring:

                best_index = holdout_summary[
                    f"validation_{metric}"
                ].idxmax()

                best_row = holdout_summary.loc[best_index]

                best_params = {
                    key.replace("model__", ""): value
                    for key, value in best_row["params"].items()
                }

                result = {
                    "model": model_name,
                    "feature_set": feature_set,
                    "n_features": len(features),
                    "optimized_for": metric,

                    "train_roc_auc": float(
                        best_row["train_roc_auc"]
                    ),

                    "validation_roc_auc": float(
                        best_row["validation_roc_auc"]
                    ),

                    "roc_auc_gap": float(
                        best_row["roc_auc_gap"]
                    ),

                    "train_f1": float(
                        best_row["train_f1"]
                    ),

                    "validation_f1": float(
                        best_row["validation_f1"]
                    ),

                    "f1_gap": float(
                        best_row["f1_gap"]
                    ),

                    "best_params": best_params,
                }

                all_results.append(result)

                print(
                    f"Best validation {metric}: "
                    f"{best_row[f'validation_{metric}']:.4f}"
                )

                print(
                    f"Training {metric}: "
                    f"{best_row[f'train_{metric}']:.4f}"
                )

                print(
                    f"Train-validation gap: "
                    f"{best_row[f'{metric}_gap']:.4f}"
                )

                print(f"Parameters: {best_params}")

                # 12. Save best parameters to JSON
                model_id = (
                    model_name.lower()
                    .replace(" ", "_")
                    .replace("-", "_")
                )

                json_path = tuning_dir / (
                    f"{model_id}_{feature_set}_{metric}.json"
                )

                json_data = {
                    **result,
                    "features": features,
                    "validation_method": "hold-out",
                    "training_size": len(x_train),
                    "validation_size": len(x_validation),
                    "n_iter": search.n_iter,
                }

                with open(
                    json_path, "w", encoding="utf-8"
                ) as f:
                    json.dump(
                        json_data,
                        f,
                        indent=4,
                        ensure_ascii=False,
                        default=str,
                    )

    # 13. Save summary of best results
    final_results = pd.DataFrame(all_results)

    final_results.to_csv(
        tuning_dir / "tuning_best_results.csv",
        sep=";",
        index=False,
    )

    # 14. Save every tested combination
    full_holdout_results = pd.concat(
        all_holdout_results,
        ignore_index=True,
    )

    full_holdout_results.to_csv(
        tuning_dir / "tuning_all_holdout_results.csv",
        sep=";",
        index=False,
    )

    # 15. Display results
    print("\nHyperparameter tuning completed.")

    print("\nBest configurations by optimization metric:")

    print(
        final_results[
            [
                "model",
                "feature_set",
                "optimized_for",
                "train_roc_auc",
                "validation_roc_auc",
                "roc_auc_gap",
                "train_f1",
                "validation_f1",
                "f1_gap",
            ]
        ].round(4).to_string(index=False)
    )

    return final_results


if __name__ == "__main__":
    tuning()

