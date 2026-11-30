from pathlib import Path
import sys
import json
import pandas as pd
from typing import Literal
from sklearn.model_selection import StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.z_config.dir import SPLIT_DATA_DIR, FEATURE_SELECTION_ARTIFACTS_DIR
from src.z_config.feature_selection import (
    SKF_N_SPLITS,
    SKF_SHUFFLE,
    categorical_features,
    binary_features,
    RANDOM_SEED,
    LR_L1_C,
    LR_L1_MAX_ITER,
    LR_L1_THRESHOLD,
    RFE_N_FEATURES,
    RFE_MAX_ITER,
    LASSO_THRESHOLD,
    CORR_THRESHOLD,
)
from src.z_config.transformers import (
    IQR_FACTOR,
    CARDINALITY_THRESHOLD,
    ZERO_RATIO_THRESHOLD,
    SKEW_THRESHOLD,
    SCALER_TYPE,
)

# Feature Selection functions
from src.d_feat_select.a_categorical_features import select_best_cat_features
from src.d_feat_select.b_correlation import (
    redundant_features,
    select_best_features_dt_corr,
)
from src.d_feat_select.c_numerical_features import (
    select_features_rfe,
    select_features_lasso,
    select_features_dt,
    select_features_logistic_l1,
)

# Feature Selection final selection matrix
from src.d_feat_select.d_final_selection import final_selection_matrix

# Feature transformation functions
from src.c_transformers.outliers import fit_outliers, apply_outliers
from src.c_transformers.power_transformer import fit_skewness, apply_skewness
from src.c_transformers.scaling import fit_scaling, apply_scaling


def fit_feature_selection(X, y) -> tuple[pd.DataFrame, list[str], list[str], list[str]]:
    """
    Performs feature selection on the provided dataset using a combination of statistical tests and machine learning models.

    Args:
        X (pd.DataFrame): The input features dataset.
        y (pd.Series): The target variable.
    Returns:
        tuple: A tuple containing:
            - final_matrix (pd.DataFrame): The final feature selection matrix.
            - keep_vars (list[str]): List of features to keep.
            - maybe_vars (list[str]): List of features to consider keeping.
            - drop_vars (list[str]): List of features to drop.
    """

    X = X.copy()
    y = y.copy()

    skf = StratifiedKFold(
        n_splits=SKF_N_SPLITS,
        random_state=RANDOM_SEED,
        shuffle=SKF_SHUFFLE,
    )

    n_splits = skf.get_n_splits(X, y)
    min_votes = n_splits // 2 + 1

    notes = {}

    #########################################
    # STEP 1 - CATEGORICAL FEATURES
    #########################################

    chi_summary = select_best_cat_features(X, y, skf)

    chi_square_counts = dict(
        zip(chi_summary["Predictor"], chi_summary["Chi-Square number of YES"])
    )

    #########################################
    # STEP 2 - SPEARMAN CORRELATION
    #########################################

    correlated_groups, correlation_table = redundant_features(
        X, y, skf, threshold=CORR_THRESHOLD, verbose=False
    )

    #########################################
    # STEP 3 - DT FOR CORRELATED FEATURES
    #########################################

    group_winners_count, not_best_vars, ambiguous_vars = select_best_features_dt_corr(
        X, y, correlated_groups, skf
    )

    # Remove redundant variables
    X_reduced = X.drop(columns=not_best_vars, errors="ignore")

    for var in not_best_vars:
        notes[var] = "Highly correlated"

    #########################################
    # STEP 4 - NUMERICAL FEATURE SELECTION
    #########################################

    numerical_features = [
        col for col in X_reduced.columns if col not in categorical_features
    ]

    rfe_counts = {var: 0 for var in numerical_features}
    lasso_counts = {var: 0 for var in numerical_features}
    dt_counts = {var: 0 for var in numerical_features}

    # NEW: Logistic L1 counts for binary variables only
    logistic_l1_counts = {
        var: 0 for var in numerical_features if var in binary_features
    }

    for fold, (train_index, val_index) in enumerate(skf.split(X_reduced, y), start=1):

        print(f"Processing Feature Selection fold {fold}/{n_splits}")

        X_train = X_reduced.iloc[train_index].copy()
        y_train = y.iloc[train_index].copy()

        # Numerical and binary features
        X_train_num = X_train.drop(columns=categorical_features, errors="ignore").copy()

        #########################################
        # STEP 4.1 - OUTLIER TREATMENT
        # RFE AND LASSO ONLY
        #########################################

        outlier_bounds = fit_outliers(
            X_train_num,
            iqr_factor=IQR_FACTOR,
            cardinality_threshold=CARDINALITY_THRESHOLD,
            zero_ratio_threshold=ZERO_RATIO_THRESHOLD,
        )

        X_train_transformed = apply_outliers(X_train_num, outlier_bounds)

        #########################################
        # STEP 4.2 - POWER TRANSFORM
        # RFE AND LASSO ONLY
        #########################################

        skew_params = fit_skewness(
            X_train_transformed,
            skew_threshold=SKEW_THRESHOLD,
            max_cardinality=CARDINALITY_THRESHOLD,
            max_zero_ratio=ZERO_RATIO_THRESHOLD,
        )

        X_train_transformed = apply_skewness(X_train_transformed, skew_params)

        #########################################
        # STEP 4.3 - SCALING
        # RFE AND LASSO ONLY
        #########################################

        scaling_params = fit_scaling(X_train_transformed, scaler_type=SCALER_TYPE)

        X_train_transformed = apply_scaling(
            X_train_transformed, scaling_params["scaler"], scaling_params["scaled_cols"]
        )

        #########################################
        # STEP 4.4 - RFE
        # TRANSFORMED DATA
        #########################################

        rfe_selected = select_features_rfe(
            X_train_transformed, y_train, n_features=RFE_N_FEATURES, iter=RFE_MAX_ITER
        )

        #########################################
        # STEP 4.5 - LASSO
        # TRANSFORMED DATA - EXCLUDES BINARY
        #########################################

        lasso_selected = select_features_lasso(
            X_train_transformed,
            y_train,
            threshold=LASSO_THRESHOLD,
        )

        #########################################
        # STEP 4.6 - DECISION TREE
        # ORIGINAL DATA - NO TRANSFORMATIONS
        #########################################

        dt_selected = select_features_dt(
            X_train_num, y_train, dt_random_state=RANDOM_SEED
        )

        #########################################
        # STEP 4.7 - LOGISTIC REGRESSION L1
        # BINARY FEATURES ONLY - ORIGINAL DATA
        #########################################

        logistic_l1_selected = select_features_logistic_l1(
            X_train_num,
            y_train,
            LRC=LR_L1_C,
            iter=LR_L1_MAX_ITER,
            threshold=LR_L1_THRESHOLD,
            LR_random_state=RANDOM_SEED,
        )

        #########################################
        # STEP 4.8 - COUNT SELECTED FEATURES
        #########################################

        for var in rfe_selected:
            rfe_counts[var] += 1

        for var in lasso_selected:
            lasso_counts[var] += 1

        for var in dt_selected:
            dt_counts[var] += 1

        for var in logistic_l1_selected:
            logistic_l1_counts[var] += 1

    #########################################
    # STEP 5 - BUILD FINAL SELECTION MATRIX
    #########################################

    final_matrix, keep_vars, maybe_vars, drop_vars = final_selection_matrix(
        X,
        chi_square_counts,
        rfe_counts,
        lasso_counts,
        dt_counts,
        logistic_l1_counts,
        not_best_vars,
        notes,
        categorical_features,
        binary_features,
        min_votes,
    )

    return final_matrix, keep_vars, maybe_vars, drop_vars


def feature_selection(
    X: pd.DataFrame, verbose=True
) -> tuple[pd.DataFrame, list[str], list[str], list[str]]:
    """
    Performs feature selection on the provided dataset using a combination of statistical tests and machine learning models.
    Args:
        X (pd.DataFrame): The input features dataset.
        verbose (bool): If True, prints progress and results.
    Returns:
        tuple: A tuple containing:
            - final_matrix (pd.DataFrame): The final feature selection matrix.
            - keep_vars (list[str]): List of features to keep.
            - maybe_vars (list[str]): List of features to consider keeping.
            - drop_vars (list[str]): List of features to drop.
    """

    #########################################
    # LOAD TRAINING DATA
    #########################################

    x_train = pd.read_csv(SPLIT_DATA_DIR / "Telco_customer_X_train.csv", sep=";")

    y_train = pd.read_csv(
        SPLIT_DATA_DIR / "Telco_customer_y_train.csv", sep=";"
    ).squeeze("columns")

    #########################################
    # RUN FEATURE SELECTION
    #########################################

    final_matrix, keep_vars, maybe_vars, drop_vars = fit_feature_selection(
        x_train, y_train
    )

    #########################################
    # SAVE RESULTS
    #########################################

    FEATURE_SELECTION_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # Save feature selection summary CSV
    final_matrix.to_csv(
        FEATURE_SELECTION_ARTIFACTS_DIR / "summary.csv", sep=";", index=False
    )

    # Save feature selection summary JSON
    feature_selection_results = {
        "KEEP": keep_vars,
        "TRY WITH AND WITHOUT": maybe_vars,
        "REMOVE": drop_vars,
    }

    with open(
        FEATURE_SELECTION_ARTIFACTS_DIR / "selected_features.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            feature_selection_results,
            file,
            indent=4,
            ensure_ascii=False,
        )

    if verbose:
        print("\nFeature Selection completed.")

        print(f"\nKEEP: {len(keep_vars)} features")
        print(f"TRY WITH AND WITHOUT: {len(maybe_vars)} features")
        print(f"REMOVE: {len(drop_vars)} features")

        print("\nFinal Feature Selection Matrix:")
        print(final_matrix.to_string(index=False))

    return final_matrix, keep_vars, maybe_vars, drop_vars


def apply_feature_selection(
    X: pd.DataFrame, strategy: Literal["All", "Keep", "Keep + Maybe"] = "All"
) -> pd.DataFrame:
    """
    Applies the selected features to the dataset based on the specified strategy.

    Parameters
    ----------
    X : pd.DataFrame
        Dataset to transform.
    strategy : Literal["All", "Keep", "Keep + Maybe"]
        The strategy to use for feature selection.

    Returns
    -------
    pd.DataFrame
        Transformed dataset with selected features.
    """

    X = X.copy()

    if strategy not in ("All", "Keep", "Keep + Maybe"):
        raise ValueError(
            f"Invalid strategy: {strategy}. " "Choose 'All', 'Keep', or 'Keep + Maybe'."
        )


import json
from typing import Literal

import pandas as pd


def apply_feature_selection(
    X: pd.DataFrame,
    strategy: Literal["All", "Keep", "Keep + Maybe"] = "All",
    verbose: bool = False,
) -> pd.DataFrame:
    """
    Applies previously saved feature selection results to a dataset.

    Parameters
    ----------
    X : pd.DataFrame
        Dataset to transform.

    strategy : Literal["All", "Keep", "Keep + Maybe"]
        Feature selection strategy:
        - "All": Keep all original features.
        - "Keep": Keep only recommended features.
        - "Keep + Maybe": Keep recommended and optional features.

    Returns
    -------
    pd.DataFrame
        Dataset containing the selected features.
    """

    if verbose:
        print(f"\nApplying feature selection strategy: {strategy}")

    X = X.copy()

    if strategy not in ("All", "Keep", "Keep + Maybe"):
        raise ValueError(
            f"Invalid strategy: {strategy}. " "Choose 'All', 'Keep', or 'Keep + Maybe'."
        )

    if strategy == "All":
        return X

    # Load feature selection results
    with open(
        FEATURE_SELECTION_ARTIFACTS_DIR / "selected_features.json",
        "r",
        encoding="utf-8",
    ) as file:
        feature_selection_results = json.load(file)

    keep_vars = feature_selection_results.get("KEEP", [])
    maybe_vars = feature_selection_results.get("TRY WITH AND WITHOUT", [])

    if strategy == "Keep":
        selected_features = keep_vars

    if strategy == "Keep + Maybe":
        selected_features = keep_vars + maybe_vars

    # Remove duplicate feature names while preserving order
    selected_features = list(dict.fromkeys(selected_features))

    if not selected_features:
        raise ValueError(f"No features found for strategy '{strategy}'.")

    # Validate that all selected features exist
    missing_features = set(selected_features) - set(X.columns)

    if missing_features:
        raise ValueError(f"Missing selected features: {sorted(missing_features)}")

    if verbose:
        print(f"Selected features ({len(selected_features)}): {selected_features}")

    return X[selected_features].copy()


if __name__ == "__main__":
    feature_selection()
