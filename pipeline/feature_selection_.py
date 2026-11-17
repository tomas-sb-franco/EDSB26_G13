
from pathlib import Path
import sys
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    SPLIT_DATA_DIR,
    NUMERICAL_FEATURES_DIR,
    skf,
    categorical_features,
    binary_features,
    RANDOM_SEED,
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

# Feature transformation functions
from src.c_features.outliers import fit_outliers, apply_outliers
from src.c_features.power_transformer import fit_skewness, apply_skewness
from src.c_features.scaling import fit_scaler, apply_scaler


#### Feature Selection Procedure

"""In this section, we create a feature selection procedure to identify the 
features that should be included in the model.

In other words, we identify the features that should be removed before modelling
because they are not suitable for predicting the target feature.

The goal is to improve model performance, decreasing overfitting.

We use cross-validation to make the selection process more robust. 
Feature selection is applied within each fold, so that the results are not
dependent on a single train-validation split.

For this purpose, we apply different feature selection methods according to the
type of feature.

For categorical features, we apply the **Chi-Square test**. This method
evaluates whether each categorical feature has a statistically significant
relationship with the target feature. Variables that are not consistently
relevant across the folds are removed.

For numerical and binary features, we follow a two-step methodology:

    First, as a correlation filter method, we apply **Spearman correlation**.
    We group features that have an absolute correlation above 0.8 with other 
    features. Then, for each group, we use a **Decision Tree** to identify 
    which feature contributes the most to explaining the target. 
    We keep the best feature in each group and drop the remaining correlated 
    features.

    Second, after reducing the number of correlated features, we apply three 
    feature selection methods in each fold: 

    - Non-binary numerical features:
          **Recursive Feature Elimination (RFE)**, **Lasso**, and
          **Decision Tree**.

        - Binary features:
          **Recursive Feature Elimination (RFE)**,
          **Logistic Regression with L1 regularization**, and
          **Decision Tree**.

    **RFE**is a wrapper method than recursively removes the least important features
     and keeps the strongest predictors.

    **Decision Tree** is an embedded method than measures feature importance based on 
    how much each feature contributes to reducing impurity in the tree.

    **Lasso** is anembedded method than uses regularization to shrink less relevant 
    coefficients towards zero. Variables with coefficients close to zero are 
    considered less useful. It is applied to non-binary
    numerical features.

    **Logistic Regression with L1 regularization** is an embedded method
    applied to binary features. L1 regularization encourages sparse
    coefficients, allowing less relevant features to receive coefficients
    equal or close to zero.

FINAL DECISION CRITERIA
===========================================

1. CATEGORICAL FEATURES
-----------------------
Method: Chi-Square test (5-fold cross-validation)

    Chi-Square >= 4/5  -> KEEP
    Chi-Square < 4/5   -> REMOVE


2. NUMERICAL FEATURES
---------------------

Step 1 - Spearman Correlation
    - Exclude categorical and binary features.
    - Identify highly correlated features (|correlation| > 0.8).
    - Use Decision Tree feature importance to select the best
      variables within each correlated group.
    - REMOVE variables classified as NOT BEST in every group
      to which they belong.

Step 2 - Feature Selection Methods
    For the remaining numerical features:

    RFE:
        Selected if among the 10 best features.

    Lasso:
        Selected if absolute coefficient > 0.001.

    Logistic Regression L1 (binary features):
        Selected if absolute coefficient > 0.000001.
        Regularization parameter: C = 0.1.

    Decision Tree:
        Selected if feature importance > 0.

    RFE and Lasso use:
        - Outlier treatment (IQR)
        - Power Transformation (Yeo-Johnson)
        - Scaling

    Logistic Regression L1 and Decision Tree use original data,
    without these transformations.

3. FINAL NUMERICAL FEATURE DECISION
-----------------------------------
A feature is considered selected by a method if it is selected
in at least 3 out of 5 folds.

    Non-binary numerical features:
        RFE + Lasso + Decision Tree

    Binary features:
        RFE + Logistic Regression L1 + Decision Tree

    Selected by 3 methods      -> KEEP
    Selected by 2 methods      -> TRY WITH AND WITHOUT
    Selected by 0 or 1 methods -> REMOVE
    
"""



def fit_feature_selection(X, y):

    X = X.copy()
    y = y.copy()

    n_splits = skf.get_n_splits(X, y)
    min_votes = n_splits // 2 + 1

    notes = {}

    #########################################
    # STEP 1 - CATEGORICAL FEATURES
    #########################################

    chi_summary = select_best_cat_features(X, y)

    chi_square_counts = dict(
        zip(
            chi_summary["Predictor"],
            chi_summary["Chi-Square number of YES"]
        )
    )

    #########################################
    # STEP 2 - SPEARMAN CORRELATION
    #########################################

    correlated_groups, correlation_table = redundant_features(
        X,
        y,
        threshold=0.8,
        verbose=False
    )

    #########################################
    # STEP 3 - DT FOR CORRELATED FEATURES
    #########################################

    group_winners_count, not_best_vars, ambiguous_vars = (
        select_best_features_dt_corr(
            X,
            y,
            correlated_groups
        )
    )

    # Remove redundant variables
    X_reduced = X.drop(
        columns=not_best_vars,
        errors="ignore"
    )

    for var in not_best_vars:
        notes[var] = "Highly correlated"

    #########################################
    # STEP 4 - NUMERICAL FEATURE SELECTION
    #########################################

    numerical_features = [
        col for col in X_reduced.columns
        if col not in categorical_features
    ]

    rfe_counts = {var: 0 for var in numerical_features}
    lasso_counts = {var: 0 for var in numerical_features}
    dt_counts = {var: 0 for var in numerical_features}

    # NEW: Logistic L1 counts for binary variables only
    logistic_l1_counts = {
        var: 0 for var in numerical_features
        if var in binary_features
    }

    for fold, (train_index, val_index) in enumerate(
        skf.split(X_reduced, y),
        start=1
    ):

        print(f"Processing Feature Selection fold {fold}/{n_splits}")

        X_train = X_reduced.iloc[train_index].copy()
        y_train = y.iloc[train_index].copy()

        # Numerical and binary features
        X_train_num = X_train.drop(
            columns=categorical_features,
            errors="ignore"
        ).copy()

        #########################################
        # STEP 4.1 - OUTLIER TREATMENT
        # RFE AND LASSO ONLY
        #########################################

        outlier_bounds = fit_outliers(X_train_num)

        X_train_transformed = apply_outliers(
            X_train_num,
            outlier_bounds
        )

        #########################################
        # STEP 4.2 - POWER TRANSFORM
        # RFE AND LASSO ONLY
        #########################################

        skew_params = fit_skewness(
            X_train_transformed
        )

        X_train_transformed = apply_skewness(
            X_train_transformed,
            skew_params
        )

        #########################################
        # STEP 4.3 - SCALING
        # RFE AND LASSO ONLY
        #########################################

        scaler, scaled_cols = fit_scaler(
            X_train_transformed
        )

        X_train_transformed = apply_scaler(
            X_train_transformed,
            scaler,
            scaled_cols
        )

        #########################################
        # STEP 4.4 - RFE
        # TRANSFORMED DATA
        #########################################

        rfe_selected = select_features_rfe(
            X_train_transformed,
            y_train,
            n_features=10
        )

        #########################################
        # STEP 4.5 - LASSO
        # TRANSFORMED DATA - EXCLUDES BINARY
        #########################################

        lasso_selected = select_features_lasso(
            X_train_transformed,
            y_train,
            binary_features=binary_features,
            threshold=0.001
        )

        #########################################
        # STEP 4.6 - DECISION TREE
        # ORIGINAL DATA - NO TRANSFORMATIONS
        #########################################

        dt_selected = select_features_dt(
            X_train_num,
            y_train,
            random_state=RANDOM_SEED
        )

        #########################################
        # STEP 4.7 - LOGISTIC REGRESSION L1
        # BINARY FEATURES ONLY - ORIGINAL DATA
        #########################################

        logistic_l1_selected = select_features_logistic_l1(
            X_train_num,
            y_train,
            binary_features=binary_features,
            C=0.1,
            threshold=1e-6,
            random_state=RANDOM_SEED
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

    rows = []

    for var in X.columns:

        chi_value = chi_square_counts.get(var, "")
        rfe_value = rfe_counts.get(var, "")
        lasso_value = lasso_counts.get(var, "")
        dt_value = dt_counts.get(var, "")
        logistic_l1_value = logistic_l1_counts.get(var, "")

        note = notes.get(var, "---")

        if var in not_best_vars:

            decision = "REMOVE"

        elif var in categorical_features:

            decision = (
                "KEEP" if chi_value >= 4
                else "REMOVE"
            )

        else:

            # Binary variables:
            # RFE + Logistic L1 + Decision Tree
            if var in binary_features:
                method_values = (
                    rfe_value,
                    logistic_l1_value,
                    dt_value
                )

            # Other numerical variables:
            # RFE + Lasso + Decision Tree
            else:
                method_values = (
                    rfe_value,
                    lasso_value,
                    dt_value
                )

            model_votes = sum(
                value != "" and value >= min_votes
                for value in method_values
            )

            if model_votes == 3:
                decision = "KEEP"

            elif model_votes == 2:
                decision = "TRY WITH AND WITHOUT"

            else:
                decision = "REMOVE"

        rows.append({
            "Predictor": var,
            "Chi-Square": chi_value,
            "RFE": rfe_value,
            "Lasso": lasso_value,
            "Logistic L1": logistic_l1_value,
            "DT": dt_value,
            "What to do?": decision,
            "Notes": note
        })

    final_matrix = pd.DataFrame(rows)

    keep_vars = final_matrix.loc[
        final_matrix["What to do?"] == "KEEP",
        "Predictor"
    ].tolist()

    maybe_vars = final_matrix.loc[
        final_matrix["What to do?"] == "TRY WITH AND WITHOUT",
        "Predictor"
    ].tolist()

    drop_vars = final_matrix.loc[
        final_matrix["What to do?"] == "REMOVE",
        "Predictor"
    ].tolist()

    return final_matrix, keep_vars, maybe_vars, drop_vars



def feature_selection():

    #########################################
    # LOAD TRAINING DATA
    #########################################

    x_train = pd.read_csv(
        SPLIT_DATA_DIR / "Telco_customer_X_train.csv",
        sep=";"
    )

    y_train = pd.read_csv(
        SPLIT_DATA_DIR / "Telco_customer_y_train.csv",
        sep=";"
    ).squeeze("columns")

    #########################################
    # RUN FEATURE SELECTION
    #########################################

    final_matrix, keep_vars, maybe_vars, drop_vars = (
        fit_feature_selection(x_train, y_train)
    )

    #########################################
    # SAVE RESULTS
    #########################################

    NUMERICAL_FEATURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    final_matrix.to_csv(
        NUMERICAL_FEATURES_DIR / "feature_selection_summary.csv",
        sep=";",
        index=False
    )

    print("\nFeature Selection completed.")

    print(f"\nKEEP: {len(keep_vars)} features")
    print(f"TRY WITH AND WITHOUT: {len(maybe_vars)} features")
    print(f"REMOVE: {len(drop_vars)} features")

    print("\nFinal Feature Selection Matrix:")
    print(final_matrix.to_string(index=False))

    return final_matrix, keep_vars, maybe_vars, drop_vars


if __name__ == "__main__":
    feature_selection()
