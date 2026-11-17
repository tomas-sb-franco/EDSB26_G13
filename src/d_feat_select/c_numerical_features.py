import pandas as pd
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import LassoCV
from sklearn.tree import DecisionTreeClassifier

"""
After reducing the number of correlated features, we apply three feature selection
methods in each fold: **Decision Tree**, **Recursive Feature Elimination (RFE)**,
and **Lasso**.
"""


# RFE

def select_features_rfe(X_train, y_train, n_features=10):

    rfe = RFE(
        estimator=LogisticRegression(max_iter=10000),
        n_features_to_select=min(n_features, X_train.shape[1])
    )

    rfe.fit(X_train, y_train)

    rfe_selected = X_train.columns[rfe.support_].tolist()

    return rfe_selected

# Lasso

from sklearn.linear_model import LassoCV
import pandas as pd

def select_features_lasso(X_train, y_train, binary_features, threshold=0.001):

    # Remove binary features
    X_train_lasso = X_train.drop(
        columns=binary_features,
        errors="ignore"
    ).copy()

    lasso = LassoCV()

    lasso.fit(X_train_lasso, y_train)

    lasso_coef = pd.Series(
        lasso.coef_,
        index=X_train_lasso.columns
    )

    lasso_selected = lasso_coef[
        lasso_coef.abs() > threshold
    ].index.tolist()

    return lasso_selected

# Decision Tree

def select_features_dt(X_train, y_train, random_state=42):

    dt = DecisionTreeClassifier(
        random_state=random_state
    )

    dt.fit(X_train, y_train)

    dt_importances = pd.Series(
        dt.feature_importances_,
        index=X_train.columns
    )

    dt_selected = dt_importances[
        dt_importances > 0
    ].index.tolist()

    return dt_selected

# Logistic Regression with L1 regularization - Binary Features

def select_features_logistic_l1(
    X_train,
    y_train,
    binary_features,
    C=0.1,
    threshold=1e-6,
    random_state=42
):

    # Select only binary features available in the dataset
    binary_cols = [
        col for col in binary_features
        if col in X_train.columns
    ]

    if not binary_cols:
        return []

    X_train_binary = X_train[binary_cols].copy()

    # Logistic Regression with L1 regularization
    logistic_l1 = LogisticRegression(
        penalty="l1",
        solver="liblinear",
        C=C,
        max_iter=10000,
        random_state=random_state
    )

    logistic_l1.fit(X_train_binary, y_train)

    # Extract coefficients
    l1_coef = pd.Series(
        logistic_l1.coef_[0],
        index=X_train_binary.columns
    )

    # Select features with non-zero coefficients
    l1_selected = l1_coef[
        l1_coef.abs() > threshold
    ].index.tolist()

    return l1_selected