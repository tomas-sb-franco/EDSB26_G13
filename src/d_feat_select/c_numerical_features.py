import pandas as pd
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import LassoCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LassoCV


# RFE
def select_features_rfe(X_train, y_train, n_features, iter):
    """
    Selects features using Recursive Feature Elimination (RFE) with Logistic Regression as the estimator.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training dataset.
    y_train : pd.Series
        Target variable for the training dataset.
    n_features : int
        The number of features to select.
    iter : int
        Maximum number of iterations for the Logistic Regression model.

    Returns
    -------
    list
        A list of selected feature names.
    """
    rfe = RFE(
        estimator=LogisticRegression(max_iter=iter),
        n_features_to_select=min(n_features, X_train.shape[1]),
    )

    rfe.fit(X_train, y_train)

    rfe_selected = X_train.columns[rfe.support_].tolist()

    return rfe_selected


# Lasso
def select_features_lasso(X_train, y_train, threshold):
    """
    Selects features using Lasso regression. Only applicable to non-binary features.
    Features with coefficients greater than the specified threshold are selected.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training dataset.
    y_train : pd.Series
        Target variable for the training dataset.
    threshold : float
        The threshold for selecting features based on their coefficients.

    Returns
    -------
    list
        A list of selected feature names.
    """

    # Identify binary features
    binary_cols = [col for col in X_train.columns if X_train[col].nunique() == 2]

    # Remove binary features
    X_train_lasso = X_train.drop(columns=binary_cols, errors="ignore").copy()

    lasso = LassoCV()

    lasso.fit(X_train_lasso, y_train)

    # Extract coefficients
    lasso_coef = pd.Series(lasso.coef_, index=X_train_lasso.columns)

    # Select features with non-zero coefficients
    lasso_selected = lasso_coef[lasso_coef.abs() > threshold].index.tolist()

    return lasso_selected


# Decision Tree
def select_features_dt(X_train, y_train, dt_random_state):
    """
    Selects features using a Decision Tree classifier. Features with non-zero importance are selected.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training dataset.
    y_train : pd.Series
        Target variable for the training dataset.
    dt_random_state : int
        The random state for the Decision Tree classifier.

    Returns
    -------
    list
        A list of selected feature names.
    """

    dt = DecisionTreeClassifier(random_state=dt_random_state)

    dt.fit(X_train, y_train)

    dt_importances = pd.Series(dt.feature_importances_, index=X_train.columns)

    dt_selected = dt_importances[dt_importances > 0].index.tolist()

    return dt_selected


# Logistic Regression with L1 regularization - Binary Features


def select_features_logistic_l1(
    X_train,
    y_train,
    LRC,
    iter,
    threshold,
    LR_random_state,
):
    """
    Selects binary features using Logistic Regression with L1 regularization.
    Only binary features are considered.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training dataset.
    y_train : pd.Series
        Target variable for the training dataset.
    LRC : float
        The regularization strength for the Logistic Regression.
    iter : int
        The maximum number of iterations for the Logistic Regression.
    threshold : float
        The threshold for selecting features based on their coefficients.
    LR_random_state : int
        The random state for the Logistic Regression.

    Returns
    -------
    list
        A list of selected feature names.
    """

    # Select only binary features available in the dataset
    binary_cols = [
        col
        for col in X_train.columns
        if X_train[col].nunique() == 2 and X_train[col].max() < 2
    ]

    if not binary_cols:
        return []

    X_train_binary = X_train[binary_cols].copy()

    # Logistic Regression with L1 regularization
    logistic_l1 = LogisticRegression(
        penalty="l1",
        solver="liblinear",
        C=LRC,
        max_iter=iter,
        random_state=LR_random_state,
    )

    logistic_l1.fit(X_train_binary, y_train)

    # Extract coefficients
    l1_coef = pd.Series(logistic_l1.coef_[0], index=X_train_binary.columns)

    # Select features with non-zero coefficients
    l1_selected = l1_coef[l1_coef.abs() > threshold].index.tolist()

    return l1_selected
