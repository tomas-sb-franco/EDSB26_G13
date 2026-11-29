from src.z_config.data_types import BINARY_COLUMNS
from src.d_feat_select.c_numerical_features import (
    select_features_rfe,
    select_features_lasso,
    select_features_dt,
    select_features_logistic_l1,
)


def run_selection_methods(X_train, X_train_transformed, y_train):
    """
    Runs feature selection methods on the provided training data.

    Args:
        X_train (pd.DataFrame): The training dataset containing the original features.
        X_train_transformed (pd.DataFrame): The training dataset containing the transformed features.
        y_train (pd.Series): The target variable for the training data.

    Returns:
        dict: A dictionary containing the selected features for each method.
    """

    # RFE - Transformed data
    rfe_selected = select_features_rfe(X_train_transformed, y_train)

    # Lasso - Transformed data
    lasso_selected = select_features_lasso(
        X_train_transformed, y_train, binary_features=BINARY_COLUMNS
    )

    # Decision Tree
    dt_selected = select_features_dt(X_train, y_train)

    # Logistic Regression L1
    logistic_l1_selected = select_features_logistic_l1(
        X_train, y_train, binary_features=BINARY_COLUMNS
    )

    return {
        "RFE": rfe_selected,
        "Lasso": lasso_selected,
        "DT": dt_selected,
        "Logistic L1": logistic_l1_selected,
    }
