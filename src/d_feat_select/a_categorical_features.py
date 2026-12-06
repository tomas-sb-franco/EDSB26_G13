import pandas as pd
import scipy.stats as stats

from src.z_config.feature_selection import categorical_features, CHI_ALPHA


def apply_chisquare(X, y, var, alpha=CHI_ALPHA):
    """
    Applies the Chi-Square test to a categorical feature and the target variable.
    Returns 1 if the feature is relevant, 0 otherwise.

    Parameters
    ----------
    X : pd.Series
        Categorical feature to be tested.
    y : pd.Series
        Target variable.
    var : str
        Name of the feature being tested (for logging purposes).
    alpha : float, optional
        Significance level for the Chi-Square test (default is CHI_ALPHA).

    Returns
    -------
    int
        1 if the feature is relevant, 0 otherwise.
    """

    # Create contingency table
    dfObserved = pd.crosstab(y, X)

    # Apply Chi-Square test
    chi2, p, dof, expected = stats.chi2_contingency(dfObserved.values)

    # Return 1 if relevant, 0 otherwise
    return 1 if p < alpha else 0


def select_best_cat_features(X, y, skf):
    """
    Applies the Chi-Square test to all categorical features in the dataset using Stratified K-Fold cross-validation.
    Returns a summary DataFrame indicating the number of folds in which each feature was found to be relevant.

    Parameters
    ----------
    X : pd.DataFrame
        The input features.
    y : pd.Series
        The target variable.
    skf : sklearn.model_selection.StratifiedKFold
        The cross-validation iterator.

    Returns
    -------
    pd.DataFrame
        A summary DataFrame with the results of the Chi-Square test.
    """

    available_categorical_features = [
        col for col in categorical_features if col in X.columns
    ]

    chi_square_counts = {var: 0 for var in available_categorical_features}

    ############################################## APPLY SKF ######################################################
    for train_index, val_index in skf.split(X, y):
        X_train, X_val = X.iloc[train_index], X.iloc[val_index]
        y_train, y_val = y.iloc[train_index], y.iloc[val_index]

        #################################### SELECT FEATURES WITH CHI-SQUARE #######################################
        X_train_cat = X_train[available_categorical_features].copy()

        for var in X_train_cat:
            chi_square_counts[var] += apply_chisquare(X_train_cat[var], y_train, var)

    ############################################## SUMMARY ########################################################
    summary = pd.DataFrame(
        {
            "Predictor": chi_square_counts.keys(),
            "Chi-Square": chi_square_counts.values(),
        }
    )

    summary["What to do?"] = "REMOVE"
    summary.loc[summary["Chi-Square"] == 5, "What to do?"] = "KEEP"
    summary.loc[summary["Chi-Square"].isin([3, 4]), "What to do?"] = (
        "TRY WITH AND WITHOUT"
    )
    summary.rename(columns={"Chi-Square": "Chi-Square number of YES"}, inplace=True)

    return summary
