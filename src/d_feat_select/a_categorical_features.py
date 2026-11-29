import pandas as pd
import scipy.stats as stats

from src.z_config.feature_selection import skf, categorical_features

""" Function that applies the Chi-Square method to exclude 
categorical features that are not suitable for predicting
 the target feature."""


def apply_chisquare(X, y, var, alpha=0.05):

    # Create contingency table
    dfObserved = pd.crosstab(y, X)

    # Apply Chi-Square test
    chi2, p, dof, expected = stats.chi2_contingency(dfObserved.values)

    # Return 1 if relevant, 0 otherwise
    return 1 if p < alpha else 0


"""Function that applies the Chi-Square test inside a fold."""


def select_best_cat_features(X, y):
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
