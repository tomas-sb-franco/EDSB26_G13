import pandas as pd
from itertools import combinations
from collections import defaultdict
from sklearn.tree import DecisionTreeClassifier

from src.z_config.feature_selection import RANDOM_SEED


def check_high_correlations(matrix, threshold):
    """
    Checks for pairs of variables in the correlation matrix that have a correlation
    value above the specified threshold. Returns a list of tuples containing the
    names of the correlated variables.

    Parameters
    ----------
    matrix : pd.DataFrame
        The correlation matrix.
    threshold : float
        The correlation threshold.

    Returns
    -------
    list
        A list of tuples containing the names of the correlated variables.
    """
    return [
        tuple(sorted((a, b)))
        for a, b in combinations(matrix.columns, 2)
        if pd.notna(matrix.loc[a, b]) and abs(matrix.loc[a, b]) > threshold
    ]


def get_correlation_groups(pairs):
    """
    Groups correlated variables into sets based on the provided pairs of correlated variables.

    Parameters
    ----------
    pairs : list
        A list of tuples containing the names of the correlated variables.

    Returns
    -------
    list
        A list of sets containing the names of the correlated variables.
    """
    graph = defaultdict(set)

    for a, b in pairs:
        graph[a].add(b)
        graph[b].add(a)

    groups = []

    def bron_kerbosch(current, candidates, excluded):
        if not candidates and not excluded:
            if len(current) > 1:
                groups.append(sorted(current))
            return

        for var in sorted(candidates):
            bron_kerbosch(
                current | {var}, candidates & graph[var], excluded & graph[var]
            )
            candidates.remove(var)
            excluded.add(var)

    bron_kerbosch(set(), set(graph), set())

    return groups


def redundant_features(X, y, skf, threshold, verbose=False):
    """
    Identifies redundant features in a dataset based on their correlation.

    Parameters
    ----------
    X : pd.DataFrame
        The input features.
    y : pd.Series
        The target variable.
    skf : sklearn.model_selection.StratifiedKFold
        The cross-validation iterator.
    threshold : float
        The correlation threshold.
    verbose : bool, optional
        Whether to print the results (default is False).

    Returns
    -------
    tuple
        A tuple containing the correlated groups and the correlation table.
    """

    matrices = []
    correlated_pairs = set()

    for train_idx, _ in skf.split(X, y):

        X_train = X.iloc[train_idx].copy()

        # Select numerical features with more than 2 unique values
        numerical_features = [
            col
            for col in X_train.columns
            if (
                pd.api.types.is_numeric_dtype(X_train[col])
                and X_train[col].nunique() > 2
            )
        ]

        X_train = X_train[numerical_features]

        matrix = X_train.corr(method="spearman", numeric_only=True)
        matrices.append(matrix)

        correlated_pairs.update(check_high_correlations(matrix, threshold))

    groups = get_correlation_groups(sorted(correlated_pairs))

    correlated_groups = {f"group_{i}": group for i, group in enumerate(groups, 1)}

    rows = []

    for group_name, variables in correlated_groups.items():
        for a, b in combinations(variables, 2):

            correlations = [
                (
                    matrix.loc[a, b]
                    if a in matrix.columns and b in matrix.columns
                    else float("nan")
                )
                for matrix in matrices
            ]

            row = {
                "Group": group_name,
                "Combination": f"{a} vs {b}",
                "Variable 1": a,
                "Variable 2": b,
                **{
                    f"Split {i}": round(value, 3)
                    for i, value in enumerate(correlations, 1)
                },
                f"Count > {threshold}": (
                    f"{sum(pd.notna(v) and abs(v) > threshold for v in correlations)}"
                    f"/{len(matrices)}"
                ),
            }

            rows.append(row)

    correlation_table = pd.DataFrame(rows)

    if verbose:
        print(f"\nGroups with Spearman correlation > {threshold}:")
        if correlated_groups:
            for group, variables in correlated_groups.items():
                print(f"{group}: {variables}")
        else:
            print("No correlated groups found.")

        if not correlation_table.empty:
            print(correlation_table.to_string(index=False))

    return correlated_groups, correlation_table


def get_best_features_by_group(feature_importances, correlated_groups):
    """
    Identifies the best feature within each correlated group based on feature importances.

    Parameters
    ----------
    feature_importances : pd.Series
        The feature importances.
    correlated_groups : dict
        A dictionary mapping group names to lists of correlated variables.

    Returns
    -------
    dict
        A dictionary mapping group names to the best feature in each group.
    """

    best_features = {}

    for group, variables in correlated_groups.items():

        valid_vars = [var for var in variables if var in feature_importances.index]

        if len(valid_vars) >= 2:
            best_features[group] = feature_importances[valid_vars].idxmax()

    return best_features


def select_best_features_dt_corr(X, y, correlated_groups, skf):
    """
    Identifies the best feature within each correlated group using a Decision Tree classifier.

    WINNER: a feature that is the best in all correlated groups where it appears.

    AMBIGUOUS: a feature that is the best in at least one correlated group,
    but not the best in at least one other group.

    NOT BEST: a feature that is never the best in any correlated group where
    it appears.

    Parameters
    ----------
    X : pd.DataFrame
        The input features.
    y : pd.Series
        The target variable.
    correlated_groups : dict
        A dictionary mapping group names to lists of correlated variables.
    skf : sklearn.model_selection.StratifiedKFold
        The cross-validation iterator.

    Returns
    -------
    tuple
        A tuple containing the group winners count, the not best variables, and the ambiguous variables.
    """
    group_winners_count = {
        group: dict.fromkeys(variables, 0)
        for group, variables in correlated_groups.items()
    }

    for train_idx, _ in skf.split(X, y):

        X_train = X.iloc[train_idx].copy()

        # Select numerical features with more than 2 unique values
        numerical_features = [
            col
            for col in X_train.columns
            if (
                pd.api.types.is_numeric_dtype(X_train[col])
                and X_train[col].nunique() > 2
            )
        ]

        X_train = X_train[numerical_features]

        model = DecisionTreeClassifier(random_state=RANDOM_SEED)
        model.fit(X_train, y.iloc[train_idx])

        importances = pd.Series(model.feature_importances_, index=X_train.columns)

        for group, winner in get_best_features_by_group(
            importances, correlated_groups
        ).items():
            group_winners_count[group][winner] += 1

    group_status = defaultdict(list)

    for counts in group_winners_count.values():

        max_count = max(counts.values())

        for var, count in counts.items():
            group_status[var].append("BEST" if count == max_count else "NOT BEST")

    not_best_vars = [
        var
        for var, statuses in group_status.items()
        if all(status == "NOT BEST" for status in statuses)
    ]

    ambiguous_vars = [
        var
        for var, statuses in group_status.items()
        if "BEST" in statuses and "NOT BEST" in statuses
    ]

    return group_winners_count, not_best_vars, ambiguous_vars
