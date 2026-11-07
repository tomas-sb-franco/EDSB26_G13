import pandas as pd
from itertools import combinations
from collections import defaultdict
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    skf, binary_features, categorical_features, RANDOM_SEED
)


"""Apply Spearman Correlation to numerical features and then use Decision Tree
 to exclude the correlated features less suited to explain the target"""




"""
The first function (check_high_correlations) identifies all pairs of variables
whose absolute correlation is above the defined threshold (0,8) and returns 
them as a list of pairs.
"""

def check_high_correlations(matrix, threshold=0.8):
    return [
        tuple(sorted((a, b)))
        for a, b in combinations(matrix.columns, 2)
        if pd.notna(matrix.loc[a, b])
        and abs(matrix.loc[a, b]) > threshold
    ]


"""
The second function creates groups of variables where every variable in the 
group is mutually correlated with all the others, allowing the same variable 
to appear in multiple groups.
"""

def get_correlation_groups(pairs):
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
                current | {var},
                candidates & graph[var],
                excluded & graph[var]
            )
            candidates.remove(var)
            excluded.add(var)

    bron_kerbosch(set(), set(graph), set())

    return groups

"""
The third function applies Spearman correlation inside each cross-validation
split, excluding binary (and categorical) features, then groups highly
correlated variables and returns both the correlated groups and a table 
showing the correlation values across splits.
"""


def redundant_features(X, y, threshold=0.8, verbose=False):

    matrices = []
    correlated_pairs = set()

    for train_idx, _ in skf.split(X, y):

        X_train = X.iloc[train_idx].drop(
            columns=binary_features + categorical_features,
            errors="ignore"
        )

        matrix = X_train.corr(method="spearman", numeric_only=True)
        matrices.append(matrix)

        correlated_pairs.update(
            check_high_correlations(matrix, threshold)
        )

    groups = get_correlation_groups(sorted(correlated_pairs))

    correlated_groups = {
        f"group_{i}": group
        for i, group in enumerate(groups, 1)
    }

    rows = []

    for group_name, variables in correlated_groups.items():
        for a, b in combinations(variables, 2):

            correlations = [
                matrix.loc[a, b]
                if a in matrix.columns and b in matrix.columns
                else float("nan")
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
                )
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

"""
The forth function function selects, for each correlated feature group,
the variable with the highest feature importance according to the model.
"""

def get_best_features_by_group(feature_importances, correlated_groups):

    best_features = {}

    for group, variables in correlated_groups.items():

        valid_vars = [
            var for var in variables
            if var in feature_importances.index
        ]

        if len(valid_vars) >= 2:
            best_features[group] = (
                feature_importances[valid_vars].idxmax()
            )

    return best_features


"""
The fifth function uses a Decision Tree inside each cross-validation split 
to identify the best feature within each correlated group, counts how often
each feature is selected as the best, and classifies features as WINNER, 
NOT BEST, or AMBIGUOUS based on their performance across groups.

WINNER: a feature that is the best in all correlated groups where it appears.

AMBIGUOUS: a feature that is the best in at least one correlated group, 
but not the best in at least one other group.

NOT BEST: a feature that is never the best in any correlated group where
it appears.
"""


def select_best_features_dt_corr(X, y, correlated_groups):

    group_winners_count = {
        group: dict.fromkeys(variables, 0)
        for group, variables in correlated_groups.items()
    }

    for train_idx, _ in skf.split(X, y):

        X_train = X.iloc[train_idx].drop(
            columns=binary_features + categorical_features,
            errors="ignore"
        )

        model = DecisionTreeClassifier(random_state=RANDOM_SEED)
        model.fit(X_train, y.iloc[train_idx])

        importances = pd.Series(
            model.feature_importances_,
            index=X_train.columns
        )

        for group, winner in get_best_features_by_group(
            importances, correlated_groups
        ).items():
            group_winners_count[group][winner] += 1

    group_status = defaultdict(list)

    for counts in group_winners_count.values():

        max_count = max(counts.values())

        for var, count in counts.items():
            group_status[var].append(
                "BEST" if count == max_count else "NOT BEST"
            )

    not_best_vars = [
        var for var, statuses in group_status.items()
        if all(status == "NOT BEST" for status in statuses)
    ]

    ambiguous_vars = [
        var for var, statuses in group_status.items()
        if "BEST" in statuses and "NOT BEST" in statuses
    ]

    return group_winners_count, not_best_vars, ambiguous_vars

