import pandas as pd
import numpy as np
from pathlib import Path
import scipy.stats as stats
from sklearn.model_selection import StratifiedKFold




from sklearn.model_selection import train_test_split
import scipy.stats as stats
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_selection import RFE
from sklearn.linear_model import LassoCV
from sklearn.linear_model import LogisticRegression, Lasso
from sklearn.tree import DecisionTreeClassifier
from itertools import combinations



# Choose DataFrame, Random Seed and Number of Splits for Cross-Validation


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Data directory
SPLIT_DATA_DIR = PROJECT_ROOT / "data" / "split"


# Restruturar frase: The DataFrame used for this analysis is df_engineered, which was created above in the Construct Data section. It contains all the newly created features, but it has not yet been imputed, clipped for outliers, corrected for skewness, or scaled. These preprocessing steps must be applied inside the cross-validation process to avoid data leakage.


# Load datasets
x_train_fs = pd.read_csv(SPLIT_DATA_DIR / "Telco_customer_X_train.csv",
                         sep=";"
                         )


y_train_fs = pd.read_csv(SPLIT_DATA_DIR / "Telco_customer_y_train.csv",
                         sep=";"
                         ).squeeze()




# We use K-Fold Cross-Validation with the default setting of 5 folds. This choice provides a good balance between computational efficiency and the reliability of the performance estimates.

# A fixed random seed is used to ensure reproducibility by keeping the data splits consistent across all experiments.


# Shared execution configuration
RANDOM_SEED = 42
FAST_MODE = False

np.random.seed(RANDOM_SEED)
print(f"Configured RANDOM_SEED={RANDOM_SEED} | FAST_MODE={FAST_MODE}")

skf = StratifiedKFold(n_splits = 5, random_state = RANDOM_SEED, shuffle = True)




# defining feature types

categorical_features = x_train_fs.select_dtypes(exclude=['number']).columns.tolist()

print(categorical_features)



numeric_features = x_train_fs.select_dtypes(include=['number']).columns.tolist()

print(numeric_features)



binary_features = [
    col for col in numeric_features
    if set(x_train_fs[col].dropna().unique()).issubset({0, 1})
]

print(binary_features)












#### para apagar porque está noutro lado



def fit_skewness(
    x,
    skew_threshold,
    max_cardinality,
    max_zero_ratio,
) -> dict:
    """
    Fits a Yeo-Johnson PowerTransformer on numerical features exhibiting
    moderately high to severe skewness, while excluding binary,
    low-cardinality, and zero-inflated features.

    Parameters
    ----------
    x : pd.DataFrame
        Training dataset.

    skew_threshold : float
        Minimum skewness required to apply
        the transformation.

    max_cardinality : int
        Maximum cardinality allowed for a feature to be considered
        eligible for transformation. Features with cardinality less
        than or equal to this threshold are excluded.

    max_zero_ratio : float
        Maximum proportion of zero values allowed before a feature is
        classified as zero-inflated and excluded from transformation.

    Returns
    -------
    dict
        Dictionary where:
        - key = feature name
        - value = fitted transformer or None
    """

    transformers = {}

    x = x.copy()

    for col in x.columns:

        if pd.api.types.is_numeric_dtype(x[col]):
            skew = x[col].skew()

            # Ignores binary features
            if x[col].nunique() <= 2:
                transformers[col] = None
                continue

            # Ignores low cardinality
            if x[col].nunique() <= max_cardinality:
                transformers[col] = None
                continue

            # Zero-inflated
            zero_ratio = (x[col] == 0).mean()

            if zero_ratio >= max_zero_ratio:
                transformers[col] = None
                continue

            if abs(skew) > skew_threshold:
                pt = PowerTransformer(
                    method="yeo-johnson",
                    standardize=False,
                )
                pt.fit(x[[col]])
                transformers[col] = pt

            else:
                transformers[col] = None

    return transformers


def apply_skewness(x, transformers):
    """
    Applies previously fitted Yeo-Johnson transformers.

    Parameters
    ----------
    x : pd.DataFrame
        Dataset to transform.

    transformers : dict
        Dictionary returned by fit_power_transformer().

    Returns
    -------
    pd.DataFrame
        Transformed dataset.
    """
    x = x.copy()

    # Define the path to the power transformed data directory
    pwtransf_data_path = PWTRANSFORMED_DATA_DIR

    for col, pt in transformers.items():
        if pt is not None:
            x[[col]] = pt.transform(x[[col]])

    # Save the Power Transformed DataFrame to a CSV file
    pwtransf_data_path.mkdir(
        parents=True, exist_ok=True
    )  # Ensure the power transformed data directory exists

    x.to_csv(
        pwtransf_data_path / "Telco_customer_churn_power_transformed.csv",
        index=False,
        sep=";",
    )

    return x





def fit_encoder(
    x: pd.DataFrame, max_cardinality=MAX_CARDINALITY, frequency=MIN_FREQUENCY
) -> tuple:
    """
    Fits a One-Hot Encoder on non-binary categorical features. Infrequent categories are binned into a single category.

    Parameters
    ----------
    x : pd.DataFrame
        Training dataset.
    max_cardinality : int
        Maximum cardinality for categorical features.
    frequency : float
        Minimum frequency for categories to be encoded.

    Returns
    -------
    tuple
        - fitted OneHotEncoder
        - list of encoded columns
    """

    categorical_cols = []

    x = x.copy()

    for col in x.columns:

        # Only categorical features
        if x[col].dtype.name not in ["object", "category", "string"]:
            continue

        # Ignores binary features
        if x[col].nunique() <= 2:
            continue

        # Skip high-cardinality features
        if x[col].nunique() > max_cardinality:
            continue

        categorical_cols.append(col)

    if not categorical_cols:
        print("There are no columns to encode.")
        return None, []

    encoder = OneHotEncoder(
        handle_unknown="infrequent_if_exist",  # bin unknown categories
        min_frequency=frequency,  # bin categories with frequency < 3%
        sparse_output=False,
        dtype=int,  # Ensure the output is of integer type
    )

    encoder.fit(x[categorical_cols])

    return (
        encoder,
        categorical_cols,
    )


def apply_encoder(
    x: pd.DataFrame, encoder: OneHotEncoder, encoded_cols: list
) -> pd.DataFrame:
    """
    Applies the fitted One-Hot Encoder to the dataset.

    Parameters
    ----------
    x : pd.DataFrame
        Dataset to transform.
    encoder : OneHotEncoder
        Fitted One-Hot Encoder.
    encoded_cols : list
        List of columns to encode.

    Returns
    -------
    pd.DataFrame
        Transformed dataset with one-hot encoded features.
    """

    x = x.copy()

    # Define the path to the encoded data directory
    encoded_data_path = ENCODED_DATA_DIR

    if not encoded_cols:
        print("There are no columns to encode.")
        return x

    # Transform the data using the fitted encoder
    encoded_data = np.asarray(encoder.transform(x[encoded_cols]))

    # Create encoded DataFrame
    encoded_df = pd.DataFrame(
        encoded_data,
        columns=encoder.get_feature_names_out().tolist(),
        index=x.index,
    )

    # Drop the original categorical columns from the dataset
    x = x.drop(columns=encoded_cols)

    # Concatenate the original dataset with the new one-hot encoded DataFrame
    x = pd.concat([x, encoded_df], axis=1)

    # Save the encoded DataFrame to a CSV file
    encoded_data_path.mkdir(
        parents=True, exist_ok=True
    )  # Ensure the encoded data directory exists

    x.to_csv(
        encoded_data_path / "Telco_customer_churn_encoded.csv",
        index=False,
        sep=";",
    )

    return x




from src.config import ORDINAL_COLUMNS, SCALER_TYPE, SCALED_DATA_DIR
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
import pandas as pd


def fit_scaler(x: pd.DataFrame, scaler_type: str = SCALER_TYPE) -> tuple:
    """
    Fits a scaler on numerical features.

    Parameters
    ----------
    x : pd.DataFrame
        Training dataset.
    scaler_type : str
        Type of scaler to use. Options are 'standard', 'minmax' or 'robust'.

    Returns
    -------
    tuple
        - fitted scaler
        - list of numerical columns
    """

    scaled_cols = []

    x = x.copy()

    for col in x.columns:

        # Only numeric features
        if not pd.api.types.is_numeric_dtype(x[col]):
            continue

        # Skip binary features
        if x[col].nunique() <= 2:
            continue

        # Skip ordinal engineered categories
        if col in ORDINAL_COLUMNS:
            continue

        scaled_cols.append(col)

    if not scaled_cols:
        print("There are no columns to scale.")
        return None, []

    if scaler_type == "standard":
        scaler = StandardScaler()

    elif scaler_type == "minmax":
        scaler = MinMaxScaler()

    elif scaler_type == "robust":
        scaler = RobustScaler()

    else:
        raise ValueError(
            f"Invalid scaler_type '{scaler_type}'. Choose from 'standard', 'minmax', or 'robust'."
        )

    scaler.fit(x[scaled_cols])

    return (
        scaler,
        scaled_cols,
    )


def apply_scaler(x: pd.DataFrame, scaler, scaled_cols: list) -> pd.DataFrame:
    """
    Applies the fitted scaler to the dataset.

    Parameters
    ----------
    x : pd.DataFrame
        Dataset to transform.
    scaler : scaler object
        Fitted scaler returned by fit_scaling().
    scaled_cols : list
        List of columns to scale.

    Returns
    -------
    pd.DataFrame
        Transformed dataset.
    """

    x = x.copy()

    # Define the path to the scaled data directory
    scaled_data_path = SCALED_DATA_DIR

    if scaler is None or not scaled_cols:
        return x

    # Transform the data using the fitted scaler
    x[scaled_cols] = scaler.transform(x[scaled_cols])

    # Save the scaled DataFrame to a CSV file
    scaled_data_path.mkdir(
        parents=True, exist_ok=True
    )  # Ensure the scaled data directory exists

    x.to_csv(
        scaled_data_path / "Telco_customer_churn_scaled.csv",
        index=False,
        sep=";",
    )

    return x



## apagar para cima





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
    chi_square_counts = {var: 0 for var in categorical_features}

    ############################################## APPLY SKF ######################################################
    for train_index, val_index in skf.split(X, y):
        X_train, X_val = X.iloc[train_index], X.iloc[val_index]
        y_train, y_val = y.iloc[train_index], y.iloc[val_index]


        #################################### SELECT FEATURES WITH CHI-SQUARE #######################################
        X_train_cat = X_train[categorical_features].copy()

        for var in X_train_cat:
            chi_square_counts[var] += apply_chisquare(X_train_cat[var], y_train, var)

    ############################################## SUMMARY ########################################################
    summary = pd.DataFrame({
        "Predictor": chi_square_counts.keys(),
        "Chi-Square": chi_square_counts.values()
    })

    summary["What to do?"] = "REMOVE"
    summary.loc[summary["Chi-Square"] == 5, "What to do?"] = "KEEP"
    summary.loc[summary["Chi-Square"].isin([3, 4]), "What to do?"] = "TRY WITH AND WITHOUT"
    summary.rename(columns={'Chi-Square': 'Chi-Square number of YES'}, inplace=True)


    return summary

summary = select_best_cat_features(x_train_fs, y_train_fs)

print(summary)


#### **Step 3 -** Apply Spearman Correlation to numerical features and then use Decision Tree to exclude the correlated features less suited to explain y

# The first function (check_high_correlations) identifies all pairs of variables whose absolute correlation is above the defined threshold (0,8) and returns them as a list of pairs.

def check_high_correlations(matrix, threshold=0.8):
    high_corr_pairs = []
    columns = matrix.columns

    # Nested loop through columns
    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):
            col1 = columns[i]
            col2 = columns[j]
            val = matrix.iloc[i, j]

            # Check if absolute correlation exceeds the threshold
            if pd.notna(val) and abs(val) > threshold:
                pair = tuple(sorted([col1, col2]))
                high_corr_pairs.append(pair)

    return high_corr_pairs

# The second function creates groups of variables where every variable in the group is mutually correlated with all the others, allowing the same variable to appear in multiple groups.


def get_correlation_groups(pairs):
    """
    Create groups where all variables inside each group are mutually correlated.
    A variable can appear in more than one group.
    """
    from collections import defaultdict

    graph = defaultdict(set)
    nodes = set()

    # Build graph
    for var1, var2 in pairs:
        graph[var1].add(var2)
        graph[var2].add(var1)
        nodes.update([var1, var2])

    groups = []

    def bron_kerbosch(current_group, candidates, excluded):
        if not candidates and not excluded:
            if len(current_group) > 1:
                groups.append(sorted(current_group))
            return

        for var in list(candidates):
            bron_kerbosch(
                current_group | {var},
                candidates & graph[var],
                excluded & graph[var]
            )
            candidates.remove(var)
            excluded.add(var)

    bron_kerbosch(set(), set(nodes), set())

    return groups

# The third function applies Spearman correlation inside each cross-validation split, excluding binary features, then groups highly correlated variables and returns both the correlated groups and a table showing the correlation values across splits.


def redundant_features(X, y, threshold=0.8, verbose=False):
    global_correlation_counts = {}
    split_matrices = []

    ######################################### APPLY SKF #########################################
    for train_index, val_index in skf.split(X, y):
        X_train, X_val = X.iloc[train_index], X.iloc[val_index]
        y_train, y_val = y.iloc[train_index], y.iloc[val_index]

        
        ########################################### SPEARMAN CORRELATION ##########################################
        # Remove binary features before correlation analysis
        X_train_corr = X_train.drop(columns=binary_features, errors="ignore").copy()

        # Calculate Spearman correlation matrix
        matrix = X_train_corr.corr(method="spearman", numeric_only=True)
        split_matrices.append(matrix)

        # Detect pairs with correlation above threshold
        pairs_above_threshold = check_high_correlations(matrix, threshold=threshold)

        # Update global count dictionary
        for pair in pairs_above_threshold:
            global_correlation_counts[pair] = global_correlation_counts.get(pair, 0) + 1

    ######################################### BUILD GROUPS #########################################
    correlated_pairs = list(global_correlation_counts.keys())
    groups = get_correlation_groups(correlated_pairs)

    correlated_groups = {
        f"group_{i}": group
        for i, group in enumerate(groups, start=1)
    }

    ######################################### BUILD CORRELATION TABLE #########################################
    rows = []
    n_splits = skf.get_n_splits(X, y)

    for group_name, variables in correlated_groups.items():

        for var1, var2 in combinations(variables, 2):

            row = {
                "Group": group_name,
                "Combination": f"{var1} vs {var2}",
                "Variable 1": var1,
                "Variable 2": var2
            }

            count_above_threshold = 0

            for split_idx, matrix in enumerate(split_matrices, start=1):

                if var1 in matrix.columns and var2 in matrix.columns:
                    corr_value = matrix.loc[var1, var2]
                    row[f"Split {split_idx}"] = round(corr_value, 3)

                    if pd.notna(corr_value) and abs(corr_value) > threshold:
                        count_above_threshold += 1
                else:
                    row[f"Split {split_idx}"] = None

            row[f"Count > {threshold}"] = f"{count_above_threshold}/{n_splits}"

            rows.append(row)

    correlation_table = pd.DataFrame(rows)

    ######################################### OUTPUT #########################################
    if verbose:
        print("\n" + "=" * 80)
        print(f"  GROUPS OF VARIABLES WITH SPEARMAN CORRELATION > {threshold}")
        print("=" * 80)

        if not correlated_groups:
            print(f"No groups found with correlation above {threshold}.")
        else:
            for group_name, variables in correlated_groups.items():
                print(f"{group_name}: {variables}")

        print("=" * 80 + "\n")

        if not correlation_table.empty:
            display(correlation_table)

    return correlated_groups, correlation_table

correlated_groups, correlation_table = redundant_features(x_train_fs, y_train_fs, threshold=0.8)


print(correlated_groups)
print(correlation_table)


# Now we apply a Decision Tree to choose which feature best explains the model within each group. For than, we create two functions:

# The first function function selects, for each correlated feature group, the variable with the highest feature importance according to the model.


def get_best_features_by_group(feature_importances, correlated_groups):
    best_features = {}

    for group_name, variables in correlated_groups.items():
        # Keep only variables that exist in the model
        valid_vars = [
            var for var in variables
            if var in feature_importances.index
        ]

        # Only evaluate groups with at least two valid variables
        if len(valid_vars) >= 2:
            best_var = feature_importances[valid_vars].idxmax()
            best_features[group_name] = best_var

    return best_features


# This function uses a Decision Tree inside each cross-validation split to identify the best feature within each correlated group, counts how often each feature is selected as the best, and classifies features as WINNER, NOT BEST, or AMBIGUOUS based on their performance across groups.

#WINNER: a feature that is the best in all correlated groups where it appears.

# AMBIGUOUS: a feature that is the best in at least one correlated group, but not the best in at least one other group.

# NOT BEST: a feature that is never the best in any correlated group where it appears.


def select_best_features_dt_corr(X, y, correlated_groups, verbose=False):
    group_winners_count = {
        group_name: {var: 0 for var in variables}
        for group_name, variables in correlated_groups.items()
    }

    ############################################## APPLY SKF ######################################################
    for train_index, val_index in skf.split(X, y):
        X_train, X_val = X.iloc[train_index], X.iloc[val_index]
        y_train, y_val = y.iloc[train_index], y.iloc[val_index]


        ######################################## DECISION TREE ####################################################
        # Remove categorical features
        X_train_dt = X_train.drop(columns=categorical_features, errors="ignore")

        # Fit Decision Tree
        dt = DecisionTreeClassifier(random_state=RANDOM_SEED)
        dt.fit(X_train_dt, y_train)

        # Get feature importances
        feature_importances = pd.Series(
            dt.feature_importances_,
            index=X_train_dt.columns
        )

        # Count the best variable in each correlated group
        for group_name, variables in correlated_groups.items():
            valid_vars = [
                var for var in variables
                if var in feature_importances.index
            ]

            if len(valid_vars) >= 2:
                best_var = feature_importances[valid_vars].idxmax()
                group_winners_count[group_name][best_var] += 1

    ############################################## GROUP DECISIONS ################################################
    group_rows = []
    variable_group_results = {}

    for group_name, counts in group_winners_count.items():
        max_count = max(counts.values())

        for var, count in counts.items():

            if count == max_count:
                status = "BEST"
            else:
                status = "NOT BEST"

            group_rows.append({
                "Group": group_name,
                "Variable": var,
                "First places": count,
                "Group status": status
            })

            if var not in variable_group_results:
                variable_group_results[var] = []

            variable_group_results[var].append(status)

    group_decision_table = pd.DataFrame(group_rows)

    ############################################## VARIABLE STATUS ################################################
    status_rows = []

    for var, statuses in variable_group_results.items():

        n_best_groups = statuses.count("BEST")
        n_not_best_groups = statuses.count("NOT BEST")

        if n_best_groups > 0 and n_not_best_groups > 0:
            final_status = "AMBIGUOUS"

        elif n_best_groups > 0 and n_not_best_groups == 0:
            final_status = "WINNER"

        else:
            final_status = "NOT BEST"

        status_rows.append({
            "Variable": var,
            "Best groups": n_best_groups,
            "Not best groups": n_not_best_groups,
            "Final status": final_status
        })

    variable_status_table = pd.DataFrame(status_rows)

    ############################################## FINAL LISTS ################################################
    not_best_vars = variable_status_table.loc[
        variable_status_table["Final status"] == "NOT BEST",
        "Variable"
    ].tolist()

    ambiguous_vars = variable_status_table.loc[
        variable_status_table["Final status"] == "AMBIGUOUS",
        "Variable"
    ].tolist()

    ############################################## OUTPUT #########################################################
    if verbose:
        n_splits = skf.get_n_splits(X, y)

        print("\n" + "=" * 80)
        print("  BEST VARIABLES BY CORRELATED GROUP USING DECISION TREE")
        print("=" * 80)

        print(f"\nNumber of splits: {n_splits}")

        #print("\nGroup-level decisions:")
        #display(group_decision_table)

        print("\nVariable-level status:")
        display(variable_status_table)

        print("\nVariables that were never best in any group:")
        print(not_best_vars)

        print("\nVariables that were best in some groups but not best in others:")
        print(ambiguous_vars)

        print("=" * 80 + "\n")

    return group_winners_count, not_best_vars, ambiguous_vars, group_decision_table, variable_status_table


group_winners_count, not_best_vars, ambiguous_vars, group_decision_table, variable_status_table = select_best_features_dt_corr(
    x_train_fs,
    y_train_fs,
    correlated_groups
)


print(group_winners_count)

print(not_best_vars)

print(ambiguous_vars)

print(group_decision_table) 

print(variable_status_table)



#  #### **Step 4 -**  After reducing the number of correlated features, we apply three feature selection methods in each fold: **Decision Tree**, **Recursive Feature Elimination (RFE)**, and **Lasso**.

"""
Then, we define criteria to choose what are the features to keep and to drop.

For this purpose, we create a function that combines the feature selection steps defined previously (the Chi-Square test applied to categorical features and the removal of highly correlated numerical features), before applying the final selection methods.

##### **Final Decision Criteria**

Categorical features

| Condition | Decision |
|---|---|
| Chi-Square >= 3/5 | KEEP |
| Chi-Square < 3/5 | REMOVE |

Numerical features

Before applying RFE, Lasso, and Decision Tree, highly correlated features are treated first:

| Prior condition | Decision |
|---|---|
| Features highly correlated with other features and not the best inside the group | REMOVE |

Then, for the remaining numerical features, each method applies its own selection criterion:

| Method | Selection criterion |
|---|---|
| RFE | Selected if it is among the 10 best features |
| Lasso | Selected if the absolute coefficient is greater than 0.001 |
| Decision Tree | Selected if feature importance is greater than 0 |

After applying these methods across the folds, a feature is considered selected by a method only if it is selected in at least 3 out of 5 folds. The following final criteria are then used:

| Condition | Decision |
|---|---|
| Selected by 3 methods among RFE, Lasso, and Decision Tree | KEEP |
| Selected by 2 methods among RFE, Lasso, and Decision Tree | TRY WITH AND WITHOUT |
| Selected by 0 or 1 methods among RFE, Lasso, and Decision Tree | REMOVE |

"""


def fit_feature_selection(X, y):
    X = X.copy()

    #X, engineered_features = engineer_features(X)

    n_splits = skf.get_n_splits(X, y)

    chi_square_counts = {var: 0 for var in categorical_features}
    rfe_counts = {}
    lasso_counts = {}
    dt_counts = {}

    notes = {}

    ############################################################
    # 1. CHI-SQUARE FOR CATEGORICAL FEATURES
    ############################################################
    for train_index, val_index in skf.split(X, y):
        X_train, X_val = X.iloc[train_index], X.iloc[val_index]
        y_train, y_val = y.iloc[train_index], y.iloc[val_index]

        X_train_cat = X_train[categorical_features].copy()

        for var in X_train_cat:
            chi_square_counts[var] += apply_chisquare(X_train_cat[var], y_train, var)

    ############################################################
    # 2. SPEARMAN CORRELATION GROUPS
    ############################################################
    correlated_groups, _ = redundant_features(X, y, verbose=False)


    ############################################################
    # 3. DECISION TREE INSIDE CORRELATED GROUPS
    ############################################################
    group_winners_count, not_best_vars, _, _, _ = select_best_features_dt_corr(
        X,
        y,
        correlated_groups,
        verbose=False
    )

    ############################################################
    # 4. DROP VARIABLES THAT LOST INSIDE CORRELATED GROUPS
    ############################################################
    X_reduced = X.drop(columns=not_best_vars, errors="ignore")

    for var in not_best_vars:
        notes[var] = "Highly correlated"

    ############################################################
    # 5. RFE, LASSO AND DT AFTER DROPPING CORRELATED VARIABLES
    ############################################################
    numerical_features = [
        col for col in X_reduced.columns
        if col not in categorical_features
]

    rfe_counts = {var: 0 for var in numerical_features}
    lasso_counts = {var: 0 for var in numerical_features}
    dt_counts = {var: 0 for var in numerical_features}

    for train_index, val_index in skf.split(X_reduced, y):
        X_train, X_val = X_reduced.iloc[train_index], X_reduced.iloc[val_index]
        y_train, y_val = y.iloc[train_index], y.iloc[val_index]

    
    # Fit skewness transformers only on training data
        #skew_params = fit_skewness(X_train, float, int, float)

    # Apply skewness correction
        #X_train = apply_skewness(X_train, skew_params)
        #X_val = apply_skewness(X_val, skew_params)

    # Fit scaler only on training data
        #scaler_params = fit_scaler(X_train)

    # Apply scaler
        #X_train = apply_scaler(X_train, scaler_params)
        #X_val = apply_scaler(X_val, scaler_params)

    # Keep only numerical variables
        X_train_num = X_train.drop(columns=categorical_features, errors="ignore").copy()

    # RFE
        rfe = RFE(
            estimator=LogisticRegression(),
            n_features_to_select=10
    )
        rfe.fit(X_train_num, y_train)
        rfe_selected = X_train_num.columns[rfe.support_].tolist()

    # LASSO
        X_train_lasso = X_train_num.drop(columns=binary_features, errors="ignore").copy()

        lasso = LassoCV()
        lasso.fit(X_train_lasso, y_train)

        lasso_coef = pd.Series(lasso.coef_, index=X_train_lasso.columns)
        lasso_selected = lasso_coef[lasso_coef.abs() > 0.001].index.tolist()

    # DECISION TREE
        dt = DecisionTreeClassifier(random_state=RANDOM_SEED)
        dt.fit(X_train_num, y_train)
        dt_importances = pd.Series(dt.feature_importances_, index=X_train_num.columns)
        dt_selected = dt_importances[dt_importances > 0].index.tolist()

        for var in rfe_selected:
            if var in rfe_counts:
                rfe_counts[var] += 1

        for var in lasso_selected:
            if var in lasso_counts:
                lasso_counts[var] += 1

        for var in dt_selected:
            if var in dt_counts:
                dt_counts[var] += 1

    ############################################################
    # 6. BUILD FINAL MATRIX
    ############################################################
    rows = []

    for var in X.columns:

        chi_value = chi_square_counts.get(var, "")
        rfe_value = rfe_counts.get(var, "")
        lasso_value = lasso_counts.get(var, "")
        dt_value = dt_counts.get(var, "")

        note = notes.get(var, "---")

    ########################################################
    # Decision criteria:
    # Categorical variables:
    # Chi-Square >= 3/5 -> KEEP
    # Chi-Square < 3/5  -> REMOVE
    #
    # Numerical variables:
    # Selected by 3 methods among RFE, Lasso and DT -> KEEP
    # Selected by 2 methods among RFE, Lasso and DT -> TRY WITH AND WITHOUT
    # Selected by 0 or 1 methods among RFE, Lasso and DT -> REMOVE
    #
    # Variables in not_best_vars:
    # Automatically REMOVE
    ########################################################

        if var in not_best_vars:
            decision = "REMOVE"

        elif var in categorical_features:
            if chi_value >= 4:
                decision = "KEEP"
            else:
                decision = "REMOVE"

        else:
            model_votes = 0

            if rfe_value != "" and rfe_value >= 3:
                model_votes += 1

            if lasso_value != "" and lasso_value >= 3:
                model_votes += 1

            if dt_value != "" and dt_value >= 3:
                model_votes += 1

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
        "DT": dt_value,
        "What to do?": decision,
        "Notes": note
    })

    final_matrix = pd.DataFrame(rows)

    ############################################################
    # 7. CREATE KEEP AND DROP LISTS
    ############################################################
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

    ############################################################
    # 8. OUTPUT
    ############################################################

    return final_matrix, keep_vars, maybe_vars, drop_vars


final_matrix, keep_vars, maybe_vars, drop_vars = fit_feature_selection(x_train_fs, y_train_fs)

final_matrix