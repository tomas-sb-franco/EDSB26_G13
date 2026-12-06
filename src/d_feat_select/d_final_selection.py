import pandas as pd


def final_selection_matrix(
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
):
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
            decision = "KEEP" if chi_value >= 4 else "REMOVE"

        else:
            # Binary variables:
            # RFE + Logistic L1 + Decision Tree
            if var in binary_features:
                method_values = (
                    rfe_value,
                    logistic_l1_value,
                    dt_value,
                )

            # Other numerical variables:
            # RFE + Lasso + Decision Tree
            else:
                method_values = (
                    rfe_value,
                    lasso_value,
                    dt_value,
                )

            model_votes = sum(
                value != "" and value >= min_votes for value in method_values
            )

            if model_votes == 3:
                decision = "KEEP"
            elif model_votes == 2:
                decision = "TRY WITH AND WITHOUT"
            else:
                decision = "REMOVE"

        rows.append(
            {
                "Predictor": var,
                "Chi-Square": chi_value,
                "RFE": rfe_value,
                "Lasso": lasso_value,
                "Logistic L1": logistic_l1_value,
                "DT": dt_value,
                "What to do?": decision,
                "Notes": note,
            }
        )

    final_matrix = pd.DataFrame(rows)

    keep_vars = final_matrix.loc[
        final_matrix["What to do?"] == "KEEP",
        "Predictor",
    ].tolist()

    maybe_vars = final_matrix.loc[
        final_matrix["What to do?"] == "TRY WITH AND WITHOUT",
        "Predictor",
    ].tolist()

    drop_vars = final_matrix.loc[
        final_matrix["What to do?"] == "REMOVE",
        "Predictor",
    ].tolist()

    return (
        final_matrix,
        keep_vars,
        maybe_vars,
        drop_vars,
    )
