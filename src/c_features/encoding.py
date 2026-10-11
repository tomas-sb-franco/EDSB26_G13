from sklearn.preprocessing import OneHotEncoder  # OrdinalEncoder
import pandas as pd


def fit_encoder(x: pd.DataFrame, max_cardinality: int) -> tuple:
    """
    Fits a One-Hot Encoder on non-binary categorical features.

    Parameters
    ----------
    x : pd.DataFrame
        Training dataset.

    Returns
    -------
    tuple
        - fitted OneHotEncoder
        - list of encoded columns
    """

    categorical_cols = []

    for col in x.columns:

        # Only categorical features
        if x[col].dtype.name not in ["object", "category", "string"]:
            continue

        # Skip binary features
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
        handle_unknown="ignore",  # VER SE FAZ SENTIDO O infrequent_if_exist
        sparse_output=False,
    )

    encoder.fit(x[categorical_cols])

    return (
        encoder,
        categorical_cols,
    )  # VER VARIÁVEIS COM MUITA CARDINALIDADE (CITY/ZIP CODE)


# df_testar = pd.read_csv(
#     "C:/Users/tulic/Desktop/Curso/2o_Semestre/EDSB/Projecto/EDSB26_G13/data/engineered/Telco_customer_churn_engineered.csv",
#     sep=";",
# )

# fit = fit_encoder(df_testar)
# print(fit)


# def fit_encoders(
#     x,
#     one_hot_cols,
#     ordinal_cols,
# ):
#     """
#     Fits One-Hot and Ordinal encoders on the training data.

#     Parameters
#     ----------
#     x : pd.DataFrame
#         Training dataset.

#     one_hot_cols : list
#         Nominal categorical features.

#     ordinal_cols : list
#         Ordinal categorical features.

#     Returns
#     -------
#     dict
#         Fitted encoders.
#     """

#     data = x.copy()

#     encoders = {}

#     # Detect categorical columns
#     cat_cols = data.select_dtypes(
#         include=["object", "category", "string"]
#     ).columns.tolist()

#     # Ignores binary features
#     if x[col].nunique() <= 2:
#         transformers[col] = None
#         continue

#     if one_hot_cols:

#         ohe = OneHotEncoder(
#             handle_unknown="ignore",
#             sparse_output=False,
#         )

#         ohe.fit(x[one_hot_cols])

#         encoders["one_hot"] = ohe

#     if ordinal_cols:

#         oe = OrdinalEncoder()

#         oe.fit(x[ordinal_cols])

#         encoders["ordinal"] = oe

#     return encoders


# def apply_encoders(
#     x,
#     encoders,
#     one_hot_cols,
#     ordinal_cols,
# ):

#     x = x.copy()

#     # Ordinal encoding
#     if ordinal_cols:

#         x[ordinal_cols] = (
#             encoders["ordinal"]
#             .transform(x[ordinal_cols])
#         )

#     # One-Hot Encoding
#     if one_hot_cols:

#         encoded = (
#             encoders["one_hot"]
#             .transform(x[one_hot_cols])
#         )

#         encoded_df = pd.DataFrame(
#             encoded,
#             columns=encoders["one_hot"]
#             .get_feature_names_out(one_hot_cols),
#             index=x.index,
#         )

#         x = x.drop(columns=one_hot_cols)

#         x = pd.concat(
#             [x, encoded_df],
#             axis=1,
#         )

#     return x
