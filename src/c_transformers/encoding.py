from src.z_config.transformers import MAX_CARDINALITY, MIN_FREQUENCY
from src.z_config.dir import ENCODED_DATA_DIR
from sklearn.preprocessing import OneHotEncoders
import pandas as pd
import numpy as np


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
    x: pd.DataFrame, encoder: OneHotEncoder, encoded_cols: list, save=True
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

    if save:
        ENCODED_DATA_DIR.mkdir(parents=True, exist_ok=True)

        x.to_csv(
            encoded_data_path / "Telco_customer_churn_encoded.csv",
            index=False,
            sep=";",
        )

    return x
