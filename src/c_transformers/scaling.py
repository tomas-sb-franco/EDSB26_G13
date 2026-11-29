from src.z_config.data_types import ORDINAL_COLUMNS
from src.z_config.transformers import SCALER_TYPE
from src.z_config.dir import SCALED_DATA_DIR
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


def apply_scaler(x: pd.DataFrame, scaler, scaled_cols: list, save=True) -> pd.DataFrame:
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
    if save:
        scaled_data_path.mkdir(
            parents=True, exist_ok=True
        )  # Ensure the scaled data directory exists

        x.to_csv(
            scaled_data_path / "Telco_customer_churn_scaled.csv",
            index=False,
            sep=";",
        )

    return x
