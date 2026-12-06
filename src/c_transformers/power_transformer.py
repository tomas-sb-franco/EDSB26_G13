from sklearn.preprocessing import PowerTransformer
import pandas as pd

from src.z_config.dir import PWTRANSFORMED_DATA_DIR


def fit_skewness(
    x: pd.DataFrame,
    skew_threshold: float,
    max_cardinality: int,
    max_zero_ratio: float,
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
        Minimum skewness required to apply the transformation.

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

    skew_params = {}

    x = x.copy()

    for col in x.columns:

        if pd.api.types.is_numeric_dtype(x[col]):
            skew = x[col].skew()

            # Ignores binary features
            if x[col].nunique() <= 2:
                skew_params[col] = None
                continue

            # Ignores low cardinality
            if x[col].nunique() <= max_cardinality:
                skew_params[col] = None
                continue

            # Zero-inflated
            zero_ratio = (x[col] == 0).mean()

            if zero_ratio >= max_zero_ratio:
                skew_params[col] = None
                continue

            if abs(skew) > skew_threshold:

                pt = PowerTransformer(
                    method="yeo-johnson",
                    standardize=False,
                )

                pt.fit(x[[col]])

                skew_params[col] = pt

            else:
                skew_params[col] = None

    return {"skew_params": skew_params}


def apply_skewness(x: pd.DataFrame, skew_params: dict, save=True) -> pd.DataFrame:
    """
    Applies previously fitted Yeo-Johnson transformers.

    Parameters
    ----------
    x : pd.DataFrame
        Dataset to transform.

    skew_params : dict
        Dictionary returned by fit_skewness().

    Returns
    -------
    pd.DataFrame
        Transformed dataset.
    """
    x = x.copy()

    # Define the path to the power transformed data directory
    pwtransf_data_path = PWTRANSFORMED_DATA_DIR

    for col, pt in skew_params.items():
        if pt is not None:
            x[[col]] = pt.transform(x[[col]])

    # Save the Power Transformed DataFrame to a CSV file

    if save:
        pwtransf_data_path.mkdir(
            parents=True, exist_ok=True
        )  # Ensure the power transformed data directory exists

        x.to_csv(
            pwtransf_data_path / "Telco_customer_churn_power_transformed.csv",
            index=False,
            sep=";",
        )

    return x
