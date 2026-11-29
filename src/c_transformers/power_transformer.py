from sklearn.preprocessing import PowerTransformer
import pandas as pds

from src.z_config.dir import PWTRANSFORMED_DATA_DIR
from src.z_config.transformers import (
    SKEW_THRESHOLD,
    CARDINALITY_THRESHOLD,
    ZERO_RATIO_THRESHOLD,
)


def fit_skewness(
    x,
    skew_threshold=SKEW_THRESHOLD,
    max_cardinality=CARDINALITY_THRESHOLD,
    max_zero_ratio=ZERO_RATIO_THRESHOLD,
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


def apply_skewness(x, transformers, save=True):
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
