import numpy as np
import pandas as pd


def fit_outliers(
    x: pd.DataFrame,
    iqr_factor: float,
    zero_ratio_threshold: float,
    cardinality_threshold: int,
) -> dict:
    """
    Detects outlier features using the IQR method and learns clipping bounds using IQR fences.

    Parameters:
    - x (pd.DataFrame): Training dataset.
    - iqr_factor (float): The IQR factor to use for outlier detection.
    - zero_ratio_threshold (float): The threshold for zero-inflated features.
    - cardinality_threshold (int): The threshold for low-cardinality features.

    Returns:
    - dict: Dictionary containing clipping bounds for features identified as having outliers.
    """

    outlier_bounds = {}

    x = x.copy()

    for col in x.columns:

        # Only numerical features
        if not pd.api.types.is_numeric_dtype(x[col]):
            continue

        # Ignores binary features
        if x[col].nunique() <= 2:
            continue

        # Ignores low cardinality features
        if x[col].nunique() <= cardinality_threshold:
            continue

        # Ordinal categories, already skipped as low cardinality features
        # # Skip ordinal engineered categories
        # if col in ORDINAL_COLUMNS:
        #     continue

        # Ignores zero-inflated features
        if x[col].value_counts(normalize=True).max() >= zero_ratio_threshold:
            continue

        # IQR outlier detection and clipping bounds
        q1 = x[col].quantile(0.25)
        q3 = x[col].quantile(0.75)
        iqr = q3 - q1

        lower_fence = q1 - (iqr_factor * iqr)
        upper_fence = q3 + (iqr_factor * iqr)

        outliers = (
            (x[col] < lower_fence) | (x[col] > upper_fence)
        ).any()  # Detect if there are any outliers in the feature

        if not outliers:
            continue

        # Store the clipping bounds for this feature
        outlier_bounds[col] = {
            "lower": lower_fence,
            "upper": upper_fence,
        }

    return {"outlier_bounds": outlier_bounds}


def apply_outliers(x: pd.DataFrame, outlier_bounds: dict) -> pd.DataFrame:
    """
    Applies clipping to the dataset based on learned outlier bounds.

    Parameters:
     - x (pd.DataFrame): Dataset to transform.
     - outlier_bounds (dict): Output from fit_outliers().

    Returns:
     - pd.DataFrame: Transformed dataset with outliers clipped.
    """

    x = x.copy()

    for col, limits in outlier_bounds.items():
        if col in x.columns:
            x[col] = np.clip(x[col], limits["lower"], limits["upper"])

    return x
