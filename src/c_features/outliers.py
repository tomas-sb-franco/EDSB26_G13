from src.a_prep.loading_data import load_data
from src.a_prep.cleaning_data import clean_data
from src.a_prep.feature_engineering import feature_engineering


from src.config import (
    ORDINAL_COLUMNS,
    CARDINALITY_THRESHOLD,
    ZERO_RATIO_THRESHOLD,
    IQR_FACTOR,
    REPORTS_DIR,
)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def fit_outliers(
    x: pd.DataFrame,
    iqr_factor: float = IQR_FACTOR,
) -> dict:
    """
    Detects outlier features using the IQR method and learns clipping bounds using IQR fences.

    Parameters:
    - x (pd.DataFrame): Training dataset.
    - iqr_factor (float): The IQR factor to use for outlier detection.

    Returns:
    - dict: Dictionary containing clipping bounds for features identified as having outliers.
    """

    outlier_bounds = {}

    x = x.copy()

    for col in x.columns:

        # Only numerical features
        if not pd.api.types.is_numeric_dtype(x[col]):
            continue

        # Skip ordinal engineered categories
        if col in ORDINAL_COLUMNS:
            continue

        # Ignores binary features
        if x[col].nunique() <= 2:
            continue

        # Ignores low cardinality features
        if x[col].nunique() <= CARDINALITY_THRESHOLD:
            continue

        # Ignores zero-inflated features
        if x[col].value_counts(normalize=True).max() >= ZERO_RATIO_THRESHOLD:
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

    return outlier_bounds


def report_outliers(
    x: pd.DataFrame,
    outlier_bounds: dict,
    iqr_factor: float = IQR_FACTOR,
    report_title: str | None = None,
) -> pd.DataFrame:
    """
    Generates outlier reports based on IQR detection and clipping bounds.

    Parameters:
     - x (pd.DataFrame): Dataset used during fitting.
     - outlier_bounds (dict): Output from fit_outliers().
     - iqr_factor (float): The IQR factor used for outlier detection.
     - report_title (str): The title of the outlier report.

    Returns:
     - pd.DataFrame: Outlier summary table and boxplots.
    """

    x = x.copy()

    # Define the path to the outlier summary data directory
    reports_data_path = REPORTS_DIR / "outlier_summary"

    # Ensure the outlier summary data directory exists
    reports_data_path.mkdir(parents=True, exist_ok=True)

    rows = []

    # Generate summary table
    for col, limits in outlier_bounds.items():

        q1 = x[col].quantile(0.25)
        q3 = x[col].quantile(0.75)
        iqr = q3 - q1

        lower_fence = q1 - (iqr_factor * iqr)
        upper_fence = q3 + (iqr_factor * iqr)

        lower_outliers = (x[col] < lower_fence).sum()
        upper_outliers = (x[col] > upper_fence).sum()

        total_outliers = lower_outliers + upper_outliers

        rows.append(
            {
                "Feature": col,
                "Q1": round(q1, 2),
                "Q3": round(q3, 2),
                "Lower Fence": round(lower_fence, 2),
                "Upper Fence": round(upper_fence, 2),
                "Lower Outliers": lower_outliers,
                "Upper Outliers": upper_outliers,
                "Total Outliers": total_outliers,
                "Outlier Percentage": round(
                    total_outliers / len(x) * 100,
                    2,
                ),
            }
        )

    outlier_summary = pd.DataFrame(rows)

    # Generate boxplots for each feature with outliers
    features = list(outlier_bounds.keys())

    if features:

        n_plots = len(features)  # Define the number of plots
        n_cols = 3  # Define the number of columns for the boxplots
        n_rows = (n_plots + n_cols - 1) // n_cols

        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(14, 4 * n_rows),
        )

        axes = axes.flatten() if n_plots > 1 else [axes]

        for i, col in enumerate(features):

            q1 = x[col].quantile(0.25)
            q3 = x[col].quantile(0.75)
            iqr = q3 - q1

            lower_fence = q1 - (iqr_factor * iqr)
            upper_fence = q3 + (iqr_factor * iqr)

            ax = axes[i]

            ax.boxplot(
                x[col].dropna(),
                patch_artist=True,
                boxprops=dict(
                    facecolor="#2b7bba",
                    color="#1f537d",
                ),
            )

            # IQR fences (used for detection)
            ax.axhline(
                lower_fence,
                color="green",
                linestyle=":",
                linewidth=1.5,
                label="IQR Fence",
            )

            ax.axhline(
                upper_fence,
                color="green",
                linestyle=":",
                linewidth=1.5,
            )

            ax.set_title(
                col,
                fontsize=11,
                fontweight="bold",
            )

            ax.set_ylabel("Value")
            ax.set_xticks([])  # Remove x-ticks for cleaner look

        for j in range(len(features), len(axes)):
            fig.delaxes(axes[j])

        handles, labels = axes[0].get_legend_handles_labels()

        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=3,
            bbox_to_anchor=(0.5, 1.02),
        )

        plt.tight_layout()

        # Export graphs to a PNG file
        output_file = (
            reports_data_path / f"Telco_churn_outliers_boxplots_{report_title}.png"
        )

        fig.savefig(
            output_file,
            bbox_inches="tight",
            dpi=300,
        )

        plt.close()

    # Export to a CSV file
    outlier_summary.to_csv(
        reports_data_path / f"Telco_churn_outliers_table_{report_title}.csv",
        index=False,
        sep=";",
    )

    return outlier_summary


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


# # ----------------------------------
df_engineered = feature_engineering(clean_data(load_data()))
outlier_bounds = fit_outliers(df_engineered)

print(outlier_bounds)

report = report_outliers(
    x=df_engineered,
    report_title="default",
    outlier_bounds=outlier_bounds,
)

print(report)
# print(df_engineered["Total Refunds"].describe())
