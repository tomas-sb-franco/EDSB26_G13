import pandas as pd
from ydata_profiling import ProfileReport
from src.config import REPORTS_DIR


def profile_data(df_cleaned):
    """
    Generate a profiling report (exploratory data analysis) using ydata-profiling.

    Parameters:
    - df_cleaned (pd.DataFrame): The cleaned DataFrame to be profiled.

    Returns:
    - The profiling report is saved as an HTML file in the reports directory.
    """

    # Copy the cleaned DataFrame to avoid modifying the original
    df_profiling = df_cleaned.copy()

    # Generate a profiling report
    profile = ProfileReport(
        df_profiling, title="Telco Customer Churn Profiling Report", explorative=True
    )

    # Save the profiling report as an HTML file
    REPORTS_DIR.mkdir(
        parents=True, exist_ok=True
    )  # Ensure the reports directory exists

    profile.to_file(REPORTS_DIR / "Telco_customer_churn_profiling_report.html")
