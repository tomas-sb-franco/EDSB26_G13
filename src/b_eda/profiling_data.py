from ydata_profiling import ProfileReport
from src.z_config.dir import REPORTS_DIR


def profile_data(df, report_title):
    """
    Generate a profiling report (exploratory data analysis) using ydata-profiling.

    Parameters:
    - df (pd.DataFrame): The DataFrame to be profiled.

    Returns:
    - The profiling report is saved as an HTML file in the reports directory.
    """

    # Copy the cleaned DataFrame to avoid modifying the original
    df_profiling = df.copy()

    # Define the path to the outlier summary data directory
    reports_data_path = REPORTS_DIR / "yprofiling"

    # Generate a profiling report
    profile = ProfileReport(
        df_profiling, title="Telco Customer Churn Profiling Report", explorative=True
    )

    # Save the profiling report as an HTML file
    reports_data_path.mkdir(
        parents=True, exist_ok=True
    )  # Ensure the reports directory exists

    profile.to_file(
        reports_data_path / f"Telco_churn_profiling_report_{report_title}.html"
    )
