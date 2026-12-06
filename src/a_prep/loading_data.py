import pandas as pd
from pathlib import Path
from src.z_config.dir import RAW_DATA_DIR, MERGED_DATA_DIR


def load_data(data_dir=None, verbose=False):
    """
    Load and merge the Telco customer churn data from CSV files.

    Parameters:
    - data_dir (str): The directory where the raw CSV files are located.

    Returns:
    - df_merged (pd.DataFrame): Merged DataFrame containing all relevant data.
    - df_merged is also saved to a CSV file in the merged data directory.
    """

    if verbose == True:
        print("\nLoading data from raw data directory...")

    # Define the paths to the raw data directories
    if data_dir is None:
        raw_data_path = RAW_DATA_DIR
    else:
        raw_data_path = Path(data_dir)  # For custom data directory

    # Define the path to the merged data directory
    merged_data_path = MERGED_DATA_DIR

    # Load the CSV files into DataFrames
    df_demo = pd.read_csv(
        f"{raw_data_path}/Telco_customer_churn_demographics.csv", delimiter=";"
    )
    df_loc = pd.read_csv(
        f"{raw_data_path}/Telco_customer_churn_location.csv", delimiter=";"
    )
    df_pop = pd.read_csv(
        f"{raw_data_path}/Telco_customer_churn_population.csv", delimiter=";"
    )
    df_serv = pd.read_csv(
        f"{raw_data_path}/Telco_customer_churn_services.csv",
        delimiter=";",
        keep_default_na=False,
    )
    df_stat = pd.read_csv(
        f"{raw_data_path}/Telco_customer_churn_status.csv", delimiter=";"
    )

    # Remove 'Count' columns
    for df in [df_demo, df_loc, df_serv, df_stat]:
        if "Count" in df.columns:
            df.drop(columns=["Count"], inplace=True)
        if "Count.1" in df.columns:
            df.drop(columns=["Count.1"], inplace=True)

    # Merge DataFrames
    # On 'Customer ID'
    df_merged = df_demo.merge(df_loc, on="Customer ID", how="left")
    df_merged = df_merged.merge(df_serv, on="Customer ID", how="left")
    df_merged = df_merged.merge(df_stat, on="Customer ID", how="left")

    # On 'ZIP Code'
    df_merged = df_merged.merge(df_pop, on="Zip Code", how="left")

    # Check for duplicates in the merged DataFrame

    if verbose == True:
        print(f"Merge DataFrame has {df_merged.duplicated().sum()} duplicate rows.")

    # Save the merged DataFrame to a CSV file
    merged_data_path.mkdir(
        parents=True, exist_ok=True
    )  # Ensure the merged data directory exists

    df_merged.to_csv(
        merged_data_path / "Telco_customer_churn_merged.csv", index=False, sep=";"
    )

    if verbose == True:
        print("Data loaded and merged successfully.")
        print(f"Merged DataFrame shape: {df_merged.shape}")
        print(
            f"Merged DataFrame saved to: {merged_data_path}/Telco_customer_churn_merged.csv"
        )

    return df_merged
