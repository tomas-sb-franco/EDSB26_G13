import pandas as pd
from src.z_config.dir import ENGINEERED_DATA_DIR


# Core Services Score
def core_services_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate the Core Services Score based on the presence of phone and internet services.

    Parameters:
    - df (pd.DataFrame): The DataFrame containing service-related columns.

    Returns:
    - df (pd.DataFrame): The DataFrame with an additional 'Core Services Score' column.
    """
    service_columns = [
        "Phone Service",
        "Internet Service",
    ]

    df["Core Services Score"] = df[service_columns].sum(
        axis=1
    )  # Calculate the Core Services Score as the sum of all service columns

    return df


# Add-on Services Score
def add_on_services_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate the Add-on Services Score based on the presence of various add-on services.

    Parameters:
    - df (pd.DataFrame): The DataFrame containing service-related columns.

    Returns:
    - df (pd.DataFrame): The DataFrame with an additional 'Add-on Services Score' column.
    """
    service_columns = [
        "Multiple Lines",
        "Online Security",
        "Online Backup",
        "Device Protection Plan",
        "Premium Tech Support",
        "Streaming TV",
        "Streaming Movies",
        "Streaming Music",
        "Unlimited Data",
    ]

    df["Add-on Services Score"] = df[service_columns].sum(
        axis=1
    )  # Calculate the Add-on Services Score as the sum of all service columns

    return df


# Charge per Tenure
def charge_per_tenure(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate the Charge per Tenure as the ratio of Total Charges to Tenure in Months.

    Parameters:
    - df (pd.DataFrame): The DataFrame containing 'Total Charges' and 'Tenure' columns.

    Returns:
    - df (pd.DataFrame): The DataFrame with an additional 'Charge per Tenure' column.
    """
    df["Revenue per Tenure"] = df["Total Revenue"] / df["Tenure in Months"]
    return df


# Months Until Contract Expiry
def months_until_expiry(df: pd.DataFrame) -> pd.DataFrame:

    contract_duration = {"Month-to-Month": 1, "One Year": 12, "Two Year": 24}

    duration = df["Contract"].map(contract_duration)

    remainder = df["Tenure in Months"] % duration

    df["Months Until Expiry"] = duration - remainder

    # Set 'Months Until Expiry' to 0 for customers whose tenure is equal to the contract duration
    df.loc[remainder == 0, "Months Until Expiry"] = 0

    return df


# Zip Code reclassification
def reclassify_zip_code(df: pd.DataFrame) -> pd.DataFrame:
    """
    Reclassify the 'Zip Code' column into broader categories based on the first two digits.

    Parameters:
    - df (pd.DataFrame): The DataFrame containing the 'Zip Code' column.

    Returns:
    - df (pd.DataFrame): The DataFrame with an additional 'Zip Code Region' column.
    - Drops the original 'Zip Code' column after reclassification.
    """
    df["Zip Code Region"] = (df["Zip Code"].str[:2]).astype(
        "str"
    )  # Aggregate ZIP Codes into broader geographic regions.

    df.drop(
        columns=["Zip Code"],
        inplace=True,
    )  # Drop the original 'Zip Code' column as it's no longer needed.

    return df


# Binning Age into categories
def bin_age(df: pd.DataFrame) -> pd.DataFrame:
    """
    Bin the 'Age' column into categories: '0' for Under 30, '1' for 30-65 and '2' for Over 65.

    Parameters:
    - df (pd.DataFrame): The DataFrame containing the 'Age' column.

    Returns:
    - df (pd.DataFrame): The DataFrame with an additional 'Age Category' column.
    """
    bins = [0, 30, 65, float("inf")]
    labels = ["0", "1", "2"]
    df["Age Category"] = pd.cut(
        df["Age"], bins=bins, labels=labels, right=False
    ).astype(
        "int"
    )  # Convert to integer type for consistency
    return df


# Binning Number of Referrals into categories
def bin_referrals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Bin the 'Referral Count' column into categories: '0' for No Referrals, '1' for 1-5 Referrals and '2' for 6 or More Referrals.

    Parameters:
    - df (pd.DataFrame): The DataFrame containing the 'Referral Count' column.

    Returns:
    - df (pd.DataFrame): The DataFrame with an additional 'Referral Category' column.
    """
    bins = [-1, 1, 6, float("inf")]
    labels = ["0", "1", "2"]
    df["Referral Category"] = pd.cut(
        df["Number of Referrals"], bins=bins, labels=labels, right=False
    ).astype(
        "int"
    )  # Convert to integer type for consistency
    return df


# Binning Population into dimension categories
def bin_population(df: pd.DataFrame) -> pd.DataFrame:
    """
    Bin the 'Population' column into three categories based on terciles:
    '0' -> Low Population
    '1' -> Medium Population
    '2' -> High Population

    Parameters:
    - df (pd.DataFrame): The DataFrame containing the 'Population' column.

    Returns:
    - df (pd.DataFrame): The DataFrame with an additional 'Population Category' column.
    """
    df["Population Category"] = pd.qcut(
        df["Population"], q=3, labels=[0, 1, 2], duplicates="drop"
    ).astype(int)
    return df


# Binning Tenure in Months into categories
def bin_tenure(df: pd.DataFrame) -> pd.DataFrame:
    """
    Bin the 'Tenure' column into categories: '0' for 0-6 months, '1' for 7-24 months and '2' for 25+ months.

    Parameters:
    - df (pd.DataFrame): The DataFrame containing the 'Tenure' column.

    Returns:
    - df (pd.DataFrame): The DataFrame with an additional 'Tenure Category' column.
    """
    bins = [0, 7, 25, float("inf")]
    labels = ["0", "1", "2"]
    df["Tenure Category"] = pd.cut(
        df["Tenure in Months"], bins=bins, labels=labels, right=False
    ).astype(
        "int"
    )  # Convert to integer type for consistency
    return df


# Binning Months Until Expiry into categories
def bin_months_until_expiry(df: pd.DataFrame) -> pd.DataFrame:
    """
    Bin the 'Months Until Expiry' column into categories: '0' for 0 months, '1' for 1-3 months, '2' for 4-12 months and '3' for 13+ months.

    Parameters:
    - df (pd.DataFrame): The DataFrame containing the 'Months Until Expiry' column.

    Returns:
    - df (pd.DataFrame): The DataFrame with an additional 'Months Until Expiry Category' column.
    """
    bins = [-1, 0, 3, 12, float("inf")]
    labels = ["0", "1", "2", "3"]
    df["Months Until Expiry Category"] = pd.cut(
        df["Months Until Expiry"], bins=bins, labels=labels, right=True
    ).astype(
        "int"
    )  # Convert to integer type for consistency
    return df


# Run all feature engineering functions
def feature_engineering(df: pd.DataFrame, verbose=False) -> pd.DataFrame:
    """
    Executes all feature engineering steps sequentially.

    Parameters:
    - df (pd.DataFrame): The cleaned DataFrame.

    Returns:
    - df (pd.DataFrame): The DataFrame with all new engineered features.
    """
    if verbose == True:
        print("Applying feature engineering...")

    # Define the path to the engineered data directory
    engineered_data_path = ENGINEERED_DATA_DIR

    # Create a copy from df_cleaned to avoid modifying the original DataFrame
    df_engineered = df.copy()

    # Run each feature engineering function
    df_engineered = (
        df_engineered.pipe(core_services_score)
        .pipe(add_on_services_score)
        .pipe(charge_per_tenure)
        .pipe(months_until_expiry)
        .pipe(reclassify_zip_code)
        .pipe(bin_age)
        .pipe(bin_referrals)
        .pipe(bin_population)
        .pipe(bin_tenure)
        .pipe(bin_months_until_expiry)
    )

    # Save the engineered DataFrame to a CSV file
    engineered_data_path.mkdir(
        parents=True, exist_ok=True
    )  # Ensure the engineered data directory exists

    df_engineered.to_csv(
        engineered_data_path / "Telco_customer_churn_engineered.csv",
        index=False,
        sep=";",
    )

    if verbose == True:
        print("Feature engineering completed successfully.")
        print(f"Engineered DataFrame shape: {df_engineered.shape}")
        print(
            f"Engineered DataFrame saved to: {engineered_data_path}/Telco_customer_churn_engineered.csv"
        )

    return df_engineered
