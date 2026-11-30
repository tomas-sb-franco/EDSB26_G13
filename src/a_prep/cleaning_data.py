from src.z_config.dir import CLEANED_DATA_DIR


def clean_data(df_merged, verbose=False):
    """
    Clean the merged DataFrame by removing unnecessary columns, filtering rows, converting data types, and performing binary conversions.

    Parameters:
    - df_merged (pd.DataFrame): The merged DataFrame to be cleaned.

    Returns:
    - df_cleaned (pd.DataFrame): The cleaned DataFrame.
    """
    if verbose == True:
        print("\nCleaning data...")

    # Define the path to the cleaned data directory
    cleaned_data_path = CLEANED_DATA_DIR

    # Copy the merged DataFrame to avoid modifying the original
    df_cleaned = df_merged.copy()

    # Set 'Customer ID' as the index
    df_cleaned = df_cleaned.set_index("Customer ID")

    # Drop constant, leakage and multi-colinear columns
    columns_to_drop = [
        "Quarter_x",  # Constant value
        "Quarter_y",  # Constant value
        "Country",  # Constant value
        "State",  # Constant value
        "Churn Label",  # Leakage column
        "Churn Value",  # Leakage column
        "Churn Score",  # Leakage column
        "Churn Category",  # Leakage column
        "Churn Reason",  # Leakage column
        "Satisfaction Score",  # Leakage column
        "ID",  # 100% redundant with 'ZIP Code'
        "Lat Long",  # Redundant with 'Zip Code' and 'City'
        "Latitude",  # Redundant with 'Zip Code' and 'City'
        "Longitude",  # Redundant with 'Zip Code' and 'City'
        "Under 30",  # 100% redundant with 'Age'
        "Senior Citizen",  # 100% redundant with 'Age'
        "Number of Dependents",  # 100% redundant with 'Dependents'
        "Referred a Friend",  # 100% redundant with 'Referral Count'
        "City",  # High cardinality, redundant with 'ZIP Code'
    ]

    df_cleaned = df_cleaned.drop(columns=columns_to_drop)

    # CLTV column is not dropped because it may be useful for analysis and modeling, but it can be dropped if needed.

    # Filter 'Customer Status' by 'Churned' and 'Stayed'
    df_cleaned = df_cleaned[df_cleaned["Customer Status"].isin(["Churned", "Stayed"])]

    # Transform text columns to float types, removing spaces and replacing commas with dots for decimal conversion
    float_columns = [
        "Avg Monthly Long Distance Charges",
        "Monthly Charge",
        "Total Charges",
        "Total Refunds",
        "Total Long Distance Charges",
        "Total Revenue",
        "Population",
    ]

    for col in float_columns:
        df_cleaned[col] = (
            df_cleaned[col]
            .astype(str)
            .str.replace(" ", "")
            .str.replace(",", ".")
            .astype(float)
        )  # Delete spaces and replace commas with dots for decimal conversion

    # Transform 'Zip Code' into a categorical feature
    df_cleaned["Zip Code"] = df_cleaned["Zip Code"].astype(str)

    # Binary conversions
    # A- Target conversion: Convert 'Customer Status' to binary values (1 for 'Churned', 0 for 'Stayed')
    df_cleaned["Customer Status"] = df_cleaned["Customer Status"].map(
        {"Churned": 1, "Stayed": 0}
    )

    # B- Binary conversion: Convert 'Yes'/'No' columns to binary values (1 for 'Yes', 0 for 'No')
    yes_no_columns = [
        "Married",
        "Dependents",
        "Multiple Lines",
        "Online Security",
        "Online Backup",
        "Device Protection Plan",
        "Premium Tech Support",
        "Streaming TV",
        "Streaming Movies",
        "Streaming Music",
        "Unlimited Data",
        "Paperless Billing",
        "Phone Service",
        "Internet Service",
    ]

    for col in yes_no_columns:
        df_cleaned[col] = df_cleaned[col].map({"Yes": 1, "No": 0})

    # C- Binary conversion: Convert 'Gender' column to binary values (1 for 'Female', 0 for 'Male') in a new column 'Female'
    df_cleaned["Female"] = df_cleaned.pop("Gender").map({"Female": 1, "Male": 0})

    # Save the cleaned DataFrame to a CSV file
    cleaned_data_path.mkdir(
        parents=True, exist_ok=True
    )  # Ensure the cleaned data directory exists

    df_cleaned.to_csv(
        cleaned_data_path / "Telco_customer_churn_cleaned.csv", index=False, sep=";"
    )

    if verbose == True:
        print("Data cleaned successfully.")
        print(f"Cleaned DataFrame shape: {df_cleaned.shape}")
        print(
            f"Cleaned DataFrame saved to: {cleaned_data_path}/Telco_customer_churn_cleaned.csv"
        )

    return df_cleaned
