import pandas as pd
from src.config import CLEANED_DATA_DIR


def clean_data(df_merged):
    """
    Clean the merged DataFrame by removing unnecessary columns, filtering rows, converting data types, and performing binary conversions.

    Parameters:
    - df_merged (pd.DataFrame): The merged DataFrame to be cleaned.

    Returns:
    - df_cleaned (pd.DataFrame): The cleaned DataFrame.
    """

    # Define the path to the cleaned data directory
    cleaned_data_path = CLEANED_DATA_DIR

    print("Cleaning data...")

    # Copy the merged DataFrame to avoid modifying the original
    df_cleaned = df_merged.copy()

    # Drop 'Country', 'State', 'Quarter_x' and 'Quarter_y' columns because they are constant and not useful for analysis
    df_cleaned = df_cleaned.drop(columns=["Country", "State", "Quarter_x", "Quarter_y"])

    # Filter 'Customer Status' by 'Churned' and 'Stayed'
    df_cleaned = df_cleaned[df_cleaned["Customer Status"].isin(["Churned", "Stayed"])]

    # Transform text columns to float or integer types where applicable
    float_columns = [
        "Avg Monthly Long Distance Charges",
        "Monthly Charge",
        "Total Charges",
        "Total Refunds",
        "Total Long Distance Charges",
        "Total Revenue",
    ]

    for col in float_columns:
        df_cleaned[col] = (
            df_cleaned[col].astype(str).str.replace(",", ".").astype(float)
        )  # Replace commas with dots for decimal conversion
        # df_cleaned[col] = pd.to_numeric(df_cleaned[col], errors="coerce")

    # Binary conversions
    # A- Target conversion: Convert 'Customer Status' to binary values (1 for 'Churned', 0 for 'Stayed')
    df_cleaned["Customer Status"] = df_cleaned["Customer Status"].map(
        {"Churned": 1, "Stayed": 0}
    )

    # B- Binary conversion: Convert 'Yes'/'No' columns to binary values (1 for 'Yes', 0 for 'No')
    yes_no_columns = [
        "Under 30",
        "Senior Citizen",
        "Married",
        "Dependents",
        "Referred a Friend",
        "Phone Service",
        "Multiple Lines",
        "Internet Service",
        "Online Security",
        "Online Backup",
        "Device Protection Plan",
        "Premium Tech Support",
        "Streaming TV",
        "Streaming Movies",
        "Streaming Music",
        "Unlimited Data",
        "Paperless Billing",
        "Churn Label",
    ]

    for col in yes_no_columns:
        df_cleaned[col] = df_cleaned[col].map({"Yes": 1, "No": 0})

    # C- Binary conversion: Convert 'Gender' column to binary values (1 for 'Female', 0 for 'Male')
    df_cleaned["Gender"] = df_cleaned["Gender"].map({"Female": 1, "Male": 0})

    # Save the cleaned DataFrame to a CSV file
    cleaned_data_path.mkdir(
        parents=True, exist_ok=True
    )  # Ensure the cleaned data directory exists

    df_cleaned.to_csv(
        cleaned_data_path / "Telco_customer_churn_cleaned.csv", index=False, sep=";"
    )

    return df_cleaned
