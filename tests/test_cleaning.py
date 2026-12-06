"""
Tests on the cleaning stage.

Verify that clean_data() correctly filters rows,
removes unnecessary columns and transforms data types.
"""

import pandas as pd
import pytest

from src.a_prep.loading_data import load_data
from src.a_prep.cleaning_data import clean_data


@pytest.fixture(scope="module")
def cleaned_data():
    """Load and clean the original dataset once."""
    raw_data = load_data()
    return clean_data(raw_data)


# 1. CUSTOMER STATUS
def test_valid_customer_status_remains(cleaned_data):

    assert cleaned_data["Customer Status"].isin([0, 1]).all()


def test_target_contains_both_classes(cleaned_data):

    assert set(cleaned_data["Customer Status"].unique()) == {0, 1}


# 2. REMOVED COLUMNS
def test_columns_are_removed(cleaned_data):

    removed_columns = [
        "Quarter_x",
        "Quarter_y",
        "Country",
        "State",
        "Churn Label",
        "Churn Value",
        "Churn Score",
        "Churn Category",
        "Churn Reason",
        "Satisfaction Score",
        "CLTV",
        "ID",
        "Lat Long",
        "Latitude",
        "Longitude",
        "Under 30",
        "Senior Citizen",
        "Number of Dependents",
        "Referred a Friend",
        "City",
        "Gender",
    ]

    assert not any(col in cleaned_data.columns for col in removed_columns)


# 3. BINARY CONVERSIONS
def test_yes_no_columns_are_binary(cleaned_data):

    binary_columns = [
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
        "Female",
    ]

    for col in binary_columns:
        assert cleaned_data[col].isin([0, 1]).all(), f"Invalid binary values in {col}"


# 4. NUMERIC CONVERSIONS
def test_monetary_columns_are_numeric(cleaned_data):

    numeric_columns = [
        "Avg Monthly Long Distance Charges",
        "Monthly Charge",
        "Total Charges",
        "Total Refunds",
        "Total Extra Data Charges",
        "Total Long Distance Charges",
        "Total Revenue",
    ]

    for col in numeric_columns:
        assert pd.api.types.is_numeric_dtype(cleaned_data[col]), f"{col} is not numeric"


# 5. ZIP CODE CONVERSION
def test_zip_code_is_string(cleaned_data):

    assert cleaned_data["Zip Code"].dtype == object


# 6. CUSTOMER IDENTIFICATION
def test_customer_id_is_the_index(cleaned_data):

    assert cleaned_data.index.name == "Customer ID"
    assert cleaned_data.index.is_unique


# 7. NO MISSING VALUES IN IMPORTANT COLUMNS
def test_no_missing_values_in_essential_columns(cleaned_data):

    essential_columns = [
        "Married",
        "Dependents",
        "Number of Referrals",
        "Tenure in Months",
        "Offer",
        "Avg Monthly Long Distance Charges",
        "Internet Type",
        "Online Security",
        "Premium Tech Support",
        "Contract",
        "Payment Method",
        "Monthly Charge",
        "Total Long Distance Charges",
    ]

    assert cleaned_data[essential_columns].notna().all().all()
