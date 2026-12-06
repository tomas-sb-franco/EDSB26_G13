"""
Tests on the original loaded data.

Verify the integrity and structure of the data
before cleaning and feature engineering.
"""

import pandas as pd
import pytest

from src.a_prep.loading_data import load_data


@pytest.fixture(scope="module")
def raw_data():
    """Load the original merged dataset once."""
    return load_data()


# 1. DATAFRAME STRUCTURE
def test_data_not_empty(raw_data):

    assert not raw_data.empty


def test_expected_columns(raw_data):

    required_columns = [
        "Customer ID",
        "Gender",
        "Age",
        "Under 30",
        "Senior Citizen",
        "Married",
        "Dependents",
        "Number of Dependents",
        "Country",
        "State",
        "City",
        "Zip Code",
        "Lat Long",
        "Latitude",
        "Longitude",
        "Quarter_x",
        "Referred a Friend",
        "Number of Referrals",
        "Tenure in Months",
        "Offer",
        "Phone Service",
        "Avg Monthly Long Distance Charges",
        "Multiple Lines",
        "Internet Service",
        "Internet Type",
        "Avg Monthly GB Download",
        "Online Security",
        "Online Backup",
        "Device Protection Plan",
        "Premium Tech Support",
        "Streaming TV",
        "Streaming Movies",
        "Streaming Music",
        "Unlimited Data",
        "Contract",
        "Paperless Billing",
        "Payment Method",
        "Monthly Charge",
        "Total Charges",
        "Total Refunds",
        "Total Extra Data Charges",
        "Total Long Distance Charges",
        "Total Revenue",
        "Quarter_y",
        "Satisfaction Score",
        "Customer Status",
        "Churn Label",
        "Churn Value",
        "Churn Score",
        "CLTV",
        "Churn Reason",
        "Population",
    ]

    assert set(required_columns).issubset(raw_data.columns)


# 2. CUSTOMER IDENTIFICATION
def test_customer_ids_not_missing(raw_data):

    assert raw_data["Customer ID"].notna().all()


def test_customer_ids_unique(raw_data):

    assert raw_data["Customer ID"].is_unique


# 3. DUPLICATE ROWS
def test_no_duplicate_rows(raw_data):

    assert not raw_data.duplicated().any()


# 4. VALID CUSTOMER STATUS
def test_valid_customer_status(raw_data):

    allowed_status = ["Churned", "Stayed", "Joined"]

    assert raw_data["Customer Status"].isin(allowed_status).all()


# 5. BASIC DATA VALIDATION
# 5.1 Age between 0 and 120
def test_age_values_possible(raw_data):

    assert pd.to_numeric(raw_data["Age"]).between(0, 120).all()


# 5.2 Numeric columns should be non-negative
def test_non_negative(raw_data):

    non_negative_columns = [
        "Number of Referrals",
        "Tenure in Months",
        "Avg Monthly Long Distance Charges",
        "Avg Monthly GB Download",
        "Monthly Charge",
        "Total Charges",
        "Total Refunds",
        "Total Extra Data Charges",
        "Total Long Distance Charges",
        "Total Revenue",
    ]

    for column in non_negative_columns:

        # Convert decimal commas to decimal points
        values = (
            raw_data[column]
            .astype(str)
            .str.replace(" ", "", regex=False)
            .str.replace(",", ".", regex=False)
        )

        values = pd.to_numeric(values, errors="coerce")

        # Check that all original non-missing values are numeric
        original_not_missing = raw_data[column].notna()

        assert (
            values[original_not_missing].notna().all()
        ), f"Column '{column}' contains non-numeric values."

        # Check that all available numeric values are non-negative
        assert (
            values.dropna() >= 0
        ).all(), f"Column '{column}' contains negative values."
