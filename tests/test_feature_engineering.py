"""
Tests on the feature engineering stage.

Verify that feature_engineering() creates the expected
features and calculates them correctly.
"""

import numpy as np
import pandas as pd
import pytest

from src.a_prep.loading_data import load_data
from src.a_prep.cleaning_data import clean_data
from src.a_prep.feature_engineering import feature_engineering


@pytest.fixture(scope="module")
def engineered_data():
    """Load, clean and engineer the dataset once."""
    raw_data = load_data()
    cleaned = clean_data(raw_data)
    return feature_engineering(cleaned)


@pytest.fixture(scope="module")
def cleaned_data():
    """Provide cleaned data for comparison with engineered data."""
    raw_data = load_data()
    return clean_data(raw_data)


# 1. EXPECTED FEATURES
def test_expected_engineered_features(engineered_data):

    expected_features = [
        "Core Services Score",
        "Add-on Services Score",
        "Revenue per Tenure",
        "Months Until Expiry",
        "Zip Code Region",
        "Age Category",
        "Referral Category",
        "Population Category",
        "Tenure Category",
        "Months Until Expiry Category",
    ]

    assert set(expected_features).issubset(engineered_data.columns)


# 2. CORE SERVICES SCORE
def test_core_services_score(engineered_data):

    assert engineered_data["Core Services Score"].between(0, 2).all()


# 3. ADD-ON SERVICES SCORE
def test_add_on_services_score(engineered_data):

    assert engineered_data["Add-on Services Score"].between(0, 9).all()


# 4. REVENUE PER TENURE
def test_revenue_per_tenure(engineered_data, cleaned_data):

    valid_rows = cleaned_data["Tenure in Months"] > 0

    expected = (
        cleaned_data.loc[valid_rows, "Total Revenue"]
        / cleaned_data.loc[valid_rows, "Tenure in Months"]
    )

    actual = engineered_data.loc[valid_rows, "Revenue per Tenure"]

    assert np.isclose(actual, expected).all()


# 5. MONTHS UNTIL EXPIRY
def test_months_until_expiry(engineered_data, cleaned_data):

    contract_duration = {
        "Month-to-Month": 1,
        "One Year": 12,
        "Two Year": 24,
    }

    duration = cleaned_data["Contract"].map(contract_duration)
    remainder = cleaned_data["Tenure in Months"] % duration

    expected = duration - remainder
    expected.loc[remainder == 0] = 0

    actual = engineered_data["Months Until Expiry"]

    assert np.array_equal(actual.to_numpy(), expected.to_numpy())


# 6. ZIP CODE RECLASSIFICATION
def test_zip_code_region(engineered_data, cleaned_data):

    expected = cleaned_data["Zip Code"].str[:2].astype(str)

    actual = engineered_data["Zip Code Region"]

    assert (actual == expected).all()

    assert "Zip Code" not in engineered_data.columns


# 7. AGE CATEGORY
def test_age_category(engineered_data):

    assert engineered_data["Age Category"].isin([0, 1, 2]).all()


# 8. REFERRAL CATEGORY
def test_referral_category(engineered_data):

    assert engineered_data["Referral Category"].isin([0, 1, 2]).all()


# 9. POPULATION CATEGORY
def test_population_category(engineered_data):

    assert engineered_data["Population Category"].isin([0, 1, 2]).all()


# 10. TENURE CATEGORY
def test_tenure_category(engineered_data):

    assert engineered_data["Tenure Category"].isin([0, 1, 2]).all()


# 11. MONTHS UNTIL EXPIRY CATEGORY
def test_months_until_expiry_category(engineered_data):

    assert engineered_data["Months Until Expiry Category"].isin([0, 1, 2, 3]).all()
