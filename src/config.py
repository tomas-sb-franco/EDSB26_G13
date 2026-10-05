from pathlib import Path

# Define the base directory and repository root
SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent

# Define the data directories
DATA_DIR = REPO_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
MERGED_DATA_DIR = DATA_DIR / "merged"
CLEANED_DATA_DIR = DATA_DIR / "cleaned"
ENGINEERED_DATA_DIR = DATA_DIR / "engineered"

# Other directories
REPORTS_DIR = REPO_ROOT / "reports"

# Type of data columns

NOMINAL_COLUMNS = [
    "City",
    "ZIP Code",
    "Offer",
    "Internet Type",
    "Contract Type",
    "Payment Method",
]

BINARY_COLUMNS = [
    "Married",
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
    "Female",
]

CONTINUOUS_COLUMNS = [
    "Avg Monthly Long Distance Charges",
    "Monthly Charge",
    "Total Charges",
    "Total Refunds",
    "Total Long Distance Charges",
    "Total Revenue",
    "Latitude",
    "Longitude",
]

INTEGER_COLUMNS = [
    "Age",
    "Number of Dependents",
    "Referral Count",
    "Tenure in Months",
    "Avg Monthly GB Download",
    "Total Extra Data Charges",
    "Customer Status",
    "CLTV",
    "Population",
]
