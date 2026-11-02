from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedKFold

# Define the base directory and repository root
SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent

# Define the data directories
DATA_DIR = REPO_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
MERGED_DATA_DIR = DATA_DIR / "merged"
CLEANED_DATA_DIR = DATA_DIR / "cleaned"
ENGINEERED_DATA_DIR = DATA_DIR / "engineered"
SPLIT_DATA_DIR = DATA_DIR / "split"
PWTRANSFORMED_DATA_DIR = DATA_DIR / "power_transformed"
ENCODED_DATA_DIR = DATA_DIR / "encoded"
SCALED_DATA_DIR = DATA_DIR / "scaled"
CATEGORICAL_FEATURES = DATA_DIR / "categorical_features"  # ainda em teste

# Other directories
REPORTS_DIR = REPO_ROOT / "reports"

# Define target column name
TARGET_COLUMN = "Customer Status"  # Set this to the actual target column name, e.g., "Customer Status"

# Define baseline parameters (used by transformer and outlier detection functions)
CARDINALITY_THRESHOLD = 25  # Exclude low-cardinality numerical features
ZERO_RATIO_THRESHOLD = 0.90  # Exclude zero-inflated features

# Define data transformer parameters for fitting function
SKEW_THRESHOLD = 0.75  # Applied to features with moderately high to severe skewness

# Define parameters for encoding
MAX_CARDINALITY = 10  # Maximum cardinality
MIN_FREQUENCY = 0.03  # Minimum frequency

# Define parameters for scaling
SCALER_TYPE = "standard"  # Scaler type: "standard", "minmax" or "robust".

# Define parameters for outlier detection
IQR_FACTOR = 1.5  # Interquartile range factor for outlier detection

# Type of data columns

NOMINAL_COLUMNS = [
    "City",
    "ZIP Code",
    "Offer",
    "Internet Type",
    "Contract",
    "Payment Method",
    "Zip Code Region",
]

ORDINAL_COLUMNS = [
    "Age Category",  # Feature engineered from Age column
    "Referral Category",  # Feature engineered from Number of Referrals column
    "Population Category",  # Feature engineered from Population column
    "Tenure Category",  # Feature engineered from Tenure in Months column
    "Months Until Expiry Category",  # Feature engineered from Months Until Expiry column
]

BINARY_COLUMNS = [
    "Married",
    "Dependents",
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
    "Female",
]

CONTINUOUS_COLUMNS = [
    "Avg Monthly Long Distance Charges",
    "Monthly Charge",
    "Total Charges",
    "Total Refunds",
    "Total Long Distance Charges",
    "Total Revenue",
]

INTEGER_COLUMNS = [
    "Age",
    "Number of Referrals",
    "Tenure in Months",
    "Avg Monthly GB Download",
    "Total Extra Data Charges",
    "CLTV",
    "Population",
    "Core Services Score",  # Feature engineered from the number of core services a customer has (Phone Service and Internet Service)
    "Add-on Services Score",  # Feature engineered from the number of add-on services a customer has (Online Security, Online Backup, etc)
    "Revenue per Tenure",  # Feature engineered from Total Revenue and Tenure in Months columns
    "Months Until Expiry",  # Feature engineered from Contract and Tenure in Months columns
]

# Types of data columns for feature slection


categorical_features = NOMINAL_COLUMNS + ORDINAL_COLUMNS

binary_features = BINARY_COLUMNS

# Define statistical fields for model evaluation
MODEL_STATS = [
    "date",
    "model",
    "dataset",
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
    "log_loss",
    "brier",
    "matthews_corrcoef",
    "note",
]


# We use K-Fold Cross-Validation with the default setting of 5 folds. This choice provides a good balance between computational efficiency and the reliability of the performance estimates.

# A fixed random seed is used to ensure reproducibility by keeping the data splits consistent across all experiments.

RANDOM_SEED = 42
FAST_MODE = False

np.random.seed(RANDOM_SEED)
print(f"Configured RANDOM_SEED={RANDOM_SEED} | FAST_MODE={FAST_MODE}")

skf = StratifiedKFold(n_splits = 5, random_state = RANDOM_SEED, shuffle = True)