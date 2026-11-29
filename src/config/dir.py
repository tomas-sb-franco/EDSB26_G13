from pathlib import Path

# Define the base directory and repository root
REPO_ROOT = Path(__file__).resolve().parents[2]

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
CATEGORICAL_FEATURES_DIR = DATA_DIR / "a_categorical_features"  # ainda em teste
CORRELATION_DIR = DATA_DIR / "b_correlation"  # ainda em teste
NUMERICAL_FEATURES_DIR = DATA_DIR / "c_numerical_features"  # ainda em teste

# Other directories
REPORTS_DIR = REPO_ROOT / "reports"
BEST_MODEL_DIR = REPO_ROOT / "models" / "best_model"

if __name__ == "__main__":
    print("Repository root directory:", REPO_ROOT)
