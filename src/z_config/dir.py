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


# Other directories
REPORTS_DIR = REPO_ROOT / "reports"
MODELS_DIR = REPO_ROOT / "models"

# Artifacts directories
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
FEATURE_SELECTION_ARTIFACTS_DIR = ARTIFACTS_DIR / "feature_selection"
BEST_MODEL_ARTIFACTS_DIR = ARTIFACTS_DIR / "best_model"
FINAL_MODEL_ARTIFACTS_DIR = ARTIFACTS_DIR / "final_model"

if __name__ == "__main__":
    print("Repository root directory:", REPO_ROOT)
