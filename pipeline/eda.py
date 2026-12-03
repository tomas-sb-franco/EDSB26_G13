from pathlib import Path
import sys

# Get the parent directory of the current file's parent directory (i.e., the project root)
# Not mandatory, but useful for using play button in VSCode
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.b_eda.profiling_data import profile_data
from src.a_prep.loading_data import load_data
from src.a_prep.cleaning_data import clean_data
from src.a_prep.feature_engineering import feature_engineering


def eda():
    """
    Orchestrates the exploratory data analysis (EDA) step. Loads, cleans, and profiles the data.
    """

    # Load data
    print("Loading data...")
    df_merged = load_data()

    # Clean data
    print("Cleaning data...")
    df_cleaned = clean_data(df_merged)

    # Feature engineering
    print("Applying feature engineering...")
    df_engineered = feature_engineering(df_cleaned)

    # Profile the merged, cleaned and engineered data
    profile_data(df_merged, "merged")
    print("Profile generated for merged data.")

    profile_data(df_cleaned, "cleaned")
    print("Profile generated for cleaned data.")

    profile_data(df_engineered, "engineered")
    print("Profile generated for feature-engineered data.")


if __name__ == "__main__":
    eda()
