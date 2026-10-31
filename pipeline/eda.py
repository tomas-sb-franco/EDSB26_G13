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

# from src.a_prep.feature_engineering import feature_engineering


def profiling(df=None):
    """
    Orchestrates the profiling step. Accepts any DataFrame.
    If no DataFrame is passed, it loads and cleans the default dataset.
    """

    # Load data if no DataFrame is provided
    if df is None:
        # Assuming you have a function to load the default dataset
        df = clean_data(load_data())
        # df = feature_engineering(clean_data(load_data()))  # Optional: Apply feature engineering if needed

    # Profile the cleaned data
    profile_data(df)

    print("Profile generated successfully.")


if __name__ == "__main__":
    profiling()
