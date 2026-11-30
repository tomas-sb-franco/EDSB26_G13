from pathlib import Path
import sys

# Get the parent directory of the current file's parent directory (i.e., the project root)
# Not mandatory, but useful for using play button in VSCode
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.a_prep.loading_data import load_data
from src.a_prep.cleaning_data import clean_data
from src.a_prep.feature_engineering import feature_engineering
from src.a_prep.split_data import split_data


def preprocessing(verbose: bool = False):
    """
    Orchestrates the preprocessing steps: loading, cleaning, profiling, and feature engineering.
    """

    # Define target column name
    TARGET_COLUMN = "Customer Status"

    df_merged = load_data(verbose=verbose)

    df_cleaned = clean_data(df_merged, verbose=verbose)

    df_engineered = feature_engineering(df_cleaned, verbose=verbose)

    x_train, x_validation, x_test, y_train, y_validation, y_test = split_data(
        df_engineered, target=TARGET_COLUMN, verbose=verbose
    )

    return x_train, x_validation, x_test, y_train, y_validation, y_test


if __name__ == "__main__":
    preprocessing()
