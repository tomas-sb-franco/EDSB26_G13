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
from src.config import TARGET_COLUMN


def preprocessing():
    """
    Orchestrates the preprocessing steps: loading, cleaning, profiling, and feature engineering.
    """

    # Load data
    print("Loading data from raw data directory...")

    df_merged = load_data()

    print("Data loaded successfully.")

    # Clean data
    print("Cleaning data...")

    df_cleaned = clean_data(df_merged)

    print("Data cleaned successfully.")

    # Feature engineering (pre profiling)
    print("Applying feature engineering...")

    df_engineered = feature_engineering(df_cleaned)

    print("Feature engineering completed successfully.")

    # Print the first 5 rows of the engineered DataFrame
    print(df_engineered.head(5))
    df_engineered.info()

    # Split the data into training, validation, and test sets
    print("Splitting data into training, validation, and test sets...")

    x_train, x_test, y_train, y_test = split_data(df_engineered, target=TARGET_COLUMN)

    print("Data split completed successfully.")

    return df_engineered


if __name__ == "__main__":
    preprocessing()
