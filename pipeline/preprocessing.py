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

    x_train, x_val, x_test, y_train, y_val, y_test = split_data(
        df_engineered, target=TARGET_COLUMN
    )

    print("Data split completed successfully.")


if __name__ == "__main__":
    preprocessing()
