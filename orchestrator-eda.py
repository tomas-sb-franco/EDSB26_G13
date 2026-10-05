from src.loading_data import load_data
from src.cleaning_data import clean_data
from src.profiling_data import profile_data
from src.feature_engineering import feature_engineering


def main():
    # Load data
    df_merged = load_data()

    print("Data loaded successfully.")

    # Clean data
    df_cleaned = clean_data(df_merged)

    print("Data cleaned successfully.")

    # Profile the cleaned data
    profile_data(df_cleaned)

    print("Profile generated successfully.")

    # Feature engineering (pre profiling)
    df_engineered = feature_engineering(df_cleaned)

    print("Feature engineering completed successfully.")

    # Print the first 5 rows of the cleaned DataFrame
    print(df_engineered.head(5))
    df_engineered.info()


if __name__ == "__main__":
    main()
