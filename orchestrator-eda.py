from src.loading_data import load_data
from src.cleaning_data import clean_data
from src.profiling_data import profile_data


def main():
    # Load the data
    df_merged = load_data()

    print("Data loaded successfully.")

    # Clean the data
    df_cleaned = clean_data(df_merged)

    print("Data cleaned successfully.")

    # Profile the cleaned data
    profile_data(df_cleaned)

    print("Profile generated successfully.")

    # Print the first 5 rows of the cleaned DataFrame
    print(df_cleaned.head(5))


if __name__ == "__main__":
    main()
