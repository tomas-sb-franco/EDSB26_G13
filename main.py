from pipeline.preprocessing import preprocessing
from pipeline.featuring import featuring
from src.b_eda.profiling_data import profile_data
from pipeline.feature_selection_ import feature_selection


def main():
    """
    Main function to orchestrate pipeline steps: preprocessing, feature selection and modeling.
    """
    # Call the preprocessing function to load, clean, and apply feature engineering to the data
    df = preprocessing()

    # # Call the eda function with the DataFrame returned from preprocessing (optional)
    # df = profile_data(df, "preprocessed")

    # Call the featuring function with the DataFrame returned from profiling
    # df = featuring()

    # Call the featuring function with the DataFrame returned from profiling
    df = feature_selection()


if __name__ == "__main__":
    main()
