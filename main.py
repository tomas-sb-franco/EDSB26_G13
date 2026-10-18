from pipeline.preprocessing import preprocessing
from pipeline.featuring import featuring
from pipeline.eda import profiling


def main():
    """
    Main function to orchestrate pipeline steps: preprocessing, feature selection and modeling.
    """
    # Call the preprocessing function to load, clean, and apply feature engineering to the data
    df = preprocessing()

    # # Call the profiling function with the DataFrame returned from preprocessing
    df = profiling(df)

    # Call the featuring function with the DataFrame returned from profiling
    df = featuring()


if __name__ == "__main__":
    main()
