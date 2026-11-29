from pipeline.preprocessing import preprocessing

# from pipeline.featuring import featuring
from src.b_eda.profiling_data import profile_data
from pipeline.feature_selection import feature_selection

# from pipeline.modeling import modeling
# from pipeline.tuning import tuning
# from pipeline.model_evaluation import model_evaluation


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

    # Call the featuring function with the DataFrame returned from preprocessing
    df = feature_selection()

    # Call the modeling function with the DataFrame returned from preprocessing
    # df = modeling()

    # Call the tuning function with the DataFrame returned from preprocessing to optimize models hyperparameters
    #  df = tuning()

    # Call the model_evaluation with the DataFrame returned from preprocessing and hyperparametrs optmized during tuning to
    # optimze threshold and crate AUC/ROC figures.
    # df = model_evaluation()

    # Call the app function
    #  ???


if __name__ == "__main__":
    main()
