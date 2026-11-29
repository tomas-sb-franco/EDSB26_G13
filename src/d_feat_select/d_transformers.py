from src.c_transformers.outliers import fit_outliers, apply_outliers
from src.c_transformers.power_transformer import fit_skewness, apply_skewness
from src.c_transformers.scaling import fit_scaler, apply_scaler


def process_num_feat(X_train):
    """
    Preprocesses numerical features by applying outlier detection, skewness correction, and scaling.

    Args:
        X_train (pd.DataFrame): The training dataset containing numerical features.

    Returns:
        pd.DataFrame: The preprocessed training dataset.
    """

    # 1. Outlier Treatment
    outlier_bounds = fit_outliers(X_train)
    X_train_transformed = apply_outliers(X_train, outlier_bounds)

    # 2. Power Transformation
    skew_params = fit_skewness(X_train_transformed)
    X_train_transformed = apply_skewness(X_train_transformed, skew_params)

    # 3. Scaling
    scaler, scaled_cols = fit_scaler(X_train_transformed)
    X_train_transformed = apply_scaler(X_train_transformed, scaler, scaled_cols)

    return X_train_transformed
