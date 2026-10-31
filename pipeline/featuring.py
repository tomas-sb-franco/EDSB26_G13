from pathlib import Path
import sys

# Get the parent directory of the current file's parent directory (i.e., the project root)
# Not mandatory, but useful for using play button in VSCode
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.config import (
    SKEW_THRESHOLD,
    CARDINALITY_THRESHOLD,
    ZERO_RATIO_THRESHOLD,
    SPLIT_DATA_DIR,
)
from src.c_features.power_transformer import fit_skewness, apply_skewness
from src.c_features.encoding import fit_encoder, apply_encoder
from src.c_features.scaling import fit_scaler, apply_scaler
import pandas as pd


def featuring():
    "Orchestrates power transformation, feature encoding and scaling by applying various transformations to the input data."

    # Load the training dataset
    print("Loading training dataset for feature transformations...")

    x_train = pd.read_csv(SPLIT_DATA_DIR / "Telco_customer_x_train.csv", sep=";")

    # Power Transformation
    x_train_pwfit = fit_skewness(
        x_train,
        skew_threshold=SKEW_THRESHOLD,
        max_cardinality=CARDINALITY_THRESHOLD,
        max_zero_ratio=ZERO_RATIO_THRESHOLD,
    )

    print("Power transformation fitted to training dataset.")

    x_train_pwtransf = apply_skewness(x_train, x_train_pwfit)

    print("Power transformation applyed to training dataset.")

    # Feature Encoding
    encoder_type, encoding_cols = fit_encoder(x_train_pwtransf)

    print("Feature encoding fitted to training dataset.")

    x_train_encoded = apply_encoder(
        x_train_pwtransf, encoder=encoder_type, encoded_cols=encoding_cols
    )

    print("Feature encoding applied to training dataset.")

    # Feature Scaling
    scaler, scaled_cols = fit_scaler(x_train_encoded)

    print("Feature scaling fitted to training dataset.")

    x_train_scaled = apply_scaler(x_train_encoded, scaler, scaled_cols)

    print("Feature scaling applied to training dataset.")


if __name__ == "__main__":
    featuring()
