from pathlib import Path
import sys

# Get the parent directory of the current file's parent directory (i.e., the project root)
# Not mandatory, but useful for using play button in VSCode
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.z_config.transformers import (
    SKEW_THRESHOLD,
    CARDINALITY_THRESHOLD,
    ZERO_RATIO_THRESHOLD,
)
from src.z_config.dir import (
    SPLIT_DATA_DIR,
    REPORTS_DIR,
)
from src.c_transformers.power_transformer import fit_skewness, apply_skewness
from src.c_transformers.encoding import fit_encoder, apply_encoder
from src.c_transformers.scaling import fit_scaler, apply_scaler
import pandas as pd


from src.z_config.models import MODELS_SELECTED
from src.z_config.dir import SPLIT_DATA_DIR
from src.e_models.models import train_model


def featuring():
    "Orchestrates power transformation, feature encoding and scaling by applying various transformations to the input data."

    # Load the training dataset
    print("Loading training dataset for feature transformations...")

    x_train = pd.read_csv(SPLIT_DATA_DIR / "Telco_customer_x_train.csv", sep=";")
    x_validation = pd.read_csv(SPLIT_DATA_DIR / "Telco_customer_x_val.csv", sep=";")
    y_train = pd.read_csv(SPLIT_DATA_DIR / "Telco_customer_y_train.csv", sep=";")
    y_validation = pd.read_csv(SPLIT_DATA_DIR / "Telco_customer_y_val.csv", sep=";")

    # Power Transformation
    x_train_pwfit = fit_skewness(
        x_train,
        skew_threshold=SKEW_THRESHOLD,
        max_cardinality=CARDINALITY_THRESHOLD,
        max_zero_ratio=ZERO_RATIO_THRESHOLD,
    )

    x_validation_pwfit = fit_skewness(
        x_validation,
        skew_threshold=SKEW_THRESHOLD,
        max_cardinality=CARDINALITY_THRESHOLD,
        max_zero_ratio=ZERO_RATIO_THRESHOLD,
    )

    print("Power transformation fitted to training dataset.")

    x_train_pwtransf = apply_skewness(x_train, x_train_pwfit)
    x_validation_pwtransf = apply_skewness(x_validation, x_validation_pwfit)

    print("Power transformation applyed to training dataset.")

    # Feature Encoding
    encoder_xtrain_type, encoding_xtrain_cols = fit_encoder(x_train_pwtransf)
    encoder_xvalidation_type, encoding_xvalidation_cols = fit_encoder(
        x_validation_pwtransf
    )

    print("Feature encoding fitted to training dataset.")

    x_train_encoded = apply_encoder(
        x_train_pwtransf, encoder=encoder_xtrain_type, encoded_cols=encoding_xtrain_cols
    )
    x_validation_encoded = apply_encoder(
        x_validation_pwtransf,
        encoder=encoder_xvalidation_type,
        encoded_cols=encoding_xvalidation_cols,
    )

    print("Feature encoding applied to training dataset.")

    # Feature Scaling
    scaler_xtrain, scaled_cols_xtrain = fit_scaler(x_train_encoded)

    scaler_xvalidation, scaled_cols_xvalidation = fit_scaler(x_validation_encoded)

    print("Feature scaling fitted to training dataset.")

    x_train_scaled = apply_scaler(x_train_encoded, scaler_xtrain, scaled_cols_xtrain)

    x_validation_scaled = apply_scaler(
        x_validation_encoded, scaler_xvalidation, scaled_cols_xvalidation
    )

    print("Feature scaling applied to training dataset.")

    # Train and evaluate selected models
    all_results = []

    for model_name in MODELS_SELECTED:

        _, model_results = train_model(
            model_name=model_name,
            x_train=x_train_scaled,
            y_train=y_train,
            x_validation=x_validation_scaled,
            y_validation=y_validation,
        )

        all_results.append(model_results)

    results = pd.concat(all_results, ignore_index=True)

    # Save the model benchmark DataFrame to a CSV file
    # Define the path to the model benchmark data directory
    model_benchmark_path = REPORTS_DIR / "model_benchmark"

    model_benchmark_path.mkdir(
        parents=True, exist_ok=True
    )  # Ensure the model benchmark data directory exists

    benchmark_file = model_benchmark_path / "model_benchmark.csv"

    # If the benchmark file already exists, read it and append the new results to it
    if benchmark_file.exists():

        historical_results = pd.read_csv(
            benchmark_file,
            sep=";",
        )

        consolidated_results = pd.concat(
            [historical_results, results],
            ignore_index=True,
        )

    else:
        consolidated_results = results

    # Save the consolidated results to the benchmark file
    consolidated_results.to_csv(
        benchmark_file,
        sep=";",
        index=False,
    )

    print(
        results, "\n\nFeature transformations and model training have been completed."
    )


if __name__ == "__main__":
    featuring()
