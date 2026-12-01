import joblib
from pathlib import Path

from src.z_config.dir import BEST_MODEL_ARTIFACTS_DIR

# Localização do modelo no projeto (ambiente de desenvolvimento)
local_model_path = BEST_MODEL_ARTIFACTS_DIR / "churn_model.joblib"

# Localização do modelo na raiz do Hugging Face Space
# parents[2] corresponde à raiz do projeto/Space
space_model_path = Path(__file__).resolve().parents[2] / "churn_model.joblib"


def load_model():
    """
    Load the trained model and its associated artifacts from the specified path.
    artifact:
        model: The trained machine learning model.
        fitted_transformations: Any fitted transformations (e.g., scalers, encoders) used during preprocessing.
        selected_features: The features selected during feature selection.
        metadata: Additional metadata related to the model (e.g., training parameters, performance metrics).
    """

    if space_model_path.exists():
        model_path = space_model_path
    else:
        model_path = local_model_path

    artifact = joblib.load(model_path)

    model = artifact["model"]
    pipeline = artifact["pipeline"]
    selected_features = artifact["selected_features"]
    metadata = artifact["metadata"]
    threshold = artifact["threshold"]  # Default threshold if not present

    return model, pipeline, selected_features, metadata, threshold


if __name__ == "__main__":

    model, pipeline, selected_features, metadata, threshold = load_model()

    print(f"Loaded model from {model_path}")
    print(f"\nPipeline: {pipeline}")
    print(f"\nSelected features: {selected_features}")
    print(f"\nMetadata: {metadata}")
    print(f"\nThreshold: {threshold}")
