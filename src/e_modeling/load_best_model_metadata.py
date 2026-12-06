import json

from src.z_config.dir import BEST_MODEL_ARTIFACTS_DIR


def load_best_model_metadata() -> dict:
    """
    Load metadata from the globally selected best model.

    Returns:
        dict: Metadata stored in BEST_MODEL_ARTIFACTS_DIR/metadata.json

    Raises:
        FileNotFoundError:
            If the metadata file does not exist.

        ValueError:
            If the metadata file is invalid.
    """

    metadata_path = BEST_MODEL_ARTIFACTS_DIR / "metadata.json"

    if not metadata_path.exists():
        raise FileNotFoundError(f"Best model metadata not found: {metadata_path}")

    try:
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid metadata file: {metadata_path}") from e

    return metadata
