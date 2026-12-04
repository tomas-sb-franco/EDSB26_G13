import joblib

from pathlib import Path


def load_model_analytics(
    artifact_path: Path,
) -> dict:
    """
    Load a saved analytics artifact.
    """

    if not artifact_path.exists():
        raise FileNotFoundError(f"Analytics artifact not found: {artifact_path}")

    return joblib.load(artifact_path)
