import joblib

from pathlib import Path
import pandas as pd


# --------------------------------------------------
# Helper function to load model analytics artifacts
# --------------------------------------------------
def load_model_analytics(
    artifact_path: Path,
) -> dict:
    """
    Load a saved analytics artifact.
    """

    if not artifact_path.exists():
        raise FileNotFoundError(f"Analytics artifact not found: {artifact_path}")

    return joblib.load(artifact_path)


# --------------------------------------------------
# Helper function to get the latest model execution history
# --------------------------------------------------
def get_latest_models_history(df):
    """
    Keep latest record for each model/dataset combination.
    """

    df = df.copy()

    df["date"] = pd.to_datetime(df["date"])

    df = df.sort_values("date", ascending=False).drop_duplicates(
        subset=["model_name", "dataset"],
        keep="first",
    )

    return df
