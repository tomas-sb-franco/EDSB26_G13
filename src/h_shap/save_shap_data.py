import joblib
import pandas as pd

from src.z_config.dir import FINAL_MODEL_ARTIFACTS_DIR


def save_shap_data(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    selected_features: list,
) -> None:
    """
    Save the datasets required for SHAP model explainability.

    Background data:
        Training + validation datasets.

    Data to explain:
        Held-out test dataset.

    Data is saved before model-specific transformations.
    The fitted model pipeline will be applied later during SHAP analysis.
    """

    # --------------------------------------------------
    # 1. Prepare background data (Train + Validation)
    # --------------------------------------------------

    X_background = pd.concat(
        [
            X_train[selected_features],
            X_val[selected_features],
        ],
        axis=0,
        ignore_index=True,
    )

    # --------------------------------------------------
    # 2. Prepare data to explain (Test)
    # --------------------------------------------------

    X_explain = X_test[selected_features].copy()

    # --------------------------------------------------
    # 3. Prepare SHAP artifact
    # --------------------------------------------------

    shap_data = {
        "X_background": X_background,
        "X_test": X_explain,
        "selected_features": selected_features,
    }

    # --------------------------------------------------
    # 4. Save SHAP artifact
    # --------------------------------------------------

    FINAL_MODEL_ARTIFACTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        shap_data,
        FINAL_MODEL_ARTIFACTS_DIR / "shap_data.joblib",
    )

    print("\nSHAP data saved successfully.")
    print(f"Background samples: {len(X_background)}")
    print(f"Test samples: {len(X_explain)}")
    print(f"Selected features: {len(selected_features)}")
