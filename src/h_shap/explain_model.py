import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.f_inference.load_model import load_model
from src.e_modeling.model_pipeline import apply_model_pipeline

from src.z_config.dir import FINAL_MODEL_ARTIFACTS_DIR, REPORTS_SHAP_OUTPUT_DIR

from src.z_config.shap import (
    SHAP_RANDOM_STATE,
    SHAP_BACKGROUND_SIZE,
    SHAP_MAX_SAMPLES,
    SHAP_TREE_MODELS,
    SHAP_PERMUTATION_CYCLES,
    SHAP_ANALYSES,
    SHAP_MAX_FEATURES,
    SHAP_DEPENDENCE_FEATURES,
    SHAP_SAVE_PLOTS,
    SHAP_SAVE_CSV,
    SHAP_SHOW_PLOTS,
)

# ============================================================
# 1. DATA PREPARATION
# ============================================================


def _prepare_data(
    X: pd.DataFrame,
    fitted_steps: list,
    selected_features: list,
) -> pd.DataFrame:
    """
    Apply the fitted preprocessing pipeline to the selected features.
    """

    X = X[selected_features].copy()

    X_processed = apply_model_pipeline(
        X,
        fitted_steps,
    )

    if not isinstance(X_processed, pd.DataFrame):

        X_processed = pd.DataFrame(
            X_processed,
            columns=selected_features,
            index=X.index,
        )

    return X_processed


# ============================================================
# 2. MODEL PREDICTION FUNCTION
# ============================================================


def _predict_churn_probability(
    model,
    feature_names: list,
):
    """
    Return a prediction function for the probability of churn.

    Class 1 corresponds to Churned.
    """

    if not hasattr(model, "predict_proba"):
        raise TypeError("The selected model does not support predict_proba().")

    if not hasattr(model, "classes_"):
        raise AttributeError("The selected model does not expose classes_.")

    classes = list(model.classes_)

    if 1 not in classes:
        raise ValueError("Class 1 (Churned) was not found in model.classes_.")

    churn_index = classes.index(1)

    def predict_function(data):

        if isinstance(data, pd.DataFrame):
            X = data.copy()
        else:
            X = pd.DataFrame(
                data,
                columns=feature_names,
            )

        return model.predict_proba(X)[:, churn_index]

    return predict_function


# ============================================================
# 3. EXPLAINER SELECTION
# ============================================================


def _build_explainer(
    model,
    model_name: str,
    background: pd.DataFrame,
    predict_function,
):
    """
    Select the most appropriate SHAP explainer automatically.
    """

    model_class = model.__class__.__name__

    # --------------------------------------------------------
    # Tree-based models
    # --------------------------------------------------------

    if model_class in SHAP_TREE_MODELS:

        try:

            explainer = shap.TreeExplainer(
                model,
                data=background,
                feature_perturbation="interventional",
                model_output="probability",
            )

            return explainer, "TreeExplainer"

        except Exception as error:

            print(f"TreeExplainer unavailable for {model_name}: " f"{error}")

            print("Using PermutationExplainer as fallback.")

    # --------------------------------------------------------
    # Model-agnostic fallback
    # --------------------------------------------------------

    masker = shap.maskers.Independent(
        background,
    )

    explainer = shap.PermutationExplainer(
        predict_function,
        masker,
        seed=SHAP_RANDOM_STATE,
    )

    return explainer, "PermutationExplainer"


# ============================================================
# 4. SHAP VALUE CALCULATION
# ============================================================


def _calculate_shap_values(
    explainer,
    explainer_name: str,
    X_explain: pd.DataFrame,
):
    """
    Calculate SHAP values for the churn class.
    """

    if explainer_name == "PermutationExplainer":

        n_features = X_explain.shape[1]

        max_evals = SHAP_PERMUTATION_CYCLES * (2 * n_features + 1)

        shap_values = explainer(
            X_explain,
            max_evals=max_evals,
        )

    else:

        shap_values = explainer(
            X_explain,
        )

    # --------------------------------------------------------
    # Select positive class if SHAP returns multiple outputs
    # --------------------------------------------------------

    if len(shap_values.values.shape) == 3:

        shap_values = shap_values[..., 1]

    return shap_values


# ============================================================
# 5. GLOBAL FEATURE IMPORTANCE
# ============================================================


def _save_feature_importance(
    shap_values,
    output_dir,
):
    """
    Calculate and save global SHAP feature importance.
    """

    importance = np.abs(shap_values.values).mean(axis=0)

    importance_df = pd.DataFrame(
        {
            "feature": shap_values.feature_names,
            "mean_abs_shap": importance,
        }
    )

    importance_df = importance_df.sort_values(
        "mean_abs_shap",
        ascending=False,
    ).reset_index(drop=True)

    if SHAP_SAVE_CSV:

        importance_df.to_csv(
            output_dir / "shap_feature_importance.csv",
            index=False,
        )

    if SHAP_ANALYSES["feature_importance"]:

        shap.plots.bar(
            shap_values,
            max_display=SHAP_MAX_FEATURES,
            show=SHAP_SHOW_PLOTS,
        )

        if SHAP_SAVE_PLOTS:

            plt.savefig(
                output_dir / "shap_feature_importance.png",
                bbox_inches="tight",
                dpi=300,
            )

        plt.close()

    return importance_df


# ============================================================
# 6. BEESWARM PLOT
# ============================================================


def _save_beeswarm(
    shap_values,
    output_dir,
):
    """
    Save SHAP beeswarm summary plot.
    """

    if not SHAP_ANALYSES["beeswarm"]:
        return

    shap.plots.beeswarm(
        shap_values,
        max_display=SHAP_MAX_FEATURES,
        show=SHAP_SHOW_PLOTS,
    )

    if SHAP_SAVE_PLOTS:

        plt.savefig(
            output_dir / "shap_beeswarm.png",
            bbox_inches="tight",
            dpi=300,
        )

    plt.close()


# ============================================================
# 7. DEPENDENCE PLOTS
# ============================================================


def _save_dependence_plots(
    shap_values,
    importance_df,
    output_dir,
):
    """
    Save dependence plots for the most important features.
    """

    if not SHAP_ANALYSES["dependence"]:
        return

    top_features = importance_df["feature"].head(SHAP_DEPENDENCE_FEATURES).tolist()

    for feature in top_features:

        shap.plots.scatter(
            shap_values[:, feature],
            show=SHAP_SHOW_PLOTS,
        )

        if SHAP_SAVE_PLOTS:

            plt.savefig(
                output_dir / f"shap_dependence_{feature}.png",
                bbox_inches="tight",
                dpi=300,
            )

        plt.close()


# ============================================================
# 8. MAIN SHAP FUNCTION
# ============================================================


def explain_model(
    model,
    model_name: str,
    fitted_steps: list,
    selected_features: list,
    X_background: pd.DataFrame,
    X_test: pd.DataFrame,
    verbose: bool = False,
):
    """
    Explain the final trained model using SHAP.

    The model is explained on the test dataset.
    Background data comes from the final training dataset.
    """

    # --------------------------------------------------------
    # 1. Exclude baseline models
    # --------------------------------------------------------

    if model_name == "Baseline (base rate)":

        print(
            "SHAP analysis skipped: baseline models "
            "do not learn feature relationships."
        )

        return None

    # --------------------------------------------------------
    # 2. Create output directory
    # --------------------------------------------------------

    REPORTS_SHAP_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # 3. Prepare background and test data
    # --------------------------------------------------------

    X_background_processed = _prepare_data(
        X_background,
        fitted_steps,
        selected_features,
    )

    X_test_processed = _prepare_data(
        X_test,
        fitted_steps,
        selected_features,
    )

    # --------------------------------------------------------
    # 4. Sample background and test observations
    # --------------------------------------------------------

    X_background_processed = X_background_processed.sample(
        n=min(
            SHAP_BACKGROUND_SIZE,
            len(X_background_processed),
        ),
        random_state=SHAP_RANDOM_STATE,
    )

    X_test_processed = X_test_processed.sample(
        n=min(
            SHAP_MAX_SAMPLES,
            len(X_test_processed),
        ),
        random_state=SHAP_RANDOM_STATE,
    )

    # --------------------------------------------------------
    # 5. Create prediction function
    # --------------------------------------------------------

    predict_function = _predict_churn_probability(
        model,
        X_background_processed.columns.tolist(),
    )

    # --------------------------------------------------------
    # 6. Select explainer automatically
    # --------------------------------------------------------

    explainer, explainer_name = _build_explainer(
        model,
        model_name,
        X_background_processed,
        predict_function,
    )

    # --------------------------------------------------------
    # 7. Calculate SHAP values
    # --------------------------------------------------------

    shap_values = _calculate_shap_values(
        explainer,
        explainer_name,
        X_test_processed,
    )

    # --------------------------------------------------------
    # 8. Global feature importance
    # --------------------------------------------------------

    importance_df = _save_feature_importance(
        shap_values,
        REPORTS_SHAP_OUTPUT_DIR,
    )

    # --------------------------------------------------------
    # 9. Beeswarm plot
    # --------------------------------------------------------

    _save_beeswarm(
        shap_values,
        REPORTS_SHAP_OUTPUT_DIR,
    )

    # --------------------------------------------------------
    # 10. Dependence plots
    # --------------------------------------------------------

    _save_dependence_plots(
        shap_values,
        importance_df,
        REPORTS_SHAP_OUTPUT_DIR,
    )

    # --------------------------------------------------------
    # 11. Log summary
    # --------------------------------------------------------

    if verbose:

        print("\nSHAP analysis completed.")
        print(f"Model: {model_name}")
        print(f"Explainer: {explainer_name}")

        print("\nTop features:")

        print(importance_df.head(SHAP_MAX_FEATURES).to_string(index=False))

        print(f"\nOutputs saved to: {REPORTS_SHAP_OUTPUT_DIR}")

    return shap_values


# ============================================================
# 9. SHAP EXECUTION USING SAVED ARTIFACTS
# ============================================================


def run_shap_analysis(
    verbose: bool = True,
):
    """
    Load the final model and SHAP data artifact,
    then execute the SHAP analysis.
    """

    # --------------------------------------------------------
    # 1. Load final model
    # --------------------------------------------------------

    (
        model_name,
        model,
        fitted_steps,
        selected_features,
        metadata,
        threshold,
    ) = load_model()

    # --------------------------------------------------------
    # 2. Load SHAP data artifact
    # --------------------------------------------------------

    shap_data_path = FINAL_MODEL_ARTIFACTS_DIR / "shap_data.joblib"

    shap_data = joblib.load(shap_data_path)

    # --------------------------------------------------------
    # 3. Retrieve background and test data
    # --------------------------------------------------------

    X_background = shap_data["X_background"]
    X_test = shap_data["X_test"]

    # --------------------------------------------------------
    # 4. Run SHAP
    # --------------------------------------------------------

    return explain_model(
        model=model,
        model_name=model_name,
        fitted_steps=fitted_steps,
        selected_features=selected_features,
        X_background=X_background,
        X_test=X_test,
        verbose=verbose,
    )


if __name__ == "__main__":

    run_shap_analysis(
        verbose=True,
    )
