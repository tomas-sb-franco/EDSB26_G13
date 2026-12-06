import shap

from src.z_config.shap import (
    SHAP_RANDOM_STATE,
    SHAP_TREE_MODELS,
    SHAP_PERMUTATION_CYCLES,
)


def build_shap_explainer(
    model,
    model_name: str,
    background,
    predict_function,
):
    """
    Select the most appropriate SHAP explainer automatically.
    """

    model_class = model.__class__.__name__

    # Tree-based models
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

            print(f"TreeExplainer unavailable for {model_name}: {error}")

            print("Using PermutationExplainer as fallback.")

    # Model-agnostic fallback
    masker = shap.maskers.Independent(background)

    explainer = shap.PermutationExplainer(
        predict_function,
        masker,
        seed=SHAP_RANDOM_STATE,
    )

    return explainer, "PermutationExplainer"


def calculate_shap_values(
    explainer,
    explainer_name: str,
    X_explain,
    model,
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

        shap_values = explainer(X_explain)

    # Identify the position of the churn class
    churn_index = list(model.classes_).index(1)

    # Handle SHAP versions returning a list of explanations
    if isinstance(shap_values, list):

        shap_values = shap_values[churn_index]

    # Handle multi-output explanations
    elif len(shap_values.values.shape) == 3:

        shap_values = shap_values[..., churn_index]

    return shap_values
