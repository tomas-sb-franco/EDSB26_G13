
"""
MODEL FEATURE IMPORTANCE
========================

Permutation Feature Importance + SHAP.

Uses:
- Training and validation datasets
- Model configurations
- Feature selection results
- Best tuning results, when available

Explains original features, before preprocessing.
"""

from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    SPLIT_DATA_DIR,
    NUMERICAL_FEATURES_DIR,
    REPORTS_DIR,
    BEST_MODEL_DIR,
    MODEL_CONFIGS,
    MODEL_PREPROCESSING,
    MODELS_TO_EXPLAIN,
    RANDOM_SEED,
)

from pipeline.tuning import ModelPreprocessor


# Analysis settings
PFI_REPEATS = 5
SHAP_BACKGROUND_SIZE = 40
SHAP_EXPLAIN_SIZE = 30

OUTPUT_DIR = REPORTS_DIR / "feature_importance"
TUNING_DIR = REPORTS_DIR / "tuning"


def load_data():
    x_train = pd.read_csv(
        SPLIT_DATA_DIR / "Telco_customer_X_train.csv",
        sep=";"
    )
    y_train = pd.read_csv(
        SPLIT_DATA_DIR / "Telco_customer_y_train.csv",
        sep=";"
    ).squeeze("columns")

    x_validation = pd.read_csv(
        SPLIT_DATA_DIR / "Telco_customer_X_validation.csv",
        sep=";"
    )
    y_validation = pd.read_csv(
        SPLIT_DATA_DIR / "Telco_customer_y_validation.csv",
        sep=";"
    ).squeeze("columns")

    return x_train, y_train, x_validation, y_validation


def get_feature_sets(x_train):
    summary = pd.read_csv(
        NUMERICAL_FEATURES_DIR / "feature_selection_summary.csv",
        sep=";"
    )

    keep = summary.loc[
        summary["What to do?"] == "KEEP",
        "Predictor"
    ].tolist()

    maybe = summary.loc[
        summary["What to do?"] == "TRY WITH AND WITHOUT",
        "Predictor"
    ].tolist()

    return {
        "ALL_FEATURES": x_train.columns.tolist(),
        "KEEP_ONLY": keep,
        "KEEP_AND_MAYBE": keep + maybe,
    }


def get_model_setup(model_name, feature_sets):
    """
    Prefer the best ROC-AUC tuning result across
    available feature sets.

    Fallback: best modeling JSON, then MODEL_CONFIGS.
    """

    model_config = MODEL_CONFIGS[model_name]

    params = model_config["params"].copy()
    feature_set = "ALL_FEATURES"
    source = "MODEL_CONFIGS"

    model_id = (
        model_name.lower()
        .replace(" ", "_")
        .replace("-", "_")
    )

    tuning_files = list(
        TUNING_DIR.glob(f"{model_id}_*_roc_auc.json")
    ) if TUNING_DIR.exists() else []

    candidates = []

    for path in tuning_files:
        with open(path, encoding="utf-8") as f:
            result = json.load(f)

        if result.get("feature_set") not in feature_sets:
            continue

        candidates.append(result)

    if candidates:
        best = max(
            candidates,
            key=lambda x: x["cv_roc_auc"]
        )

        feature_set = best["feature_set"]
        params.update(best["best_params"])
        source = "TUNING"

    else:
        best_path = (
            BEST_MODEL_DIR / f"{model_name}_best.json"
        )

        if best_path.exists():
            with open(best_path, encoding="utf-8") as f:
                best = json.load(f)

            if best.get("feature_set") in feature_sets:
                feature_set = best["feature_set"]

            params.update(best.get("hyperparameters", {}))
            source = "BEST_MODEL_JSON"

    return {
        "feature_set": feature_set,
        "features": feature_sets[feature_set],
        "params": params,
        "source": source,
        "model_class": model_config["class"],
    }


def build_pipeline(model_name, setup):
    model = setup["model_class"](**setup["params"])

    return Pipeline([
        (
            "preprocessing",
            ModelPreprocessor(
                preprocessing=MODEL_PREPROCESSING[model_name]
            ),
        ),
        ("model", model),
    ])


def save_importance_plot(df, value_col, title, path):
    df = df.nlargest(20, value_col)
    df = df.sort_values(value_col)

    plt.figure(figsize=(10, max(5, len(df) * 0.35)))

    plt.barh(df["feature"], df[value_col])

    plt.xlabel(value_col)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def explain_model(
    model_name,
    x_train,
    y_train,
    x_validation,
    y_validation,
    feature_sets,
):
    setup = get_model_setup(model_name, feature_sets)

    features = setup["features"]

    X_train = x_train[features].copy()
    X_val = x_validation[features].copy()

    print(f"\nModel: {model_name}")
    print(f"Feature set: {setup['feature_set']}")
    print(f"Configuration source: {setup['source']}")
    print(f"Number of features: {len(features)}")

    pipeline = build_pipeline(model_name, setup)
    pipeline.fit(X_train, y_train)

    # Binary classification: column corresponding to churn=1
    classes = pipeline.named_steps["model"].classes_

    if 1 not in classes:
        raise ValueError(
            f"{model_name}: expected churn class 1."
        )

    positive_class_index = list(classes).index(1)

    def predict_churn(data):
        if isinstance(data, pd.DataFrame):
            df = data.copy()
            df = df[features]
        else:
            df = pd.DataFrame(data, columns=features)

        # Restore numeric columns after SHAP masking
        for col in features:
            if pd.api.types.is_numeric_dtype(X_train[col]):
                df[col] = pd.to_numeric(df[col])

        probabilities = pipeline.predict_proba(df)

        return probabilities[:, positive_class_index]

    model_dir = OUTPUT_DIR / (
        model_name.lower()
        .replace(" ", "_")
        .replace("-", "_")
    )
    model_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------
    # 1. Permutation Feature Importance
    # ---------------------------------------
    print("Calculating Permutation Importance...")

    pfi = permutation_importance(
        pipeline,
        X_val,
        y_validation,
        scoring="roc_auc",
        n_repeats=PFI_REPEATS,
        random_state=RANDOM_SEED,
        n_jobs=1,
    )

    pfi_df = pd.DataFrame({
        "model": model_name,
        "feature_set": setup["feature_set"],
        "feature": features,
        "pfi_mean": pfi.importances_mean,
        "pfi_std": pfi.importances_std,
    }).sort_values("pfi_mean", ascending=False)

    pfi_df.to_csv(
        model_dir / "permutation_importance.csv",
        sep=";",
        index=False,
    )

    save_importance_plot(
        pfi_df,
        "pfi_mean",
        f"{model_name} - Permutation Importance",
        model_dir / "permutation_importance.png",
    )

    # ---------------------------------------
    # 2. SHAP
    # ---------------------------------------
    print("Calculating SHAP values...")

    # Use the fitted preprocessing from the model pipeline
    preprocessor = pipeline.named_steps["preprocessing"]
    model = pipeline.named_steps["model"]

    # Transform data using the original fitted preprocessing
    X_train_encoded = preprocessor.transform(X_train)
    X_val_encoded = preprocessor.transform(X_val)

    # Ensure DataFrame format
    if not isinstance(X_train_encoded, pd.DataFrame):
        raise TypeError("Preprocessing must return a DataFrame.")

    if not isinstance(X_val_encoded, pd.DataFrame):
        raise TypeError("Preprocessing must return a DataFrame.")

    background = X_train_encoded.sample(
        n=min(SHAP_BACKGROUND_SIZE, len(X_train_encoded)),
        random_state=RANDOM_SEED,
    )

    X_explain = X_val_encoded.sample(
        n=min(SHAP_EXPLAIN_SIZE, len(X_val_encoded)),
        random_state=RANDOM_SEED,
    )

    positive_class_index = list(model.classes_).index(1)

    def predict_encoded(data):
        df = pd.DataFrame(
            data,
            columns=X_train_encoded.columns
        )

        return model.predict_proba(df)[:, positive_class_index]


    explainer = shap.Explainer(
        predict_encoded,
        background,
        algorithm="permutation",
    )

    shap_values = explainer(
        X_explain,
        max_evals=2 * X_explain.shape[1] + 1,
    )

    # Aggregate encoded features back to original features
    encoded_columns = X_explain.columns.tolist()

    feature_mapping = {}

    for col in encoded_columns:
        if col in features:
            feature_mapping[col] = col
        else:
            matches = [
                original
                for original in features
                if col.startswith(original + "_")
            ]

            if not matches:
                raise ValueError(
                    f"Cannot map encoded column '{col}' "
                    "to an original feature."
                )

            feature_mapping[col] = max(matches, key=len)


    shap_array = np.asarray(shap_values.values)

    # Aggregate SHAP contributions before taking absolute values
    mean_abs_shap = np.array([
        np.abs(
            shap_array[
                :,
                [
                    i for i, col in enumerate(encoded_columns)
                    if feature_mapping[col] == feature
                ]
            ].sum(axis=1)
        ).mean()
        for feature in features
    ])

    shap_df = pd.DataFrame({
        "model": model_name,
        "feature_set": setup["feature_set"],
        "feature": features,
        "mean_abs_shap": mean_abs_shap,
    }).sort_values("mean_abs_shap", ascending=False)

    shap_df.to_csv(
        model_dir / "shap_importance.csv",
        sep=";",
        index=False,
    )

    save_importance_plot(
        shap_df,
        "mean_abs_shap",
        f"{model_name} - Mean Absolute SHAP",
        model_dir / "shap_importance.png",
    )

    # ---------------------------------------
    # 3. Combined results
    # ---------------------------------------
    combined = pfi_df.merge(
        shap_df[
            ["feature", "mean_abs_shap"]
        ],
        on="feature",
        how="left",
    )

    combined["roc_auc_validation"] = roc_auc_score(
        y_validation,
        predict_churn(X_val),
    )

    combined["configuration_source"] = setup["source"]

    combined.to_csv(
        model_dir / "feature_importance_combined.csv",
        sep=";",
        index=False,
    )

    with open(
        model_dir / "configuration.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            {
                "model": model_name,
                "feature_set": setup["feature_set"],
                "features": features,
                "params": setup["params"],
                "source": setup["source"],
                "pfi_repeats": PFI_REPEATS,
                "shap_background_size": len(background),
                "shap_explain_size": len(X_explain),
            },
            f,
            indent=4,
            ensure_ascii=False,
            default=str,
        )

    print("Analysis completed.")

    return combined


def feature_importance():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    (
        x_train,
        y_train,
        x_validation,
        y_validation,
    ) = load_data()

    feature_sets = get_feature_sets(x_train)

    all_results = []

    for model_name in MODELS_TO_EXPLAIN:
        # Dummy baseline has no meaningful feature importance
        if model_name == "Baseline (base rate)":
            continue

        result = explain_model(
            model_name,
            x_train,
            y_train,
            x_validation,
            y_validation,
            feature_sets,
        )

        all_results.append(result)

    if not all_results:
        raise ValueError("No models were analysed.")

    final_results = pd.concat(
        all_results,
        ignore_index=True,
    )

    final_results.to_csv(
        OUTPUT_DIR / "all_models_feature_importance.csv",
        sep=";",
        index=False,
    )

    print("\nFeature importance analysis completed.")

    return final_results


if __name__ == "__main__":
    feature_importance()
