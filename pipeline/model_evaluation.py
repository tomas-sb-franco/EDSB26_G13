"""
MODEL EVALUATION
================

Compare Precision-Recall curves and classification
thresholds for selected models.

Training:   70%
Validation: 15%
Test:       Not used

Feature set: KEEP_AND_MAYBE
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn import metrics

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    SPLIT_DATA_DIR,
    NUMERICAL_FEATURES_DIR,
    REPORTS_DIR,
    MODEL_CONFIGS,
)

from pipeline.modeling import preprocess_model


MODELS_TO_EVALUATE = [
    "HistGradientBoosting",
    "Logistic Regression",
    "Random Forest",
]

THRESHOLDS = np.linspace(0.10, 0.90, 81)


def evaluate_thresholds(y_true, probabilities):
    """Calculate classification metrics for each threshold."""

    results = []

    for threshold in THRESHOLDS:

        predictions = (probabilities >= threshold).astype(int)

        results.append({
            "threshold": round(float(threshold), 3),
            "precision": metrics.precision_score(
                y_true, predictions, zero_division=0
            ),
            "recall": metrics.recall_score(
                y_true, predictions, zero_division=0
            ),
            "f1": metrics.f1_score(
                y_true, predictions, zero_division=0
            ),
            "accuracy": metrics.accuracy_score(
                y_true, predictions
            ),
            "balanced_accuracy": metrics.balanced_accuracy_score(
                y_true, predictions
            ),
        })

    return pd.DataFrame(results)


def model_evaluation():

    # 1. Load training and validation data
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

    # Target must be binary: 0 = no churn, 1 = churn
    if not set(y_train.unique()).issubset({0, 1}):
        raise ValueError("The target must be encoded as 0 and 1.")

    if not set(y_validation.unique()).issubset({0, 1}):
        raise ValueError("The target must be encoded as 0 and 1.")

    # 2. Load feature selection
    fs_summary = pd.read_csv(
        NUMERICAL_FEATURES_DIR / "feature_selection_summary.csv",
        sep=";"
    )

    features = fs_summary.loc[
        fs_summary["What to do?"].isin(
            ["KEEP", "TRY WITH AND WITHOUT"]
        ),
        "Predictor"
    ].tolist()

    x_train_selected = x_train[features].copy()
    x_validation_selected = x_validation[features].copy()

    # 3. Output directory
    output_dir = REPORTS_DIR / "model_evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    all_thresholds = []
    summary = []

    # 4. Prepare Precision-Recall figure
    fig_pr, ax_pr = plt.subplots(figsize=(9, 6))

    baseline = y_validation.mean()

    ax_pr.axhline(
        baseline,
        linestyle="--",
        color="gray",
        label=f"Baseline (AP = {baseline:.3f})"
    )

    # 5. Evaluate selected models
    for model_name in MODELS_TO_EVALUATE:

        print(f"\nEvaluating: {model_name}")

        # Fit preprocessing using training data only
        x_tr, x_val = preprocess_model(
            x_train_selected.copy(),
            x_validation_selected.copy(),
            model_name
        )

        # Fit model with current MODEL_CONFIGS parameters
        model_config = MODEL_CONFIGS[model_name]

        model = model_config["class"](
            **model_config["params"]
        )

        model.fit(x_tr, y_train)

        # Predicted probabilities for churn = 1
        positive_class_index = list(
            model.classes_
        ).index(1)

        probabilities = model.predict_proba(x_val)[
            :, positive_class_index
        ]

        # 6. Precision-Recall curve
        precision, recall, _ = metrics.precision_recall_curve(
            y_validation,
            probabilities
        )

        pr_auc = metrics.average_precision_score(
            y_validation,
            probabilities
        )

        roc_auc = metrics.roc_auc_score(
            y_validation,
            probabilities
        )

        ax_pr.plot(
            recall,
            precision,
            linewidth=2,
            label=f"{model_name} (AP = {pr_auc:.3f})"
        )

        # 7. Evaluate thresholds
        threshold_results = evaluate_thresholds(
            y_validation,
            probabilities
        )

        threshold_results.insert(
            0, "model", model_name
        )

        all_thresholds.append(threshold_results)

        # Identify threshold with highest F1
        best_index = threshold_results["f1"].idxmax()
        best_row = threshold_results.loc[best_index]

        # F1 with standard threshold 0.5
        default_row = threshold_results.loc[
            np.isclose(
                threshold_results["threshold"], 0.5
            )
        ].iloc[0]

        summary.append({
            "model": model_name,
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "f1_default": default_row["f1"],
            "precision_default": default_row["precision"],
            "recall_default": default_row["recall"],
            "best_threshold_f1": best_row["threshold"],
            "best_f1": best_row["f1"],
            "precision_best_f1": best_row["precision"],
            "recall_best_f1": best_row["recall"],
        })

        # 8. Threshold chart for this model
        fig, ax = plt.subplots(figsize=(9, 5))

        for metric_name in ["precision", "recall", "f1"]:
            ax.plot(
                threshold_results["threshold"],
                threshold_results[metric_name],
                label=metric_name.capitalize(),
                linewidth=2,
            )

        ax.axvline(
            0.5,
            color="gray",
            linestyle="--",
            label="Default threshold = 0.5"
        )

        ax.axvline(
            best_row["threshold"],
            color="black",
            linestyle=":",
            label=f"Best F1 threshold = {best_row['threshold']:.2f}"
        )

        ax.set_title(f"Threshold Analysis - {model_name}")
        ax.set_xlabel("Classification Threshold")
        ax.set_ylabel("Score")
        ax.set_ylim(0, 1.05)
        ax.legend()
        ax.grid(alpha=0.3)

        fig.tight_layout()

        model_id = (
            model_name.lower()
            .replace(" ", "_")
            .replace("-", "_")
        )

        fig.savefig(
            output_dir / f"{model_id}_thresholds.png",
            dpi=150,
            bbox_inches="tight"
        )

        plt.close(fig)

    # 9. Save Precision-Recall figure
    ax_pr.set_title("Precision-Recall Curves - Validation")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_xlim(0, 1)
    ax_pr.set_ylim(0, 1.05)
    ax_pr.legend()
    ax_pr.grid(alpha=0.3)

    fig_pr.tight_layout()

    fig_pr.savefig(
        output_dir / "precision_recall_curves.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig_pr)

    # 10. Save all threshold results
    threshold_comparison = pd.concat(
        all_thresholds,
        ignore_index=True
    )

    threshold_comparison.to_csv(
        output_dir / "threshold_comparison.csv",
        sep=";",
        index=False
    )

    # 11. Save model summary
    summary_df = pd.DataFrame(summary)

    summary_df = summary_df.sort_values(
        "best_f1",
        ascending=False
    )

    summary_df.to_csv(
        output_dir / "threshold_summary.csv",
        sep=";",
        index=False
    )

    # 12. Display results
    print("\nModel Evaluation Completed.")
    print("\nThreshold Summary:")

    print(
        summary_df.round(3).to_string(index=False)
    )

    return summary_df, threshold_comparison


if __name__ == "__main__":
    model_evaluation()