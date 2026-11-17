
"""
MODEL EVALUATION AND CLASSIFICATION THRESHOLD OPTIMIZATION
=========================================================

This module evaluates customer churn prediction models using
ROC and Precision-Recall curves and identifies classification
thresholds that maximize the F1-score.

The objective is to compare model discrimination performance,
analyze the trade-off between precision and recall, and select
suitable classification thresholds for each model.


1. DATA SPLIT
-------------
The dataset is divided into:

    Training:   70%
    Validation: 15%
    Test:       15%

Models are fitted using the training dataset (70%) and
evaluated on the independent validation dataset (15%).


2. FEATURE SELECTION                                            pensar em colocar em config???
--------------------
Only the KEEP_AND_MAYBE feature set is evaluated.

Features are selected from:

    data/c_numerical_features/feature_selection_summary.csv   


3. MODEL CONFIGURATION AND TRAINING
-----------------------------------
The models to evaluate are defined in MODELS_TO_EVALUATE.

Model classes and hyperparameters are obtained from:

    MODEL_CONFIGS (src.config)

Each model is initialized with its configured
hyperparameters and fitted on the training dataset.


4. MODEL-SPECIFIC PREPROCESSING
------------------------------
Preprocessing is determined by:

MODEL_PREPROCESSING (src.config)

Three preprocessing modes are supported:

    FULL:
        - Outlier treatment using IQR-based bounds
        - Power transformation using Yeo-Johnson
        - Categorical encoding
        - Feature scaling

    ENCODING:
        - Categorical encoding only

    NONE:
        - No preprocessing


5. PREDICTED CHURN PROBABILITIES
--------------------------------
After training, each model generates churn
probabilities for the validation dataset using:

    predict_proba()

The probability associated with the positive class
(churn = 1) is extracted.

The target variable must be binary:

    0 = No churn
    1 = Churn

Both training and validation datasets must contain
observations from both classes.

These predicted probabilities are used to calculate
ROC curves, Precision-Recall curves and classification
metrics at different thresholds.


6. PRECISION-RECALL ANALYSIS
---------------------------
Precision-Recall curves are calculated for every
model using validation predictions.

The curves represent the relationship between:

    Precision:
        Proportion of predicted churn customers
        who actually churn.

    Recall:
        Proportion of actual churn customers
        correctly identified by the model.


7. ROC ANALYSIS
---------------
ROC curves are calculated for every model using
validation predictions.

The curves represent the relationship between:

    True Positive Rate (TPR)
    False Positive Rate (FPR)


8. CLASSIFICATION THRESHOLD EVALUATION          perceber melhor isto
--------------------------------------
Classification thresholds are evaluated between:

    Minimum: 0.10
    Maximum: 0.90
    Step:    0.01

This produces 81 candidate thresholds.

For each threshold, predicted churn probabilities
are converted into binary classifications:

    Predicted churn = 1 if probability >= threshold
    Predicted churn = 0 otherwise

    
9. OPTIMAL THRESHOLD SELECTION ADN VISUALIZATION
------------------------------------------------
For each model, the threshold that maximizes the
validation F1-score is identified and a threshold
analysis chart is generated showing:

    - Precision across thresholds
    - Recall across thresholds
    - F1-score across thresholds

10. OUTPUT FILES
----------------
Each execution creates a timestamped directory:

    reports/model_evaluation/<run_id>/

This preserves previous evaluation results.

The following outputs are generated:

    precision_recall_curves.png
        Comparison of Precision-Recall curves for
        all evaluated models, including AP scores.

    roc_curves.png
        Comparison of ROC curves for all evaluated
        models, including ROC-AUC scores.

    <model_name>_thresholds.png
        Individual threshold analysis showing
        precision, recall and F1-score.

    threshold_comparison.csv
        Classification metrics for every model
        and every evaluated threshold.

    threshold_summary.csv
        Model-level comparison containing ROC-AUC,
        AP, default-threshold metrics and optimal
        F1 thresholds.


13. METHODOLOGICAL CONSIDERATIONS
---------------------------------
Thresholds are optimized using the validation
dataset rather than cross-validation predictions.

The optimal thresholds identified in this module
are not automatically written to MODEL_THRESHOLDS
in src.config.


This module does not:

    - Perform hyperparameter tuning.
    - Perform cross-validation.
    - Compare different feature sets.
    - Evaluate models on the test dataset.
    - Automatically update MODEL_THRESHOLDS.
    - Export trained models for deployment.

"""

from pathlib import Path
from datetime import datetime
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


#########################################
# CONFIGURATION
#########################################

MODELS_TO_EVALUATE = [
    "HistGradientBoosting",
    "Logistic Regression",
    "Random Forest",
    "CatBoost",
    "LightGBM",
    "XGBoost",
]

THRESHOLDS = np.linspace(0.10, 0.90, 81)


#########################################
# THRESHOLD EVALUATION
#########################################

def evaluate_thresholds(y_true, probabilities):
    """Calculate classification metrics for each threshold."""

    results = []

    for threshold in THRESHOLDS:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        results.append({
            "threshold": round(float(threshold), 3),

            "precision": metrics.precision_score(
                y_true,
                predictions,
                zero_division=0
            ),

            "recall": metrics.recall_score(
                y_true,
                predictions,
                zero_division=0
            ),

            "f1": metrics.f1_score(
                y_true,
                predictions,
                zero_division=0
            ),

            "accuracy": metrics.accuracy_score(
                y_true,
                predictions
            ),

            "balanced_accuracy": metrics.balanced_accuracy_score(
                y_true,
                predictions
            ),
        })

    return pd.DataFrame(results)


#########################################
# MODEL EVALUATION
#########################################

def model_evaluation():

    #########################################
    # 1. LOAD TRAINING AND VALIDATION DATA
    #########################################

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

    # Binary target: 0 = no churn, 1 = churn
    if not set(y_train.unique()).issubset({0, 1}):
        raise ValueError(
            "The target must be encoded as 0 and 1."
        )

    if not set(y_validation.unique()).issubset({0, 1}):
        raise ValueError(
            "The target must be encoded as 0 and 1."
        )

    if y_train.nunique() != 2 or y_validation.nunique() != 2:
        raise ValueError(
            "Both training and validation must contain "
            "the two target classes."
        )

    #########################################
    # 2. LOAD FEATURE SELECTION
    #########################################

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

    x_validation_selected = (
        x_validation[features].copy()
    )

    #########################################
    # 3. CREATE UNIQUE OUTPUT DIRECTORY
    #########################################

    base_output_dir = (
        REPORTS_DIR / "model_evaluation"
    )

    base_output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Unique timestamp for each execution
    run_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_dir = base_output_dir / run_id

    # exist_ok=False prevents accidental reuse
    output_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    print(f"\nEvaluation run: {run_id}")
    print(f"Output directory: {output_dir}")
    print(f"Selected features: {len(features)}")

    #########################################
    # 4. INITIALIZE RESULTS AND FIGURES
    #########################################

    all_thresholds = []
    summary = []

    # Precision-Recall figure
    fig_pr, ax_pr = plt.subplots(
        figsize=(10, 7)
    )

    baseline_pr = y_validation.mean()

    ax_pr.axhline(
        baseline_pr,
        linestyle="--",
        color="gray",
        label=f"Baseline (prevalence = {baseline_pr:.3f})"
    )

    # ROC figure
    fig_roc, ax_roc = plt.subplots(
        figsize=(10, 7)
    )

    # ROC baseline: random classifier
    ax_roc.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Random classifier (AUC = 0.500)"
    )

    #########################################
    # 5. EVALUATE SELECTED MODELS
    #########################################

    for model_name in MODELS_TO_EVALUATE:

        print(f"\nEvaluating: {model_name}")

        if model_name not in MODEL_CONFIGS:
            raise ValueError(
                f"Model not found in MODEL_CONFIGS: {model_name}"
            )

        # Preprocessing fitted on training data only
        x_tr, x_val = preprocess_model(
            x_train_selected.copy(),
            x_validation_selected.copy(),
            model_name
        )

        #########################################
        # 5.1 FIT MODEL
        #########################################

        model_config = MODEL_CONFIGS[model_name]

        model = model_config["class"](
            **model_config["params"]
        )

        model.fit(x_tr, y_train)

        #########################################
        # 5.2 PREDICT PROBABILITIES
        #########################################

        positive_class_index = list(
            model.classes_
        ).index(1)

        probabilities = model.predict_proba(
            x_val
        )[:, positive_class_index]

        #########################################
        # 6. PRECISION-RECALL CURVE
        #########################################

        precision, recall, _ = (
            metrics.precision_recall_curve(
                y_validation,
                probabilities
            )
        )

        pr_auc = metrics.average_precision_score(
            y_validation,
            probabilities
        )

        ax_pr.plot(
            recall,
            precision,
            linewidth=2,
            label=f"{model_name} (AP = {pr_auc:.3f})"
        )

        #########################################
        # 7. ROC CURVE
        #########################################

        fpr, tpr, _ = metrics.roc_curve(
            y_validation,
            probabilities
        )

        roc_auc = metrics.roc_auc_score(
            y_validation,
            probabilities
        )

        ax_roc.plot(
            fpr,
            tpr,
            linewidth=2,
            label=f"{model_name} (AUC = {roc_auc:.3f})"
        )

        #########################################
        # 8. EVALUATE THRESHOLDS
        #########################################

        threshold_results = evaluate_thresholds(
            y_validation,
            probabilities
        )

        threshold_results.insert(
            0,
            "model",
            model_name
        )

        all_thresholds.append(
            threshold_results
        )

        # Threshold with highest F1
        best_index = (
            threshold_results["f1"].idxmax()
        )

        best_row = threshold_results.loc[
            best_index
        ]

        # Standard threshold = 0.5
        default_row = threshold_results.loc[
            np.isclose(
                threshold_results["threshold"],
                0.5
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

        #########################################
        # 9. THRESHOLD CHART
        #########################################

        fig, ax = plt.subplots(
            figsize=(9, 5)
        )

        for metric_name in [
            "precision",
            "recall",
            "f1"
        ]:

            ax.plot(
                threshold_results["threshold"],
                threshold_results[metric_name],
                label=metric_name.capitalize(),
                linewidth=2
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
            label=(
                "Best F1 threshold = "
                f"{best_row['threshold']:.2f}"
            )
        )

        ax.set_title(
            f"Threshold Analysis - {model_name}"
        )

        ax.set_xlabel(
            "Classification Threshold"
        )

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

        print(
            f"ROC-AUC: {roc_auc:.4f} | "
            f"AP: {pr_auc:.4f} | "
            f"Best F1: {best_row['f1']:.4f}"
        )

    #########################################
    # 10. SAVE PRECISION-RECALL CURVES
    #########################################

    ax_pr.set_title(
        "Precision-Recall Curves - Validation"
    )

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

    #########################################
    # 11. SAVE ROC CURVES
    #########################################

    ax_roc.set_title(
        "ROC Curves - Validation"
    )

    ax_roc.set_xlabel(
        "False Positive Rate"
    )

    ax_roc.set_ylabel(
        "True Positive Rate"
    )

    ax_roc.set_xlim(0, 1)
    ax_roc.set_ylim(0, 1.05)

    ax_roc.legend(
        loc="lower right"
    )

    ax_roc.grid(alpha=0.3)

    fig_roc.tight_layout()

    fig_roc.savefig(
        output_dir / "roc_curves.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig_roc)

    #########################################
    # 12. SAVE THRESHOLD COMPARISON
    #########################################

    threshold_comparison = pd.concat(
        all_thresholds,
        ignore_index=True
    )

    threshold_comparison.to_csv(
        output_dir / "threshold_comparison.csv",
        sep=";",
        index=False
    )

    #########################################
    # 13. SAVE MODEL SUMMARY
    #########################################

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

    #########################################
    # 14. DISPLAY RESULTS
    #########################################

    print("\nModel Evaluation Completed.")

    print("\nThreshold Summary:")

    print(
        summary_df.round(3).to_string(
            index=False
        )
    )

    print(f"\nResults saved to: {output_dir}")

    return summary_df, threshold_comparison


if __name__ == "__main__":
    model_evaluation()
