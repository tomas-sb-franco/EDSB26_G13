from pathlib import Path

from src.g_analytics.confusion_matrix import plot_confusion_matrix
from src.g_analytics.roc_curve import plot_roc_curve
from src.g_analytics.pr_curve import plot_pr_curve
from src.g_analytics.feature_importance import plot_feature_importance
from src.g_analytics.load_model_analytics import load_model_analytics
from src.z_config.dir import (
    FINAL_MODEL_ARTIFACTS_DIR,
    BEST_MODEL_ARTIFACTS_DIR,
    REPORTS_MODEL_ANALYTICS_DIR,
)

# --------------------------------------------------
# Load Analytics
# --------------------------------------------------

analytics_final = load_model_analytics(FINAL_MODEL_ARTIFACTS_DIR / "analytics.joblib")
analytics_best = load_model_analytics(BEST_MODEL_ARTIFACTS_DIR / "analytics.joblib")


# --------------------------------------------------
# Create Output Directories
# --------------------------------------------------

best_model_dir = REPORTS_MODEL_ANALYTICS_DIR / "best_model"
final_model_dir = REPORTS_MODEL_ANALYTICS_DIR / "final_model"
all_model_classes_dir = REPORTS_MODEL_ANALYTICS_DIR / "all_model_classes"

best_model_dir.mkdir(parents=True, exist_ok=True)
final_model_dir.mkdir(parents=True, exist_ok=True)
all_model_classes_dir.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Best Model
# --------------------------------------------------

y_true_best = analytics_best["y_val"]
y_proba_best = analytics_best["y_val_proba"]
threshold_best = analytics_best["threshold"]

y_pred_best = (y_proba_best >= threshold_best).astype(int)


# --------------------------------------------------
# Final Model
# --------------------------------------------------

y_true_final = analytics_final["y_test"]
y_proba_final = analytics_final["y_test_proba"]
threshold_final = analytics_final["threshold"]

y_pred_final = (y_proba_final >= threshold_final).astype(int)


# --------------------------------------------------
# Confusion Matrix
# --------------------------------------------------

plot_confusion_matrix(
    y_true_best,
    y_pred_best,
    best_model_dir / "confusion_matrix.png",
)

plot_confusion_matrix(
    y_true_final,
    y_pred_final,
    final_model_dir / "confusion_matrix.png",
)


# --------------------------------------------------
# ROC Curve
# --------------------------------------------------

plot_roc_curve(
    y_true_best,
    y_proba_best,
    best_model_dir / "roc_curve.png",
)

plot_roc_curve(
    y_true_final,
    y_proba_final,
    final_model_dir / "roc_curve.png",
)


# --------------------------------------------------
# Precision Recall Curve
# --------------------------------------------------

plot_pr_curve(
    y_true_best,
    y_proba_best,
    best_model_dir / "pr_curve.png",
)

plot_pr_curve(
    y_true_final,
    y_proba_final,
    final_model_dir / "pr_curve.png",
)


# --------------------------------------------------
# Feature Importance
# --------------------------------------------------

if "model" in analytics_final and "feature_names" in analytics_final:

    plot_feature_importance(
        fitted_model=analytics_final["model"],
        feature_names=analytics_final["feature_names"],
        output_path=(final_model_dir / "feature_importance.png"),
    )
