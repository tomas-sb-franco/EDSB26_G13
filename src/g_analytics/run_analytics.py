from pathlib import Path
import joblib

from src.g_analytics.business_quadrants import plot_business_quadrants
from src.g_analytics.confusion_matrix import plot_confusion_matrix_comparison
from src.g_analytics.model_comparison_dashboard import plot_model_comparison_dashboard
from src.g_analytics.threshold_analysis import plot_threshold_analysis
from src.g_analytics.roc_curve import plot_roc_curve_comparison
from src.g_analytics.pr_curve import plot_pr_curve_comparison
from src.g_analytics.load_model_analytics import load_model_analytics
from src.g_analytics.roc_all_best_models import roc_all_best_models
from src.z_config.dir import (
    FINAL_MODEL_ARTIFACTS_DIR,
    BEST_MODEL_ARTIFACTS_DIR,
    MODELS_DIR,
    REPORTS_MODEL_ANALYTICS_DIR,
    REPORTS_MODEL_HISTORY_DIR,
    REPORTS_MODEL_ANALYTICS_DIR,
)


def load_all_best_model_analytics(
    models_dir: Path,
):
    """
    Load analytics.joblib from every model folder.
    """

    analytics = {}

    for model_folder in models_dir.iterdir():

        if not model_folder.is_dir():
            continue

        joblib_files = list(model_folder.glob("*_analytics.joblib"))

        if not joblib_files:
            continue

        analytics_artifact = joblib.load(joblib_files[0])

        analytics[analytics_artifact["model_name"]] = analytics_artifact

    return analytics


def run_analytics():

    # --------------------------------------------------
    # Load Analytics
    # --------------------------------------------------

    analytics_final = load_model_analytics(
        FINAL_MODEL_ARTIFACTS_DIR / "analytics.joblib"
    )
    analytics_best = load_model_analytics(BEST_MODEL_ARTIFACTS_DIR / "analytics.joblib")

    # --------------------------------------------------
    # Create Output Directories
    # --------------------------------------------------

    final_model_dir = REPORTS_MODEL_ANALYTICS_DIR / "final_model"
    all_model_classes_dir = REPORTS_MODEL_ANALYTICS_DIR / "all_model_classes"

    final_model_dir.mkdir(parents=True, exist_ok=True)
    all_model_classes_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # Best Model
    # --------------------------------------------------

    model_name_best = analytics_best["model_name"]
    model_params_best = analytics_best["hyperparameters"]
    selected_features_best = analytics_best["selected_features"]
    threshold_best = analytics_best["threshold"]
    threshold_metrics_best = analytics_best["threshold_metrics"]
    results_best = analytics_best["results"]

    y_true_best = analytics_best["y_val"]
    y_proba_best = analytics_best["y_val_proba"]

    y_pred_best = (y_proba_best >= threshold_best).astype(int)

    # --------------------------------------------------
    # Final Model
    # --------------------------------------------------

    model_name_final = analytics_final["model_name"]
    model_params_final = analytics_final["hyperparameters"]
    selected_features_final = analytics_final["selected_features"]
    threshold_final = analytics_final["threshold"]
    results_final = analytics_final["results"]

    y_true_final = analytics_final["y_test"]
    y_proba_final = analytics_final["y_test_proba"]

    y_pred_final = (y_proba_final >= threshold_final).astype(int)

    X_test = analytics_final["X_test"]

    # --------------------------------------------------
    # All Models Analytics
    # --------------------------------------------------

    all_best_models = load_all_best_model_analytics(MODELS_DIR)

    # --------------------------------------------------
    # Confusion Matrix
    # --------------------------------------------------

    plot_confusion_matrix_comparison(
        y_true_best=y_true_best,
        y_pred_best=y_pred_best,
        y_true_final=y_true_final,
        y_pred_final=y_pred_final,
        output_path=final_model_dir / "confusion_matrix_comparison.png",
    )

    # --------------------------------------------------
    # ROC Curve
    # --------------------------------------------------

    plot_roc_curve_comparison(
        y_true_best=y_true_best,
        y_proba_best=y_proba_best,
        y_true_final=y_true_final,
        y_proba_final=y_proba_final,
        output_path=final_model_dir / "roc_comparison.png",
    )

    # --------------------------------------------------
    # Precision Recall Curve
    # --------------------------------------------------

    plot_pr_curve_comparison(
        y_true_best=y_true_best,
        y_proba_best=y_proba_best,
        y_true_final=y_true_final,
        y_proba_final=y_proba_final,
        output_path=final_model_dir / "pr_comparison.png",
    )

    # --------------------------------------------------
    # Threshold Analysis
    # --------------------------------------------------

    plot_threshold_analysis(
        threshold_metrics=threshold_metrics_best,
        selected_threshold=threshold_best,
        output_path=final_model_dir / "threshold_analysis_best.png",
    )

    # --------------------------------------------------
    # Model Comparison Dashboard
    # --------------------------------------------------

    csv_path = REPORTS_MODEL_HISTORY_DIR / "model_execution_history.csv"
    output_path = REPORTS_MODEL_ANALYTICS_DIR / "model_comparison_dashboard.html"

    plot_model_comparison_dashboard(
        csv_path=csv_path,
        output_path=output_path,
    )

    # --------------------------------------------------
    ## Business Quadrants Analysis
    # --------------------------------------------------
    plot_business_quadrants(
        X_test=X_test,
        y_test_proba=y_proba_final,
        threshold=threshold_final,
        value_column="Monthly Charge",
        output_path=REPORTS_MODEL_ANALYTICS_DIR
        / "business_quadrants_monthly_charge.png",
    )

    # --------------------------------------------------
    # ROC All Best Models
    # --------------------------------------------------

    roc_all_best_models(
        model_analytics={
            model_name: {
                "y_true": analytics["y_val"],
                "y_proba": analytics["y_val_proba"],
            }
            for model_name, analytics in all_best_models.items()
        },
        output_path=(all_model_classes_dir / "roc_all_best_models.png"),
    )


if __name__ == "__main__":
    run_analytics()
