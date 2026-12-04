from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score


def plot_roc_curve_comparison(
    y_true_best,
    y_proba_best,
    y_true_final,
    y_proba_final,
    output_path: Path,
):
    """
    Compare ROC curves for:
    - Best Model (Train -> Validation)
    - Final Model (Train + Validation -> Test)
    """

    fpr_best, tpr_best, _ = roc_curve(
        y_true_best,
        y_proba_best,
    )

    auc_best = roc_auc_score(
        y_true_best,
        y_proba_best,
    )

    fpr_final, tpr_final, _ = roc_curve(
        y_true_final,
        y_proba_final,
    )

    auc_final = roc_auc_score(
        y_true_final,
        y_proba_final,
    )

    plt.figure(figsize=(8, 6))

    plt.plot(
        fpr_best,
        tpr_best,
        linewidth=2,
        label=f"Best Model (Val) - AUC = {auc_best:.3f}",
    )

    plt.plot(
        fpr_final,
        tpr_final,
        linewidth=2,
        label=f"Final Model (Test) - AUC = {auc_final:.3f}",
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Random Classifier",
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")

    plt.title("ROC Curve Comparison")

    plt.legend(loc="lower right")

    plt.grid(alpha=0.3)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300,
    )

    plt.close()
