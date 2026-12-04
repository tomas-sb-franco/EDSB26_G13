from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score


def plot_pr_curve_comparison(
    y_true_best,
    y_proba_best,
    y_true_final,
    y_proba_final,
    output_path: Path,
):
    """
    Compare Precision-Recall curves for:
    - Best Model (Train -> Validation)
    - Final Model (Train + Validation -> Test)
    """

    precision_best, recall_best, _ = precision_recall_curve(
        y_true_best,
        y_proba_best,
    )

    ap_best = average_precision_score(
        y_true_best,
        y_proba_best,
    )

    precision_final, recall_final, _ = precision_recall_curve(
        y_true_final,
        y_proba_final,
    )

    ap_final = average_precision_score(
        y_true_final,
        y_proba_final,
    )

    plt.figure(figsize=(8, 6))

    plt.plot(
        recall_best,
        precision_best,
        linewidth=2,
        label=f"Best Model (Val) - AP = {ap_best:.3f}",
    )

    plt.plot(
        recall_final,
        precision_final,
        linewidth=2,
        label=f"Final Model (Test) - AP = {ap_final:.3f}",
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")

    plt.title("Precision-Recall Curve Comparison")

    plt.legend(loc="lower left")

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
