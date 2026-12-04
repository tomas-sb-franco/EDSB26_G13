import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score,
)


def plot_pr_curve(
    y_true,
    y_proba,
    output_path: Path,
):
    """
    Plot Precision-Recall curve and save it as an image.
    """

    precision, recall, _ = precision_recall_curve(
        y_true,
        y_proba,
    )

    pr_auc = average_precision_score(
        y_true,
        y_proba,
    )

    plt.figure(figsize=(8, 6))

    plt.plot(
        recall,
        precision,
        linewidth=2,
        label=f"PR Curve (AP = {pr_auc:.3f})",
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")

    plt.legend(loc="lower left")

    plt.grid(alpha=0.3)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
