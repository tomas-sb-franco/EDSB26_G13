import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import roc_curve, roc_auc_score


def plot_roc_curve(
    y_true,
    y_proba,
    output_path: Path,
):
    """
    Plot ROC curve and save it as an image.
    """

    fpr, tpr, _ = roc_curve(
        y_true,
        y_proba,
    )

    auc = roc_auc_score(
        y_true,
        y_proba,
    )

    plt.figure(figsize=(8, 6))

    plt.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"ROC Curve (AUC = {auc:.3f})",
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
    plt.title("Receiver Operating Characteristic")
    plt.legend(loc="lower right")

    plt.grid(alpha=0.3)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
