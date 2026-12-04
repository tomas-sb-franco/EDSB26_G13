import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import confusion_matrix


def plot_confusion_matrix(
    y_true,
    y_pred,
    output_path: Path,
):
    """
    Plot a normalized confusion matrix with counts and percentages.

    Positive class (Churn) is displayed first.
    """

    # Counts
    cm = confusion_matrix(y_true, y_pred)

    # Reorder so Churn (1) comes first
    cm = cm[::-1, ::-1]

    # Row-normalized percentages
    cm_pct = cm / cm.sum(axis=1, keepdims=True)

    # Cell labels: count + percentage
    labels = [
        [f"{cm[i, j]:,}\n({cm_pct[i, j]:.1%})" for j in range(cm.shape[1])]
        for i in range(cm.shape[0])
    ]

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cm_pct,
        annot=labels,
        fmt="",
        cmap="Blues",
        cbar=True,
        vmin=0,
        vmax=1,
        linewidths=0.5,
        linecolor="white",
        xticklabels=["Churn", "No Churn"],
        yticklabels=["Churn", "No Churn"],
        annot_kws={"size": 12},
    )

    plt.xlabel("Predicted Class", fontsize=12)
    plt.ylabel("Actual Class", fontsize=12)
    plt.title("Confusion Matrix (%)", fontsize=16, fontweight="bold")

    plt.tight_layout()

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()
