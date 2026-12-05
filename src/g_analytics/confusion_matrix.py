# confusion_matrix_comparison.py

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix


def plot_confusion_matrix_comparison(
    y_true_best,
    y_pred_best,
    y_true_final,
    y_pred_final,
    output_path: Path,
):
    """
    Plot side-by-side confusion matrices:
    - Best Model (Train -> Validation)
    - Final Model (Train + Validation -> Test)

    Class encoding:
    - 1 = Churn
    - 0 = No Churn
    """

    class_order = [1, 0]
    class_names = ["Churn", "No Churn"]

    cm_best = confusion_matrix(
        y_true_best,
        y_pred_best,
        labels=class_order,
    )

    cm_final = confusion_matrix(
        y_true_final,
        y_pred_final,
        labels=class_order,
    )

    fig, axes = plt.subplots(
        nrows=1,
        ncols=2,
        figsize=(14, 6),
    )

    models = [
        (
            cm_best,
            "Best Model\n(Train → Validation)",
            axes[0],
        ),
        (
            cm_final,
            "Final Model\n(Train + Validation → Test)",
            axes[1],
        ),
    ]

    for cm, title, ax in models:

        # Calculate row percentages safely
        row_totals = cm.sum(axis=1, keepdims=True)

        cm_pct = (
            np.divide(
                cm.astype(float),
                row_totals,
                out=np.zeros_like(cm, dtype=float),
                where=row_totals != 0,
            )
            * 100
        )

        annotations = np.array(
            [
                [f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)" for j in range(cm.shape[1])]
                for i in range(cm.shape[0])
            ]
        )

        sns.heatmap(
            cm_pct,
            annot=annotations,
            fmt="",
            cmap="Blues",
            cbar=False,
            square=True,
            ax=ax,
        )

        ax.set_title(
            title,
            fontsize=16,
            fontweight="bold",
            pad=20,
        )

        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("Actual Class")

        ax.set_xticklabels(class_names)
        ax.set_yticklabels(
            class_names,
            rotation=90,
            va="center",
        )

    fig.suptitle(
        "Confusion Matrix Comparison",
        fontsize=18,
        fontweight="bold",
        y=1.02,
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)
