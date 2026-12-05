from pathlib import Path

import matplotlib.pyplot as plt

from sklearn.metrics import roc_curve, auc


def roc_all_best_models(
    model_analytics: dict,
    output_path: Path,
):
    """
    Plot ROC curves for all best models.

    Parameters
    ----------
    model_analytics : dict

        {
            model_name: {
                "y_true": ...,
                "y_proba": ...,
            }
        }

    output_path : Path
    """

    plt.figure(figsize=(10, 8))

    for model_name, analytics in model_analytics.items():

        y_true = analytics["y_true"]
        y_proba = analytics["y_proba"]

        fpr, tpr, _ = roc_curve(
            y_true,
            y_proba,
        )

        roc_auc = auc(
            fpr,
            tpr,
        )

        plt.plot(
            fpr,
            tpr,
            linewidth=2,
            label=f"{model_name} (AUC = {roc_auc:.3f})",
        )

    # Random baseline

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        linewidth=1.5,
        color="grey",
        label="Random Classifier",
    )

    plt.title(
        "ROC Curve Comparison of Best Models",
        fontsize=16,
        weight="bold",
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")

    plt.legend(
        loc="lower right",
        frameon=False,
    )

    plt.grid(
        alpha=0.25,
        linestyle="--",
    )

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
