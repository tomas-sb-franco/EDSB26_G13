from pathlib import Path

import matplotlib.pyplot as plt


def plot_threshold_analysis(
    threshold_metrics,
    selected_threshold: float,
    output_path: Path,
):
    """
    Plot performance metrics across decision thresholds.

    Parameters
    ----------
    threshold_metrics : pd.DataFrame
        Expected columns:
        - threshold
        - precision
        - recall
        - f1

    selected_threshold : float
        Chosen operating threshold.

    output_path : Path
        Output image path.
    """

    plt.figure(figsize=(10, 6))

    metrics = [
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1 Score"),
    ]

    for column, label in metrics:

        if column in threshold_metrics.columns:

            plt.plot(
                threshold_metrics["threshold"],
                threshold_metrics[column],
                linewidth=2,
                label=label,
            )

    plt.axvline(
        x=selected_threshold,
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Selected Threshold = {selected_threshold:.3f}",
    )

    plt.xlabel("Threshold")
    plt.ylabel("Metric Value")

    plt.title("Threshold Analysis")

    plt.xlim(0, 1)
    plt.ylim(0, 1.05)

    plt.grid(alpha=0.3)

    plt.legend(
        loc="best",
        fontsize=10,
    )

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
