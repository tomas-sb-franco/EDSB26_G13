import matplotlib.pyplot as plt
import numpy as np


def plot_business_quadrants(
    X_test,
    y_test_proba,
    threshold,
    value_column,
    output_path,
):
    """
    Business-oriented quadrant analysis.

    X axis:
        churn probability

    Y axis:
        business value metric

    Vertical line:
        classification threshold

    Horizontal line:
        average value

    """

    df = X_test.copy()

    df["churn_probability"] = y_test_proba
    df["business_value"] = df[value_column]

    # Mediana (to avoid outliers)
    median_value = df["business_value"].median()

    # -----------------------------
    # Quadrants
    # -----------------------------

    q1 = df[
        (df["churn_probability"] < threshold) & (df["business_value"] >= median_value)
    ]
    q2 = df[
        (df["churn_probability"] >= threshold) & (df["business_value"] >= median_value)
    ]
    q3 = df[
        (df["churn_probability"] < threshold) & (df["business_value"] < median_value)
    ]
    q4 = df[
        (df["churn_probability"] >= threshold) & (df["business_value"] < median_value)
    ]

    quadrants = [q1, q2, q3, q4]

    total_customers = len(df)

    total_value = df["business_value"].sum()

    # -----------------------------
    # Figure
    # -----------------------------

    fig, ax = plt.subplots(figsize=(14, 10))

    ax.scatter(
        df["churn_probability"],
        df["business_value"],
        s=15,
        color="#BCC3CE",
        alpha=0.8,
    )

    # Highlight quadrant 2 (High Churn Risk + High Value)
    ax.scatter(
        q2["churn_probability"],
        q2["business_value"],
        s=30,
        color="#1B4F9C",  # dark blue
        alpha=0.9,
        label="High Churn Risk + High Value",
    )

    # threshold
    ax.axvline(
        threshold,
        linestyle="--",
        color="#1F5FA8",
        linewidth=1.5,
    )

    # avg value
    ax.axhline(
        median_value,
        linestyle="--",
        color="#1F5FA8",
        linewidth=1.5,
    )

    # -----------------------------
    # Quadrant summaries
    # -----------------------------

    # positions = [
    #     (0.20, 0.90),  # TL
    #     (0.80, 0.90),  # TR
    #     (0.20, 0.48),  # BL
    #     (0.80, 0.48),  # BR
    # ]

    # labels = [
    #     "LOW Churn Risk\nHIGH Value",
    #     "HIGH Churn Risk\nHIGH Value",
    #     "LOW Churn Risk\nLOW Value",
    #     "HIGH Churn Risk\nLOW Value",
    # ]

    # for quad, pos, label in zip(
    #     quadrants,
    #     positions,
    #     labels,
    # ):

    #     count = len(quad)

    #     pct = count / total_customers * 100

    #     revenue_share = (
    #         quad["business_value"].sum() / total_value * 100 if total_value > 0 else 0
    #     )

    #     text = (
    #         f"{count:,}\n"
    #         f"{pct:.1f}% customers\n"
    #         f"{revenue_share:.1f}% value\n\n"
    #         f"{label}"
    #     )

    #     ax.text(
    #         pos[0],
    #         pos[1],
    #         text,
    #         transform=ax.transAxes,
    #         ha="center",
    #         va="top",
    #         fontsize=11,
    #         fontweight="bold",
    #     )

    # -----------------------------
    # Styling
    # -----------------------------

    ax.set_title(
        f"{value_column} vs Churn Risk\nNr. Customers: {total_customers:,} | Total Value: ${total_value:,.0f} | (Test Set)",
        fontsize=18,
        fontweight="bold",
        pad=25,
    )

    ax.set_xlabel("Predicted Churn Probability")

    ax.set_ylabel(value_column)

    # ax.text(
    #     threshold,
    #     ax.get_ylim()[0],
    #     "Threshold",
    #     color="#1F5FA8",
    #     ha="center",
    #     va="top",
    #     fontweight="bold",
    # )

    # ax.text(
    #     ax.get_xlim()[0],
    #     median_value,
    #     f"Median ({value_column})",
    #     color="#1F5FA8",
    #     ha="right",
    #     va="center",
    #     fontweight="bold",
    # )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()
