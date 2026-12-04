import re

import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

from src.z_config.shap import (
    SHAP_ANALYSES,
    SHAP_MAX_FEATURES,
    SHAP_DEPENDENCE_FEATURES,
    SHAP_SAVE_PLOTS,
    SHAP_SAVE_CSV,
    SHAP_SHOW_PLOTS,
)


def save_feature_importance(
    shap_values,
    output_dir,
):
    """
    Calculate and save global SHAP feature importance.
    """

    importance = np.abs(shap_values.values).mean(axis=0)

    importance_df = pd.DataFrame(
        {
            "feature": shap_values.feature_names,
            "mean_abs_shap": importance,
        }
    )

    importance_df = importance_df.sort_values(
        "mean_abs_shap",
        ascending=False,
    ).reset_index(drop=True)

    # Save CSV
    if SHAP_SAVE_CSV:

        importance_df.to_csv(
            output_dir / "shap_feature_importance.csv",
            index=False,
        )

    # Save feature importance plot
    if SHAP_ANALYSES["feature_importance"]:

        shap.plots.bar(
            shap_values,
            max_display=SHAP_MAX_FEATURES,
            show=SHAP_SHOW_PLOTS,
        )

        if SHAP_SAVE_PLOTS:

            plt.savefig(
                output_dir / "shap_feature_importance.png",
                bbox_inches="tight",
                dpi=300,
            )

        plt.close()

    return importance_df


def save_beeswarm(
    shap_values,
    output_dir,
):
    """
    Save SHAP beeswarm summary plot with customised styling.
    """

    if not SHAP_ANALYSES["beeswarm"]:
        return

    # Select only the most important features
    feature_importance = np.abs(shap_values.values).mean(axis=0)

    top_indices = np.argsort(feature_importance)[-SHAP_MAX_FEATURES:]

    shap_values_top = shap_values[:, top_indices]

    # Custom colour map: low values (grey) -> high values (blue)
    shap_cmap = plt.matplotlib.colors.LinearSegmentedColormap.from_list(
        "shap_custom",
        ["#BCC3CE", "#2F6DB5"],
    )

    # Create beeswarm plot
    shap.plots.beeswarm(
        shap_values_top,
        max_display=SHAP_MAX_FEATURES,
        color=shap_cmap,
        show=False,
        plot_size=(10, 7),
    )

    # Improve layout
    fig = plt.gcf()
    ax = fig.axes[0]

    ax.set_title(
        "SHAP Feature Impact",
        fontsize=15,
        fontweight="bold",
        pad=18,
    )

    ax.set_xlabel(
        "Impact on churn probability (SHAP value)",
        fontsize=11,
        labelpad=10,
    )

    ax.set_ylabel("")

    # Remove guide/grid lines
    ax.grid(False)

    for line in ax.lines:
        line.set_visible(False)

    # Remove unnecessary borders
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)

    # Improve tick labels
    ax.tick_params(
        axis="both",
        labelsize=10,
        length=0,
    )

    # Keep zero reference line
    ax.axvline(
        0,
        color="#808080",
        linewidth=0.8,
        alpha=0.6,
        zorder=0,
    )

    fig.tight_layout()

    # Save plot
    if SHAP_SAVE_PLOTS:

        fig.savefig(
            output_dir / "shap_beeswarm.png",
            bbox_inches="tight",
            dpi=300,
            facecolor="white",
        )

    if SHAP_SHOW_PLOTS:
        plt.show()

    plt.close(fig)


def save_dependence_plots(
    shap_values,
    importance_df,
    output_dir,
):
    """
    Save dependence plots for the most important features.
    """

    if not SHAP_ANALYSES["dependence"]:
        return

    top_features = importance_df["feature"].head(SHAP_DEPENDENCE_FEATURES).tolist()

    for feature in top_features:

        shap.plots.scatter(
            shap_values[:, feature],
            show=SHAP_SHOW_PLOTS,
        )

        if SHAP_SAVE_PLOTS:

            # Avoid invalid characters in filenames
            safe_feature = re.sub(
                r'[<>:"/\\|?*]',
                "_",
                str(feature),
            )

            plt.savefig(
                output_dir / f"shap_dependence_{safe_feature}.png",
                bbox_inches="tight",
                dpi=300,
            )

        plt.close()
