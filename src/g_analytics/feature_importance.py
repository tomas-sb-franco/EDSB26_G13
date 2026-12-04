import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


def plot_feature_importance(
    fitted_model,
    feature_names,
    output_path: Path,
    top_n: int = 20,
):
    """
    Plot feature importance for supported models.
    """

    if hasattr(fitted_model, "feature_importances_"):

        importance = fitted_model.feature_importances_

    elif hasattr(fitted_model, "coef_"):

        importance = abs(fitted_model.coef_.ravel())

    else:

        print(f"Skipping feature importance for " f"{fitted_model.__class__.__name__}")

        return

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": importance,
        }
    )

    importance_df = importance_df.sort_values(
        "importance",
        ascending=False,
    ).head(top_n)

    plt.figure(figsize=(10, 8))

    plt.barh(
        importance_df["feature"],
        importance_df["importance"],
    )

    plt.gca().invert_yaxis()

    plt.xlabel("Importance")
    plt.ylabel("Feature")

    plt.title(f"Top {top_n} Feature Importances")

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

    return importance_df
