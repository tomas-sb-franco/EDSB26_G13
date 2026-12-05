from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def plot_model_comparison_dashboard(
    csv_path: Path,
    output_path: Path,
):
    """
    Plot model comparison dashboard using the latest execution
    of each model/dataset combination.

    Features:
    - Fixed header area (never overlaps plots)
    - Global dataset filters affecting ALL subplots
    - Consistent subplot layout
    - Responsive height based on number of models
    - Single shared legend
    """

    import pandas as pd
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    PRIMARY_BLUE = "#2E67B1"
    DARK_NAVY = "#1B2F50"
    LIGHT_BLUE_GREY = "#CBD3E0"
    MID_BLUE_GREY = "#AEB7C4"
    DARK_GREY = "#4F5965"
    BACKGROUND = "#F6F7FA"

    metrics = [
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
        "log_loss",
        "brier",
    ]

    metric_names = {
        "accuracy": "Accuracy",
        "balanced_accuracy": "Balanced Accuracy",
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1 Score",
        "roc_auc": "ROC AUC",
        "pr_auc": "PR AUC",
        "log_loss": "Log Loss",
        "brier": "Brier Score",
    }

    df = pd.read_csv(csv_path)

    df["date"] = pd.to_datetime(df["date"])

    # --------------------------------------------------
    # Keep latest execution per model / dataset
    # --------------------------------------------------

    df = df.sort_values("date", ascending=False).drop_duplicates(
        subset=["model_name", "dataset"],
        keep="first",
    )

    # --------------------------------------------------
    # Validation ranking
    # --------------------------------------------------

    validation = df[
        (df["dataset"] == "validation") & (df["model_name"] != "Baseline (base rate)")
    ].sort_values(
        "roc_auc",
        ascending=False,
    )

    model_order = validation["model_name"].tolist()

    df = df[df["model_name"].isin(model_order)]

    df["model_name"] = pd.Categorical(
        df["model_name"],
        categories=model_order,
        ordered=True,
    )

    # --------------------------------------------------
    # Best model summary
    # --------------------------------------------------

    best_model = validation.iloc[0]["model_name"]
    best_auc = validation.iloc[0]["roc_auc"]

    # --------------------------------------------------
    # Dynamic height
    # --------------------------------------------------

    n_models = len(model_order)

    fig_height = max(
        2200,
        1200 + n_models * 60,
    )

    # --------------------------------------------------
    # Figure
    # --------------------------------------------------

    subplot_titles = [metric_names[m] for m in metrics]

    fig = make_subplots(
        rows=3,
        cols=3,
        subplot_titles=subplot_titles,
        horizontal_spacing=0.10,
        vertical_spacing=0.12,
    )

    colors = {
        "train": LIGHT_BLUE_GREY,
        "validation": PRIMARY_BLUE,
        "final_train": MID_BLUE_GREY,
        "test": DARK_GREY,
    }

    trace_map = {
        "train": [],
        "validation": [],
        "final_train": [],
        "test": [],
    }

    dataset_order = [
        "train",
        "validation",
        "final_train",
        "test",
    ]

    # --------------------------------------------------
    # Add traces
    # --------------------------------------------------

    for i, metric in enumerate(metrics):

        row = i // 3 + 1
        col = i % 3 + 1

        for dataset in dataset_order:

            part = df[df["dataset"] == dataset]

            if part.empty:
                continue

            trace_index = len(fig.data)

            fig.add_trace(
                go.Bar(
                    x=part[metric],
                    y=part["model_name"],
                    orientation="h",
                    name=dataset.replace("_", " ").title(),
                    marker_color=colors[dataset],
                    text=part[metric].round(3),
                    textposition="outside",
                    cliponaxis=False,
                    showlegend=(i == 0),
                    visible=True,
                ),
                row=row,
                col=col,
            )

            trace_map[dataset].append(trace_index)

    # --------------------------------------------------
    # Axis ranges
    # --------------------------------------------------

    for metric in metrics:

        idx = metrics.index(metric)

        row = idx // 3 + 1
        col = idx % 3 + 1

        if metric in ["log_loss", "brier"]:

            max_value = df[metric].max() * 1.25

        else:

            max_value = 1.05

        fig.update_xaxes(
            range=[0, max_value],
            row=row,
            col=col,
            showticklabels=False,
        )

    # --------------------------------------------------
    # Y Axis
    # --------------------------------------------------

    fig.update_yaxes(
        categoryorder="array",
        categoryarray=model_order,
        autorange="reversed",
        ticks="",
        showline=False,
    )

    # --------------------------------------------------
    # Subplot titles formatting
    # --------------------------------------------------

    for annotation in fig.layout.annotations:

        annotation.font.size = 15
        annotation.font.color = DARK_NAVY
        annotation.font.family = "Arial"

    # --------------------------------------------------
    # Header (outside plotting area)
    # --------------------------------------------------

    fig.add_annotation(
        x=0.5,
        y=1.17,
        xref="paper",
        yref="paper",
        showarrow=False,
        text="<b>Model Comparison Dashboard</b>",
        font=dict(
            family="Arial",
            size=26,
            color=DARK_NAVY,
        ),
    )

    fig.add_annotation(
        x=0.5,
        y=1.13,
        xref="paper",
        yref="paper",
        showarrow=False,
        text="Latest execution of each model",
        font=dict(
            family="Arial",
            size=16,
            color=DARK_NAVY,
        ),
    )

    fig.add_annotation(
        x=0.5,
        y=1.08,
        xref="paper",
        yref="paper",
        showarrow=False,
        align="center",
        text=(
            f"<b>{best_model}</b> ranked highest on Validation ROC AUC "
            f"(<b>{best_auc:.3f}</b>). "
            f"Comparison includes Train, Validation, Final Train and Test metrics "
            f"from the most recent execution of every model."
        ),
        font=dict(
            family="Arial",
            size=13,
            color=DARK_GREY,
        ),
    )

    # --------------------------------------------------
    # Global dataset filters
    # --------------------------------------------------

    total_traces = len(fig.data)

    def build_visibility(selected_datasets):

        visible = [False] * total_traces

        for ds in selected_datasets:

            for idx in trace_map[ds]:

                visible[idx] = True

        return visible

    fig.update_layout(
        updatemenus=[
            dict(
                type="dropdown",
                direction="down",
                x=1.0,
                y=1.18,
                xanchor="right",
                yanchor="top",
                buttons=[
                    dict(
                        label="All",
                        method="update",
                        args=[
                            {
                                "visible": build_visibility(
                                    [
                                        "train",
                                        "validation",
                                        "final_train",
                                        "test",
                                    ]
                                )
                            }
                        ],
                    ),
                    dict(
                        label="Train Only",
                        method="update",
                        args=[{"visible": build_visibility(["train"])}],
                    ),
                    dict(
                        label="Validation Only",
                        method="update",
                        args=[{"visible": build_visibility(["validation"])}],
                    ),
                    dict(
                        label="Final Train Only",
                        method="update",
                        args=[{"visible": build_visibility(["final_train"])}],
                    ),
                    dict(
                        label="Test Only",
                        method="update",
                        args=[{"visible": build_visibility(["test"])}],
                    ),
                ],
            )
        ]
    )

    # --------------------------------------------------
    # Layout
    # --------------------------------------------------

    fig.update_layout(
        template="simple_white",
        paper_bgcolor=BACKGROUND,
        plot_bgcolor="white",
        height=fig_height,
        bargap=0.18,
        font=dict(
            family="Arial",
            size=12,
            color=DARK_NAVY,
        ),
        legend=dict(
            orientation="h",
            y=1.03,
            yanchor="top",
            x=0.5,
            xanchor="center",
            font=dict(size=13),
            bgcolor="rgba(0,0,0,0)",
        ),
        margin=dict(
            l=180,
            r=80,
            t=340,  # reserved header area
            b=40,
        ),
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.write_html(output_path)

    return fig


if __name__ == "__main__":

    from src.z_config.dir import REPORTS_MODEL_HISTORY_DIR, REPORTS_MODEL_ANALYTICS_DIR

    csv_path = REPORTS_MODEL_HISTORY_DIR / "model_execution_history.csv"
    output_path = REPORTS_MODEL_ANALYTICS_DIR / "model_comparison_dashboard.html"

    fig = plot_model_comparison_dashboard(
        csv_path=csv_path,
        output_path=output_path,
    )

    fig.show()
