"""
Quality Gate for the final churn classification model.

Evaluates the final model against minimum performance requirements.
If any requirement fails, the model release should be blocked.
"""

import json
import os
import math
from datetime import datetime, timezone

from src.z_config.dir import FINAL_MODEL_ARTIFACTS_DIR, REPORTS_QUALITY_DIR

# --------------------------------------------------
# Quality Gate thresholds
# --------------------------------------------------

MIN_ROC_AUC = 0.70
MIN_RECALL = 0.50


# --------------------------------------------------
# Quality Gate
# --------------------------------------------------


def run_quality_gate(y_test) -> bool:
    """
    Evaluate the final model against predefined quality requirements.

    Parameters:
        y_test (pd.Series): Test target containing binary labels (0 and 1).

    Returns:
        bool: True if all quality checks pass, otherwise False.
    """

    # 1. Validate test target
    if y_test is None or len(y_test) == 0:
        raise ValueError("y_test cannot be empty.")

    y_test = y_test.squeeze()

    if not set(y_test.unique()).issubset({0, 1}):
        raise ValueError("y_test must contain only binary values: 0 and 1.")

    if y_test.nunique() < 2:
        raise ValueError(
            "y_test must contain both classes (0 and 1) to evaluate the model."
        )

    # 2. Load final model metadata
    metadata_path = FINAL_MODEL_ARTIFACTS_DIR / "metadata.json"

    if not metadata_path.exists():
        raise FileNotFoundError(f"Final model metadata not found: {metadata_path}")

    with open(metadata_path, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    model_name = metadata["model"]
    test_metrics = metadata["test_metrics"]

    # 3. Retrieve test metrics
    required_metrics = ["roc_auc", "recall", "pr_auc", "f1"]

    missing_metrics = [
        metric for metric in required_metrics if metric not in test_metrics
    ]

    if missing_metrics:
        raise KeyError(f"Missing metrics in final model metadata: {missing_metrics}")

    roc_auc = float(test_metrics["roc_auc"])
    recall = float(test_metrics["recall"])
    pr_auc = float(test_metrics["pr_auc"])
    f1 = float(test_metrics["f1"])

    metric_values = {
        "ROC-AUC": roc_auc,
        "Recall": recall,
        "PR-AUC": pr_auc,
        "F1-score": f1,
    }

    for metric, value in metric_values.items():
        if not math.isfinite(value):
            raise ValueError(f"Invalid {metric} value in final model metadata: {value}")

    # 4. Calculate no-skill PR-AUC baseline
    baseline_pr_auc = float(y_test.mean())

    # 5. Evaluate quality requirements
    checks = {
        "ROC-AUC": {
            "value": roc_auc,
            "requirement": f">= {MIN_ROC_AUC}",
            "passed": roc_auc >= MIN_ROC_AUC,
        },
        "Recall": {
            "value": recall,
            "requirement": f">= {MIN_RECALL}",
            "passed": recall >= MIN_RECALL,
        },
        "PR-AUC": {
            "value": pr_auc,
            "requirement": f"> {baseline_pr_auc:.3f} (baseline)",
            "passed": pr_auc > baseline_pr_auc,
        },
    }

    passed = all(check["passed"] for check in checks.values())

    verdict = "PASSED" if passed else "FAILED"

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    # 6. Build quality gate report
    report = {
        "model": model_name,
        "date": now,
        "verdict": verdict,
        "passed": passed,
        "requirements": {
            "minimum_roc_auc": MIN_ROC_AUC,
            "minimum_recall": MIN_RECALL,
            "pr_auc_baseline": baseline_pr_auc,
        },
        "metrics": metric_values,
        "checks": checks,
    }

    # 7. Save JSON report
    REPORTS_QUALITY_DIR.mkdir(parents=True, exist_ok=True)

    json_path = REPORTS_QUALITY_DIR / "quality_gate.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    # 8. Generate Markdown report
    markdown_lines = [
        "# Model Quality Gate",
        "",
        f"**Model:** {model_name}",
        f"**Date:** {now}",
        f"**Result:** {verdict}",
        "",
        "## Evaluation metrics",
        "",
        "| Metric | Value | Requirement | Result |",
        "|---|---:|---:|---|",
    ]

    for metric, check in checks.items():
        status = "PASSED" if check["passed"] else "FAILED"

        markdown_lines.append(
            f"| {metric} | {check['value']:.3f} "
            f"| {check['requirement']} | {status} |"
        )

    markdown_lines.extend(
        [
            "",
            "## Additional metrics",
            "",
            f"- F1-score: {f1:.3f}",
            "",
            "## Final verdict",
            "",
            f"**{verdict}**",
        ]
    )

    markdown_path = REPORTS_QUALITY_DIR / "quality_gate.md"

    with open(markdown_path, "w", encoding="utf-8") as file:
        file.write("\n".join(markdown_lines))

    # 9. Print report
    print("\n" + "=" * 50)
    print("MODEL QUALITY GATE")
    print("=" * 50)

    print(f"Model: {model_name}")

    for metric, check in checks.items():
        status = "PASSED" if check["passed"] else "FAILED"

        print(
            f"{metric}: {check['value']:.3f} "
            f"(Requirement: {check['requirement']}) "
            f"-> {status}"
        )

    print("-" * 50)
    print(f"FINAL RESULT: {verdict}")
    print("=" * 50)

    # 10. Add report to GitHub Actions summary
    github_summary = os.getenv("GITHUB_STEP_SUMMARY")

    if github_summary:
        with open(github_summary, "a", encoding="utf-8") as file:
            file.write("\n".join(markdown_lines))
            file.write("\n")

    return passed
