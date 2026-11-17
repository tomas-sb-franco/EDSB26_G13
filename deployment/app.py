
"""Gradio application for customer churn prediction."""

import sys
from pathlib import Path

import gradio as gr

# Allow execution from the project root or directly from deployment/
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from deployment.inference import (
    available_models,
    get_model_metadata,
    predict_churn,
)


# ==========================================================
# CONFIGURATION
# ==========================================================

FEATURES = [
    "Contract",
    "Number of Referrals",
    "Tenure in Months",
    "Dependents",
    "Monthly Charge",
    "Age Category",
    "Payment Method",
    "Married",
]

NUMERIC_FEATURES = {
    "Number of Referrals",
    "Tenure in Months",
    "Monthly Charge",
}

LABELS = {
    "Contract": "Contract",
    "Number of Referrals": "Number of Referrals",
    "Tenure in Months": "Tenure in Months",
    "Dependents": "Dependents",
    "Monthly Charge": "Monthly Charge (€)",
    "Age Category": "Age Category",
    "Payment Method": "Payment Method",
    "Married": "Married",
}


# ==========================================================
# LOAD AVAILABLE MODELS
# ==========================================================

MODELS = available_models()

if not MODELS:
    raise RuntimeError(
        "No exported models found in deployment/models/. "
        "Run pipeline.modeling first with export enabled."
    )

DEFAULT_MODEL = MODELS[0]


# ==========================================================
# DATA TYPE HANDLING
# ==========================================================

def convert_value(value, reference_value):
    """
    Convert a UI value to the original feature's data type.
    """

    if value is None:
        raise ValueError("A required feature has no value.")

    if isinstance(reference_value, bool):
        text = str(value).strip().lower()

        if text in {"true", "1", "yes"}:
            return True

        if text in {"false", "0", "no"}:
            return False

        raise ValueError(f"Invalid boolean value: {value}")

    if isinstance(reference_value, int):
        number = float(value)

        if not number.is_integer():
            raise ValueError(
                f"Expected an integer, received: {value}"
            )

        return int(number)

    if isinstance(reference_value, float):
        return float(value)

    return str(value)


# ==========================================================
# UPDATE INPUTS WHEN MODEL CHANGES
# ==========================================================

def update_fields(model_name):
    metadata = get_model_metadata(model_name)

    reference = metadata["reference_profile"]
    editable = set(metadata["editable_features"])

    updates = []

    for feature in FEATURES:
        enabled = feature in editable
        value = reference.get(feature)

        if feature in NUMERIC_FEATURES:
            updates.append(
                gr.update(
                    value=value,
                    visible=enabled,
                    interactive=enabled,
                )
            )
        else:
            updates.append(
                gr.update(
                    value="" if value is None else str(value),
                    visible=enabled,
                    interactive=enabled,
                )
            )

    return updates


# ==========================================================
# PREDICTION
# ==========================================================

def run_prediction(model_name, *values):

    try:
        metadata = get_model_metadata(model_name)

        reference = metadata["reference_profile"]
        editable = set(metadata["editable_features"])

        user_values = {}

        for feature, value in zip(FEATURES, values):

            if feature not in editable:
                continue

            user_values[feature] = convert_value(
                value,
                reference[feature],
            )

        result = predict_churn(
            model_name=model_name,
            user_values=user_values,
            enforce_consistency=True,
        )

        probability = result["churn_probability"]
        threshold = result["threshold"]
        prediction = result["prediction"]

        summary = (
            f"### Prediction: {prediction}\n\n"
            f"**Churn probability:** {probability:.1%}\n\n"
            f"**Decision threshold:** {threshold:.1%}\n\n"
            f"**Model:** {model_name}"
        )

        details = {
            "model": model_name,
            "prediction": prediction,
            "churn_probability": round(probability, 4),
            "threshold": threshold,
            "changed_features": result["changed_features"],
        }

        return summary, probability, details

    except Exception as exc:
        return (
            f"### Prediction unavailable\n\n{exc}",
            0,
            {"error": str(exc)},
        )


# ==========================================================
# GRADIO INTERFACE
# ==========================================================

with gr.Blocks(
    title="Customer Churn Prediction"
) as demo:

    gr.Markdown(
        """
        # Customer Churn Prediction

        Predict the probability of customer churn using
        different machine learning models.

        Select a model, change the customer characteristics
        and calculate the churn probability.
        """
    )

    model_selector = gr.Dropdown(
        choices=MODELS,
        value=DEFAULT_MODEL,
        label="Machine Learning Model",
        interactive=True,
    )

    gr.Markdown("## Customer Characteristics")

    inputs = []

    with gr.Row():

        with gr.Column():

            for feature in FEATURES[:4]:

                if feature in NUMERIC_FEATURES:
                    component = gr.Number(
                        label=LABELS[feature],
                        precision=(
                            0 if feature != "Monthly Charge"
                            else 2
                        ),
                    )

                else:
                    component = gr.Textbox(
                        label=LABELS[feature],
                    )

                inputs.append(component)

        with gr.Column():

            for feature in FEATURES[4:]:

                if feature in NUMERIC_FEATURES:
                    component = gr.Number(
                        label=LABELS[feature],
                        precision=2,
                    )

                else:
                    component = gr.Textbox(
                        label=LABELS[feature],
                    )

                inputs.append(component)

    predict_button = gr.Button(
        "Predict Churn",
        variant="primary",
    )

    gr.Markdown("## Prediction Results")

    prediction_output = gr.Markdown(
        "Select the customer characteristics and click Predict Churn."
    )

    probability_output = gr.Label(
        label="Churn Probability",
    )

    details_output = gr.JSON(
        label="Prediction Details",
    )

    # Initialize fields with the selected model's reference data
    demo.load(
        fn=update_fields,
        inputs=[model_selector],
        outputs=inputs,
    )

    # Reset input values when switching models
    model_selector.change(
        fn=update_fields,
        inputs=[model_selector],
        outputs=inputs,
    )

    # Run prediction
    predict_button.click(
        fn=run_prediction,
        inputs=[model_selector] + inputs,
        outputs=[
            prediction_output,
            probability_output,
            details_output,
        ],
    )


# ==========================================================
# RUN APPLICATION
# ==========================================================

if __name__ == "__main__":
    demo.launch(inbrowser=True)
