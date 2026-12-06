# Our Telco Customer Churn app.py responsibility is to:

# 1. Load the trained model artifact.
# 2. Collect customer information through Gradio.
# 3. Validate the input.
# 4. Apply the exact feature selection and preprocessing used during training.
# 5. Return the churn probability and prediction.

# The important design principle is that
# the Gradio app depends on the deployed
# model artifact and the inference code
# used to process it.
# It must not depend on the training workflow.

## **1. Suggested deployment structure**


# This example assumes your artifact has the structure we discussed:

# ```json
# {
#     "model": fitted_model,
#     "preprocessing": {
#         "fitted_steps": fitted_steps
#     },
#     "feature_selection": {
#         "strategy": "Keep + Maybe",
#         "selected_features": [...]
#     },
#     "metadata": {
#         "model_name": "Logistic Regression",
#         "threshold": 0.5
#     }
# }
# ```

import traceback
from src.f_inference.load_model import load_model
import gradio as gr
import joblib
import pandas as pd
import spaces

# ============================================================
# DEPENDENCY 1: DEPLOYED MODEL ARTIFACT
# ============================================================

# The model artifact file must be included in the Hugging Face Space repository.
#   from src.z_config.dir import BEST_MODEL_ARTIFACTS_DIR
#   MODEL_PATH = BEST_MODEL_ARTIFACTS_DIR / "churn_model.joblib"
# It contains:
#   - The fitted estimator
#   - The fitted preprocessing steps
#   - The selected feature names
#   - The prediction threshold and metadata

model_name, model, fitted_steps, selected_features, metadata, threshold = load_model()

# ============================================================
# DEPENDENCY 2: PREPROCESSING INFERENCE CODE
# ============================================================

# This module must also be deployed.
# It contains apply_model_pipeline(), which applies the
# transformations learned during model training.
#
# not:
# we do NOT call fit_model_pipeline() here.
# The preprocessing parameters have already been fitted.

from src.e_modeling.model_pipeline import apply_model_pipeline

# ============================================================
# DEPENDENCY 3: MODEL INFERENCE CODE
# ============================================================

# This module provides apply_model(), which calls predict_proba().
# You can alternatively implement predict_proba() directly here.

from src.e_modeling.train_model import apply_model

# ============================================================
# 4. INPUT VALIDATION
# ============================================================


def validate_input(X: pd.DataFrame) -> pd.DataFrame:

    # Check that all features selected during training are supplied.
    missing_features = set(selected_features) - set(X.columns)

    if missing_features:
        raise ValueError(f"Missing required features: {sorted(missing_features)}")

    # Keep only the selected features, in their original training order.
    X = X[selected_features].copy()

    return X


# ============================================================
# 5. PREDICTION FUNCTION
# ============================================================


# ZeroGPU Spaces must have at least one function marked @spaces.GPU.
@spaces.GPU
def predict_churn(
    Married,
    Dependents,
    Number_of_Referrals,
    Tenure_in_Months,
    Offer,
    Avg_Monthly_Long_Distance_Charges,
    Internet_Type,
    Online_Security,
    Premium_Tech_Support,
    Contract,
    Payment_Method,
    Monthly_Charge,
    Total_Long_Distance_Charges,
    Months_Until_Expiry,
    Zip_Code_Region,
):

    try:

        # Convert Gradio inputs into a DataFrame.
        # Column names MUST match the names used during training.
        input_data = {
            "Married": Married,
            "Dependents": Dependents,
            "Number of Referrals": Number_of_Referrals,
            "Tenure in Months": Tenure_in_Months,
            "Offer": Offer,
            "Avg Monthly Long Distance Charges": Avg_Monthly_Long_Distance_Charges,
            "Internet Type": Internet_Type,
            "Online Security": Online_Security,
            "Premium Tech Support": Premium_Tech_Support,
            "Contract": Contract,
            "Payment Method": Payment_Method,
            "Monthly Charge": Monthly_Charge,
            "Total Long Distance Charges": Total_Long_Distance_Charges,
            "Months Until Expiry": Months_Until_Expiry,
            "Zip Code Region": Zip_Code_Region,
        }

        X = pd.DataFrame([input_data])

        # --------------------------------------------------------
        # STEP 1: FEATURE SELECTION
        # --------------------------------------------------------

        # Uses the feature list saved in the deployed artifact.
        X = validate_input(X)

        # --------------------------------------------------------
        # STEP x -> CAST TO AVOID GRADIO TYPE ERRORS
        # --------------------------------------------------------
        for col in X.columns:
            print(f"{col}: {X[col].dtype}")

        # --------------------------------------------------------
        # STEP 2: PREPROCESSING
        # --------------------------------------------------------

        # Uses the fitted preprocessing parameters saved in the artifact.
        # Do not fit transformations on customer input.
        X = apply_model_pipeline(X, fitted_steps)

        # --------------------------------------------------------
        # STEP 3: PREDICTION
        # --------------------------------------------------------

        # Returns churn probabilities.
        probabilities = apply_model(X, model)

        probability = float(probabilities[0])

        # --------------------------------------------------------
        # STEP 4: CLASSIFICATION
        # --------------------------------------------------------

        prediction = int(probability >= threshold)

        prediction_label = "Likely to churn" if prediction == 1 else "Unlikely to churn"

        # Threshold statement for display
        threshold_statement = "Above" if prediction == 1 else "Below"

        # Format probability as percentage
        probability_pct = probability * 100

        # Select card colour
        if prediction == 1:
            background_color = "#FDE8E7"
            text_color = "#B42318"
            risk_label = "Likely to churn"
        else:
            background_color = "#E5F5E9"
            text_color = "#067647"
            risk_label = "Unlikely to churn"

        return f"""
        <div style="
            background: {background_color} !important;
            color: {text_color} !important;
            padding: 25px;
            border-radius: 12px;
            text-align: center;
            width: 100%;
            box-sizing: border-box;
            border: 1px solid {text_color};
        ">
            <div style="
                font-size: 42px;
                font-weight: 700;
                margin: 10px 0;
                color: {text_color} !important;
            ">
                {probability_pct:.2f}%
            </div>

            <div style="
                font-size: 22px;
                font-weight: 700;
                margin: 10px 0;
                color: {text_color} !important;
            ">
                {prediction_label}
            </div>

            <div style="
                font-size: 17px;
                font-weight: normal;
                color: {text_color} !important;
            ">
                {threshold_statement} classification threshold ({threshold*100:.0f}%)
            </div>
        </div>
        """

    except Exception:
        traceback.print_exc()

        return """
        <div style="
            background-color: #FDE8E7;
            color: #B42318;
            padding: 20px;
            border-radius: 12px;
            text-align: center;
        ">
            <strong>Prediction error</strong>
            <p>An error occurred while processing the prediction.</p>
        </div>
        """


# ============================================================
# 6. GRADIO INTERFACE
# ============================================================

# Customise the default Gradio theme.
app_theme = gr.themes.Default().set(
    slider_color="#9CA3AF",
    slider_color_dark="#9CA3AF",
)

with gr.Blocks(title="Telco Customer Churn Prediction") as demo:

    gr.Markdown(
        """
        # Telco Customer Churn Prediction

        Enter customer information to estimate the probability
        that the customer will churn.
        """,
        elem_classes=["section-title"],
    )

    with gr.Row():

        # ----------------------------------------------
        # LEFT SIDE: CUSTOMER INPUTS
        # ----------------------------------------------

        with gr.Column(scale=3):

            with gr.Row(equal_height=False):

                # --------------------------------------
                # CONTAINER 1: CUSTOMER PROFILE
                # --------------------------------------

                with gr.Column(scale=11):

                    gr.Markdown(
                        "### Customer profile and services",
                        elem_classes=["section-title"],
                    )

                    with gr.Group(elem_classes=["dropdown-panel"]):

                        with gr.Row(elem_classes=["dropdown-grid"]):

                            # LEFT DROPDOWN COLUMN
                            with gr.Column(scale=1):

                                Married = gr.Dropdown(
                                    [0, 1],
                                    label="Married",
                                    value=1,
                                )

                                Dependents = gr.Dropdown(
                                    [0, 1],
                                    label="Dependents",
                                    value=0,
                                )

                                Number_of_Referrals = gr.Dropdown(
                                    list(range(12)),
                                    label="Number of Referrals",
                                    value=0,
                                )

                                Offer = gr.Dropdown(
                                    [
                                        "None",
                                        "Offer A",
                                        "Offer B",
                                        "Offer C",
                                        "Offer D",
                                        "Offer E",
                                    ],
                                    label="Offer",
                                    value="None",
                                )

                                Internet_Type = gr.Dropdown(
                                    ["Cable", "DSL", "Fiber optic", "None"],
                                    label="Internet Type",
                                    value="Fiber optic",
                                )

                            # RIGHT DROPDOWN COLUMN
                            with gr.Column(scale=1):

                                Online_Security = gr.Dropdown(
                                    [1, 0],
                                    label="Online Security",
                                    value=0,
                                )

                                Premium_Tech_Support = gr.Dropdown(
                                    [1, 0],
                                    label="Premium Tech Support",
                                    value=0,
                                )

                                Contract = gr.Dropdown(
                                    ["Month-to-month", "One year", "Two year"],
                                    label="Contract",
                                    value="Month-to-month",
                                )

                                Payment_Method = gr.Dropdown(
                                    [
                                        "Bank Withdrawal",
                                        "Mailed check",
                                        "Credit card",
                                    ],
                                    label="Payment Method",
                                    value="Bank Withdrawal",
                                )

                                Zip_Code_Region = gr.Dropdown(
                                    ["90", "91", "92", "93", "94", "95", "96"],
                                    label="Zip Code Region",
                                    value="92",
                                )

                # --------------------------------------
                # CONTAINER 2: NUMERIC INPUTS
                # --------------------------------------

                with gr.Column(scale=9):

                    gr.Markdown(
                        "### Customer financial and tenure information",
                        elem_classes=["section-title"],
                    )

                    with gr.Group(elem_classes=["slider-panel"]):

                        Tenure_in_Months = gr.Slider(
                            minimum=1,
                            maximum=72,
                            value=12,
                            step=1,
                            label="Tenure (months)",
                        )

                        Avg_Monthly_Long_Distance_Charges = gr.Slider(
                            minimum=0,
                            maximum=50,
                            value=23,
                            step=1,
                            label="Average Monthly Long Distance Charges",
                        )

                        Monthly_Charge = gr.Slider(
                            minimum=18,
                            maximum=120,
                            value=66,
                            step=1,
                            label="Monthly Charge",
                        )

                        Total_Long_Distance_Charges = gr.Slider(
                            minimum=0,
                            maximum=3600,
                            value=800,
                            step=1,
                            label="Total Long Distance Charges",
                        )

                        Months_Until_Expiry = gr.Slider(
                            minimum=0,
                            maximum=72,
                            value=12,
                            step=1,
                            label="Months Until Expiry",
                        )

        # ----------------------------------------------
        # RIGHT SIDE: PREDICTION RESULTS
        # ----------------------------------------------

        with gr.Column(scale=1):

            gr.Markdown(
                "### Churn likelihood",
                elem_classes=["section-title"],
            )

            predict_button = gr.Button(
                "Predict churn",
                variant="secondary",
            )

            output = gr.HTML()

            gr.Markdown("""
                **Note:** The prediction is based on the trained model.
                A probability is an estimate, not a guarantee of churn.
                """)

    # ----------------------------------------------
    # PREDICTION EVENT
    # ----------------------------------------------

    predict_button.click(
        fn=predict_churn,
        inputs=[
            Married,
            Dependents,
            Number_of_Referrals,
            Tenure_in_Months,
            Offer,
            Avg_Monthly_Long_Distance_Charges,
            Internet_Type,
            Online_Security,
            Premium_Tech_Support,
            Contract,
            Payment_Method,
            Monthly_Charge,
            Total_Long_Distance_Charges,
            Months_Until_Expiry,
            Zip_Code_Region,
        ],
        outputs=output,
    )


# ============================================================
# 7. LAUNCH APPLICATION
# ============================================================

if __name__ == "__main__":

    demo.launch(
        theme=app_theme,
        css="""

        /* ----------------------------------------------
           SECTION TITLES
        ---------------------------------------------- */

        .section-title h1,
        .section-title h2,
        .section-title h3 {
            color: #12345A !important;
            font-weight: 700 !important;
        }

        /* ----------------------------------------------
           DROPDOWN CONTAINER
        ---------------------------------------------- */

        .dropdown-panel {
            border: 1px solid var(--border-color-primary) !important;
            border-radius: 8px !important;
            padding: 16px !important;
            box-sizing: border-box !important;
            width: 100% !important;
        }

        /* ----------------------------------------------
           DROPDOWN GRID: TWO COLUMNS
        ---------------------------------------------- */

        .dropdown-grid {
            display: flex !important;
            flex-direction: row !important;
            flex-wrap: nowrap !important;
            gap: 20px !important;
            width: 100% !important;
            align-items: flex-start !important;
        }

        .dropdown-grid > div {
            flex: 1 1 0 !important;
            min-width: 0 !important;
            width: 50% !important;
            border: none !important;
            box-shadow: none !important;
            background: transparent !important;
        }

        .dropdown-grid .column {
            border: none !important;
            box-shadow: none !important;
            background: transparent !important;
        }

        /* ----------------------------------------------
           SLIDER CONTAINER
        ---------------------------------------------- */

        .slider-panel {
            border: 1px solid var(--border-color-primary) !important;
            border-radius: 8px !important;
            padding: 16px !important;
            box-sizing: border-box !important;
            width: 100% !important;
        }

        /* ----------------------------------------------
           SLIDER ROW HEIGHT
           Increased from 76px to 89px
        ---------------------------------------------- */

        .slider-panel .block {
            min-height: 89px !important;
            display: flex !important;
            flex-direction: column !important;
            justify-content: center !important;
            box-sizing: border-box !important;
        }

        .slider-panel input[type="range"] {
            min-height: 12px !important;
        }

        .slider-panel .slider-container {
            min-height: 28px !important;
            display: flex !important;
            align-items: center !important;
        }


        /* ----------------------------------------------
           RESPONSIVE LAYOUT
        ---------------------------------------------- */

        @media (max-width: 900px) {

            .dropdown-grid {
                flex-direction: column !important;
            }

            .dropdown-grid > div {
                flex: 1 1 100% !important;
                width: 100% !important;
            }
        }

        """,
    )
