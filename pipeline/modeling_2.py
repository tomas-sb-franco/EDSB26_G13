from pipeline.preprocessing import preprocessing
from src.z_config.models import MODEL_CONFIGS
from src.e_modeling.model_pipeline import fit_model_pipeline, apply_model_pipeline
from src.e_modeling.train_model import fit_model, apply_model
from src.e_modeling.evaluate_model import evaluate_model
from src.e_modeling.save_model import save_best_model

model_name = "Logistic Regression"

# Load data
X_train, X_val, X_test, y_train, y_val, y_test = preprocessing()

# Retrieve model configuration
model_config = MODEL_CONFIGS[model_name]

# Fit pipeline
X_train_transformed, fitted_steps = fit_model_pipeline(
    X_train, model_name, verbose=True
)

# Apply pipeline
X_val_transformed = apply_model_pipeline(X_val, fitted_steps, verbose=True)

# Fit model
fitted_model = fit_model(model_name, X_train_transformed, y_train, verbose=True)

# Predict
y_val_pred = apply_model(X_val_transformed, fitted_model, verbose=True)

# Evaluate model performance
results = evaluate_model(
    model_name,
    fitted_model,
    X_train_transformed,
    y_train,
    X_val_transformed,
    y_val,
)

# Save model if it is the best based on evaluation metrics
save_best_model(
    model_name,
    fitted_model,
    fitted_steps,
    results,
    X_train_transformed,
    model_config.get("hyperparameters", {}),
)


# def save_best_model(
#     model_name: str,
#     fitted_model: object,
#     fitted_steps: list[dict],
#     results: pd.DataFrame,
#     x_train: pd.DataFrame,
#     model_params: dict,
# ) -> None:
