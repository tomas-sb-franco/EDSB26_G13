from pipeline.preprocessing import preprocessing
from src.z_config.models import MODEL_CONFIGS
from src.e_modeling.model_pipeline import fit_model_pipeline, apply_model_pipeline
from src.e_modeling.train_model import fit_model, apply_model
from src.e_modeling.evaluate_model import evaluate_model
from src.e_modeling.save_model import save_best_model


def apply_modeling(model_name: str, X_train, y_train, X_val, y_val):
    """
    Applies the modeling steps: fitting the model pipeline, applying it to validation data,
    fitting the model, making predictions, evaluating performance, and saving the best model.
    Args:
        model_name (str): Name of the model to be applied.
        X_train (pd.DataFrame): Training features.
        y_train (pd.Series): Training target variable.
        X_val (pd.DataFrame): Validation features.
        y_val (pd.Series): Validation target variable.
    Returns:
        None
    """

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


if __name__ == "__main__":

    # Select the model name for demonstration purposes
    model_name = "Logistic Regression"

    # Example usage
    X_train, X_validation, X_test, y_train, y_validation, y_test = preprocessing(
        verbose=True
    )

    # Apply modeling for a specific model (e.g., "RandomForest")
    apply_modeling(model_name, X_train, y_train, X_validation, y_validation)
