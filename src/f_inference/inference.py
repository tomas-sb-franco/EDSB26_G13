import pandas as pd

from src.e_modeling.model_pipeline import apply_model_pipeline


def predict_churn(
    customer_data, model, fitted_transformations, selected_features, threshold
):
    """
    Predict churn for one customer or multiple customers.

    Parameters
    ----------
    customer_data : dict or pd.DataFrame
        A single customer's data or a DataFrame containing multiple customers.
    model : object
        The trained classification model.
    fitted_transformations : list
        The fitted preprocessing transformations.
    selected_features : list
        Features selected during training.
    threshold : float
        Classification threshold.

    Returns
    -------
    pd.DataFrame
        Churn probabilities, predictions, and prediction labels.
    """

    # Convert input into a DataFrame
    if isinstance(customer_data, dict):
        X = pd.DataFrame([customer_data])

    elif isinstance(customer_data, pd.DataFrame):
        X = customer_data.copy()
    else:
        raise TypeError("customer_data must be a dictionary or pandas DataFrame.")

    if X.empty:
        raise ValueError("customer_data cannot be empty.")

    # Validate required features
    missing_features = set(selected_features) - set(X.columns)

    if missing_features:
        raise ValueError(f"Missing required features: {sorted(missing_features)}")

    # Select the features used during training
    X = X.loc[:, selected_features]

    # Apply the fitted transformations in their original order
    X_transformed = apply_model_pipeline(X, fitted_transformations)

    # Predict churn probability
    probabilities = model.predict_proba(X_transformed)

    # Find the probability column corresponding to class 1
    positive_class_index = list(model.classes_).index(1)

    churn_probabilities = probabilities[:, positive_class_index]

    # Apply the classification threshold
    predictions = (churn_probabilities >= threshold).astype(int)

    # Return a DataFrame with the results
    # Return results
    results = pd.DataFrame(
        {
            "churn_probability": churn_probabilities,
            "prediction": predictions,
            "prediction_label": [
                "Churn" if prediction == 1 else "No Churn" for prediction in predictions
            ],
        },
        index=X.index,
    )

    return results


if __name__ == "__main__":

    # Preprocessing
    from pipeline.preprocessing import preprocessing

    # Load Model
    from src.f_inference.load_model import load_model

    model, fitted_transformations, selected_features, metadata = load_model()

    # Define target column name
    x_train, x_validation, x_test, y_train, y_validation, y_test = preprocessing(
        verbose=True
    )

    # Get the first row of the validation set
    input = x_validation[0:1].to_dict(orient="records")[0]

    # Predict churn for the first row of the validation set
    result = predict_churn(
        customer_data=input,
        model=model,
        fitted_transformations=fitted_transformations,
        selected_features=selected_features,
        threshold=0.5,
    )

    print("\nPrediction Result:")
    print(f"Churn Probability: {result['churn_probability']:.4f}")
    print(f"Prediction: {result['prediction']} ({result['prediction_label']})")
