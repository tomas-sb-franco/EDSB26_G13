import pandas as pd

from src.e_modeling.model_pipeline import apply_model_pipeline


def predict_churn(
    customer_data, model, fitted_transformations, selected_features, threshold
):

    # Convert customer data into a DataFrame
    X = pd.DataFrame([customer_data])

    # Validate required features
    missing_features = set(selected_features) - set(X.columns)

    if missing_features:
        raise ValueError(f"Missing required features: {sorted(missing_features)}")

    # Select and order the features used during training
    X = X.loc[:, selected_features]

    # Apply the fitted transformations in their original order
    X_transformed = apply_model_pipeline(X, fitted_transformations)

    # Predict churn probability
    probabilities = model.predict_proba(X_transformed)

    # Find the probability column corresponding to class 1
    positive_class_index = list(model.classes_).index(1)
    churn_probability = probabilities[0, positive_class_index]

    # Apply the classification threshold
    prediction = int(churn_probability >= threshold)

    return {
        "churn_probability": float(churn_probability),
        "prediction": prediction,
        "prediction_label": "Churn" if prediction == 1 else "No Churn",
    }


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
