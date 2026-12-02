import importlib

import joblib
import numpy as np
import pandas as pd
import pytest

from sklearn.linear_model import LogisticRegression

# Import modules
train_model_module = importlib.import_module("src.e_modeling.train_model")
model_pipeline_module = importlib.import_module("src.e_modeling.model_pipeline")
evaluate_model_module = importlib.import_module("src.e_modeling.evaluate_model")
inference_module = importlib.import_module("src.f_inference.inference")
load_model_module = importlib.import_module("src.f_inference.load_model")


# 0.1 Fixtures - create small datasets and fitted models for testing
@pytest.fixture
def training_data():
    """Create a small dataset for testing model functionality."""

    X = pd.DataFrame(
        {
            "Monthly Charge": [20, 25, 30, 35, 45, 50, 55, 60],
            "Tenure in Months": [1, 2, 3, 4, 5, 6, 7, 8],
        }
    )

    y = pd.Series([0, 0, 0, 0, 1, 1, 1, 1])

    return X, y


@pytest.fixture
def fitted_model(training_data):
    """Return a fitted Logistic Regression model."""

    X, y = training_data

    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X, y)

    return model


# 0.2 Helper functions for pipeline tests
def fit_add_constant(X, value=0):
    """Return the parameters required by the transformation."""

    return {"value": value}


def apply_add_constant(X, value=0):
    """Add a constant to Monthly Charge."""

    X = X.copy()
    X["Monthly Charge"] += value

    return X


# 1. Model training
def test_fit_model(training_data, monkeypatch):
    """Test whether fit_model correctly trains a configured model."""

    X, y = training_data

    # Use a simple model configuration for this test
    monkeypatch.setattr(
        train_model_module,
        "MODEL_CONFIGS",
        {
            "Test Logistic Regression": {
                "class": LogisticRegression,
                "params": {
                    "random_state": 42,
                    "max_iter": 1000,
                },
            }
        },
    )

    model = train_model_module.fit_model(
        model_name="Test Logistic Regression",
        X_train=X,
        y_train=y,
    )

    assert isinstance(model, LogisticRegression)
    assert list(model.classes_) == [0, 1]


def test_fit_model_invalid_name(training_data, monkeypatch):
    """Test whether fit_model rejects unknown model names."""

    X, y = training_data

    monkeypatch.setattr(
        train_model_module,
        "MODEL_CONFIGS",
        {},
    )

    with pytest.raises(ValueError, match="not found"):
        train_model_module.fit_model(
            model_name="Unknown Model",
            X_train=X,
            y_train=y,
        )


# --------------------------------------------------
# 2. Model application
# --------------------------------------------------


def test_apply_model_returns_valid_probabilities(training_data, fitted_model):
    """Test whether apply_model returns valid churn probabilities."""

    X, _ = training_data

    probabilities = train_model_module.apply_model(
        X,
        fitted_model,
    )

    assert len(probabilities) == len(X)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()


# --------------------------------------------------
# 3. Model pipeline
# --------------------------------------------------


def test_fit_and_apply_model_pipeline(training_data, monkeypatch):
    """Test whether the model pipeline fits and applies transformations."""

    X, _ = training_data

    monkeypatch.setattr(
        model_pipeline_module,
        "MODEL_CONFIGS",
        {
            "Test Model": {
                "pipeline": [
                    {
                        "name": "add_constant",
                        "fit": fit_add_constant,
                        "apply": apply_add_constant,
                        "params": {"value": 5},
                    }
                ]
            }
        },
    )

    # Fit the transformation
    X_transformed, fitted_steps = model_pipeline_module.fit_model_pipeline(
        X,
        model_name="Test Model",
    )

    assert isinstance(X_transformed, pd.DataFrame)
    assert len(fitted_steps) == 1
    assert fitted_steps[0]["name"] == "add_constant"

    # Check that the transformation was applied
    pd.testing.assert_series_equal(
        X_transformed["Monthly Charge"],
        X["Monthly Charge"] + 5,
        check_names=True,
    )

    # Apply the already fitted transformation to new data
    X_validation = X.iloc[:2].copy()

    X_validation_transformed = model_pipeline_module.apply_model_pipeline(
        X_validation,
        fitted_steps,
    )

    assert len(X_validation_transformed) == 2

    pd.testing.assert_series_equal(
        X_validation_transformed["Monthly Charge"],
        X_validation["Monthly Charge"] + 5,
        check_names=True,
    )


# --------------------------------------------------
# 4. Model evaluation
# --------------------------------------------------


def test_evaluate_model(training_data, fitted_model):
    """Test whether evaluate_model returns the expected metrics."""

    X, y = training_data

    results = evaluate_model_module.evaluate_model(
        model_name="Test Logistic Regression",
        fitted_model=fitted_model,
        X=X,
        y=y,
        dataset_name="validation",
        threshold=0.5,
    )

    assert isinstance(results, pd.DataFrame)
    assert len(results) == 1

    assert results.loc[0, "model"] == "Test Logistic Regression"
    assert results.loc[0, "dataset"] == "validation"

    assert results["roc_auc"].notna().all()
    assert results["accuracy"].notna().all()


# --------------------------------------------------
# 5. Churn inference
# --------------------------------------------------


def test_predict_churn_with_single_customer(training_data, fitted_model):
    """Test churn prediction for a single customer."""

    X, _ = training_data

    customer = X.iloc[0].to_dict()

    result = inference_module.predict_churn(
        customer_data=customer,
        model=fitted_model,
        fitted_transformations=[],
        selected_features=list(X.columns),
        threshold=0.5,
    )

    assert isinstance(result, pd.DataFrame)
    assert len(result) == 1

    assert list(result.columns) == [
        "churn_probability",
        "prediction",
        "prediction_label",
    ]

    assert 0 <= result.iloc[0]["churn_probability"] <= 1
    assert result.iloc[0]["prediction"] in [0, 1]
    assert result.iloc[0]["prediction_label"] in ["Churn", "No Churn"]


def test_predict_churn_with_multiple_customers(training_data, fitted_model):
    """Test churn prediction for multiple customers."""

    X, _ = training_data

    customers = X.iloc[:3].copy()

    result = inference_module.predict_churn(
        customer_data=customers,
        model=fitted_model,
        fitted_transformations=[],
        selected_features=list(X.columns),
        threshold=0.5,
    )

    assert len(result) == 3
    assert result["churn_probability"].between(0, 1).all()
    assert result["prediction"].isin([0, 1]).all()


def test_predict_churn_respects_threshold(training_data, fitted_model):
    """Test whether predictions use the supplied threshold."""

    X, _ = training_data

    threshold = 0.7

    result = inference_module.predict_churn(
        customer_data=X,
        model=fitted_model,
        fitted_transformations=[],
        selected_features=list(X.columns),
        threshold=threshold,
    )

    expected_predictions = (result["churn_probability"] >= threshold).astype(int)

    np.testing.assert_array_equal(
        result["prediction"].to_numpy(),
        expected_predictions.to_numpy(),
    )


def test_predict_churn_missing_features(training_data, fitted_model):
    """Test whether inference rejects missing required features."""

    X, _ = training_data

    customer = {
        "Monthly Charge": 50,
    }

    with pytest.raises(ValueError, match="Missing required features"):
        inference_module.predict_churn(
            customer_data=customer,
            model=fitted_model,
            fitted_transformations=[],
            selected_features=list(X.columns),
            threshold=0.5,
        )


def test_predict_churn_empty_dataframe(training_data, fitted_model):
    """Test whether inference rejects an empty DataFrame."""

    X, _ = training_data

    with pytest.raises(ValueError, match="cannot be empty"):
        inference_module.predict_churn(
            customer_data=pd.DataFrame(columns=X.columns),
            model=fitted_model,
            fitted_transformations=[],
            selected_features=list(X.columns),
            threshold=0.5,
        )


def test_predict_churn_invalid_input(fitted_model):
    """Test whether inference rejects unsupported input types."""

    with pytest.raises(TypeError, match="must be a dictionary or pandas DataFrame"):
        inference_module.predict_churn(
            customer_data="invalid input",
            model=fitted_model,
            fitted_transformations=[],
            selected_features=["Monthly Charge"],
            threshold=0.5,
        )


# --------------------------------------------------
# 6. Model loading
# --------------------------------------------------


def test_load_model_from_local_artifact(
    tmp_path,
    fitted_model,
    monkeypatch,
):
    """Test whether load_model loads a local model artifact."""

    local_path = tmp_path / "churn_model.joblib"
    space_path = tmp_path / "space_model.joblib"

    artifact = {
        "model": fitted_model,
        "pipeline": [],
        "selected_features": [
            "Monthly Charge",
            "Tenure in Months",
        ],
        "metadata": {"source": "local"},
        "threshold": 0.5,
    }

    joblib.dump(artifact, local_path)

    monkeypatch.setattr(
        load_model_module,
        "local_model_path",
        local_path,
    )

    monkeypatch.setattr(
        load_model_module,
        "space_model_path",
        space_path,
    )

    model, pipeline, features, metadata, threshold = load_model_module.load_model()

    assert isinstance(model, LogisticRegression)
    assert pipeline == []
    assert features == artifact["selected_features"]
    assert metadata["source"] == "local"
    assert threshold == 0.5


def test_load_model_prefers_space_artifact(
    tmp_path,
    fitted_model,
    monkeypatch,
):
    """Test whether the Space artifact takes priority when available."""

    local_path = tmp_path / "local_model.joblib"
    space_path = tmp_path / "space_model.joblib"

    local_artifact = {
        "model": fitted_model,
        "pipeline": [],
        "selected_features": [],
        "metadata": {"source": "local"},
        "threshold": 0.5,
    }

    space_artifact = {
        "model": fitted_model,
        "pipeline": [],
        "selected_features": [],
        "metadata": {"source": "space"},
        "threshold": 0.6,
    }

    joblib.dump(local_artifact, local_path)
    joblib.dump(space_artifact, space_path)

    monkeypatch.setattr(
        load_model_module,
        "local_model_path",
        local_path,
    )

    monkeypatch.setattr(
        load_model_module,
        "space_model_path",
        space_path,
    )

    _, _, _, metadata, threshold = load_model_module.load_model()

    assert metadata["source"] == "space"
    assert threshold == 0.6
