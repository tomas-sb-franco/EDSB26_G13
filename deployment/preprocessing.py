"""Reproduce exactly the fitted stages from pipeline.modeling.preprocess_model.

The transform() method never fits or modifies a transformer. The object must be
importable in the Hugging Face runtime along with the src.c_features modules.
"""

from __future__ import annotations

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.z_config import MODEL_PREPROCESSING
from src.c_transformers.outliers import fit_outliers, apply_outliers
from src.c_transformers.power_transformer import fit_skewness, apply_skewness
from src.c_transformers.encoding import fit_encoder, apply_encoder
from src.c_transformers.scaling import fit_scaler, apply_scaler


class ChurnPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self, model_name: str):
        self.model_name = model_name

    @staticmethod
    def _validate_numeric(frame: pd.DataFrame):
        remaining = frame.select_dtypes(
            include=["object", "category", "string"]
        ).columns.tolist()
        if remaining:
            raise ValueError(f"Unencoded categorical columns: {remaining}")
        return frame

    def fit(self, X: pd.DataFrame, y=None):
        # All fitting happens on the TRAINING data, never on validation or new profiles.
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X: pd.DataFrame, y=None, **fit_params):

        if not isinstance(X, pd.DataFrame):
            raise TypeError("Expected a pandas DataFrame")

        if X.columns.duplicated().any():
            raise ValueError("Duplicate column names found in input data.")

        mode = MODEL_PREPROCESSING[self.model_name]
        if mode not in {"none", "full", "encoding"}:
            raise ValueError(
                f"Unknown preprocessing mode {mode!r} for {self.model_name}"
            )
        self.mode_ = mode
        self.input_columns_ = list(X.columns)
        frame = X.copy()
        self.bounds_ = None
        self.transformers_ = None
        self.encoder_ = None
        self.encoded_cols_ = []
        self.scaler_ = None
        self.scaled_cols_ = []

        if mode == "full":
            self.bounds_ = fit_outliers(frame)
            frame = apply_outliers(frame, self.bounds_)
            self.transformers_ = fit_skewness(frame)
            frame = apply_skewness(frame, self.transformers_, save=False)

        if mode != "none":
            self.encoder_, self.encoded_cols_ = fit_encoder(frame)
            if self.encoded_cols_:
                frame = apply_encoder(
                    frame, self.encoder_, self.encoded_cols_, save=False
                )

        if mode == "full":
            self.scaler_, self.scaled_cols_ = fit_scaler(frame)
            frame = apply_scaler(frame, self.scaler_, self.scaled_cols_, save=False)

        if mode != "none":
            self._validate_numeric(frame)
        self.output_columns_ = list(frame.columns)
        return frame

    def transform(self, X: pd.DataFrame):
        if not hasattr(self, "output_columns_"):
            raise RuntimeError("ChurnPreprocessor must be fitted before transform")
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Expected a pandas DataFrame")
        missing = [col for col in self.input_columns_ if col not in X.columns]
        if missing:
            raise ValueError(f"Missing raw input columns: {missing}")
        frame = X.loc[:, self.input_columns_].copy()
        if self.mode_ == "full":
            frame = apply_outliers(frame, self.bounds_)
            frame = apply_skewness(frame, self.transformers_, save=False)
        if self.mode_ != "none" and self.encoded_cols_:
            frame = apply_encoder(frame, self.encoder_, self.encoded_cols_, save=False)
        if self.mode_ == "full":
            frame = apply_scaler(frame, self.scaler_, self.scaled_cols_, save=False)
        if self.mode_ != "none":
            self._validate_numeric(frame)
        # Refuse silent column mismatches rather than filling wrongly-encoded values.
        # Validate columns after preprocessing
        missing_columns = set(self.output_columns_) - set(frame.columns)
        extra_columns = set(frame.columns) - set(self.output_columns_)

        if missing_columns or extra_columns:
            raise ValueError(
                "Preprocessing column mismatch. "
                f"Missing: {sorted(missing_columns)}. "
                f"Extra: {sorted(extra_columns)}."
            )

        # Ensure the same column order used during training
        frame = frame[self.output_columns_]

        return frame
