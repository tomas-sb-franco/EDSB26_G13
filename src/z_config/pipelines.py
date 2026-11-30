# Power Transformer
from src.c_transformers.power_transformer import fit_skewness, apply_skewness
from src.z_config.transformers import (
    SKEW_THRESHOLD,
    CARDINALITY_THRESHOLD,
    ZERO_RATIO_THRESHOLD,
)

# Outliers
from src.c_transformers.outliers import fit_outliers, apply_outliers
from src.z_config.transformers import IQR_FACTOR

# Encoding
from src.c_transformers.encoding import fit_encoding, apply_encoding
from src.z_config.transformers import MAX_CARDINALITY, MIN_FREQUENCY

# Scaling
from src.c_transformers.scaling import fit_scaling, apply_scaling
from src.z_config.transformers import SCALER_TYPE

# PIPELINES

# Logistic Regression Pipeline
LR_PIPELINE = [
    {
        "name": "outliers",
        "fit": fit_outliers,
        "apply": apply_outliers,
        "params": {
            "iqr_factor": IQR_FACTOR,
            "cardinality_threshold": CARDINALITY_THRESHOLD,
            "zero_ratio_threshold": ZERO_RATIO_THRESHOLD,
        },
    },
    {
        "name": "power_transformer",
        "fit": fit_skewness,
        "apply": apply_skewness,
        "params": {
            "skew_threshold": SKEW_THRESHOLD,
            "max_cardinality": CARDINALITY_THRESHOLD,
            "max_zero_ratio": ZERO_RATIO_THRESHOLD,
        },
    },
    {
        "name": "encoding",
        "fit": fit_encoding,
        "apply": apply_encoding,
        "params": {
            "max_cardinality": MAX_CARDINALITY,
            "frequency": MIN_FREQUENCY,
        },
    },
    {
        "name": "scaling",
        "fit": fit_scaling,
        "apply": apply_scaling,
        "params": {"scaler_type": "standard"},
    },
]


# Random Forest Pipeline
RF_PIPELINE = [
    {
        "name": "encoding",
        "fit": fit_encoding,
        "apply": apply_encoding,
        "params": {
            "max_cardinality": MAX_CARDINALITY,
            "frequency": MIN_FREQUENCY,
        },
    },
]


# CatBoost Pipeline
CATBOOST_PIPELINE = [
    {
        "name": "encoding",
        "fit": fit_encoding,
        "apply": apply_encoding,
        "params": {
            "max_cardinality": MAX_CARDINALITY,
            "frequency": MIN_FREQUENCY,
        },
    },
]


# XGBoost Pipeline
XGB_PIPELINE = [
    {
        "name": "encoding",
        "fit": fit_encoding,
        "apply": apply_encoding,
        "params": {
            "max_cardinality": MAX_CARDINALITY,
            "frequency": MIN_FREQUENCY,
        },
    },
]


# Decision Tree Pipeline
DT_PIPELINE = [
    {
        "name": "encoding",
        "fit": fit_encoding,
        "apply": apply_encoding,
        "params": {
            "max_cardinality": MAX_CARDINALITY,
            "frequency": MIN_FREQUENCY,
        },
    },
]


# K-Nearest Neighbors Pipeline
KNN_PIPELINE = [
    {
        "name": "outliers",
        "fit": fit_outliers,
        "apply": apply_outliers,
        "params": {
            "iqr_factor": IQR_FACTOR,
            "cardinality_threshold": CARDINALITY_THRESHOLD,
            "zero_ratio_threshold": ZERO_RATIO_THRESHOLD,
        },
    },
    {
        "name": "power_transformer",
        "fit": fit_skewness,
        "apply": apply_skewness,
        "params": {
            "skew_threshold": SKEW_THRESHOLD,
            "max_cardinality": CARDINALITY_THRESHOLD,
            "max_zero_ratio": ZERO_RATIO_THRESHOLD,
        },
    },
    {
        "name": "encoding",
        "fit": fit_encoding,
        "apply": apply_encoding,
        "params": {
            "max_cardinality": MAX_CARDINALITY,
            "frequency": MIN_FREQUENCY,
        },
    },
    {
        "name": "scaling",
        "fit": fit_scaling,
        "apply": apply_scaling,
        "params": {"scaler_type": "standard"},
    },
]


# LightGBM Pipeline
LGBM_PIPELINE = [
    {
        "name": "encoding",
        "fit": fit_encoding,
        "apply": apply_encoding,
        "params": {
            "max_cardinality": MAX_CARDINALITY,
            "frequency": MIN_FREQUENCY,
        },
    },
]


# HistGradientBoosting Pipeline
HGB_PIPELINE = [
    {
        "name": "encoding",
        "fit": fit_encoding,
        "apply": apply_encoding,
        "params": {
            "max_cardinality": MAX_CARDINALITY,
            "frequency": MIN_FREQUENCY,
        },
    },
]


PIPELINES = {
    "Logistic Regression": LR_PIPELINE,
    "Random Forest": RF_PIPELINE,
    "CatBoost": CATBOOST_PIPELINE,
    "XGBoost": XGB_PIPELINE,
    "Decision Tree": DT_PIPELINE,
    "K-Nearest Neighbors": KNN_PIPELINE,
    "LightGBM": LGBM_PIPELINE,
    "HistGradientBoosting": HGB_PIPELINE,
}
