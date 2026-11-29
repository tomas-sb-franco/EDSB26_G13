# PIPELINES

# Logistic Regression Pipeline
LR_PIPELINE = [
    # No Missing Values
    # {
    #     "name": "imputation",
    #     "fit": fit_imputation,
    #     "apply": apply_imputation,
    #     "params": {"strategy": "median"}
    # },
    {
        "name": "skewness",
        "fit": fit_skewness,
        "apply": apply_skewness,
        "params": {"threshold": 1.0, "method": "log"},
    },
    {
        "name": "outliers",
        "fit": fit_outliers,
        "apply": apply_outliers,
        "params": {"method": "winsorization"},
    },
    {
        "name": "encoding",
        "fit": fit_encoding,
        "apply": apply_encoding,
        "params": {"method": "onehot"},
    },
    {
        "name": "scaling",
        "fit": fit_scaling,
        "apply": apply_scaling,
        "params": {"method": "standard"},
    },
]

# Random Forest Pipeline
RF_PIPELINE = [
    {
        "name": "imputation",
        "fit": fit_imputation,
        "apply": apply_imputation,
        "params": {"strategy": "median"},
    },
    {
        "name": "encoding",
        "fit": fit_encoding,
        "apply": apply_encoding,
        "params": {"method": "onehot"},
    },
]

# HistGradientBoosting Pipeline
CATBOOST_PIPELINE = [
    {
        "name": "categorical_missing",
        "fit": fit_categorical_missing,
        "apply": apply_categorical_missing,
        "params": {"strategy": "constant"},
    }
]

# XGBoost Pipeline
XGB_PIPELINE = [
    {
        "name": "imputation",
        "fit": fit_imputation,
        "apply": apply_imputation,
        "params": {"strategy": "median"},
    },
    {
        "name": "encoding",
        "fit": fit_encoding,
        "apply": apply_encoding,
        "params": {"method": "onehot"},
    },
]

# Dictionary mapping the model names to their respective pipelines
PIPELINES = {
    "LR": LR_PIPELINE,
    "RF": RF_PIPELINE,
    "CATBOOST": CATBOOST_PIPELINE,
    "XGBOOST": XGB_PIPELINE,
}
