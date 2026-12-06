from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier

from src.z_config.feature_selection import RANDOM_SEED
from src.z_config.model_pipelines import PIPELINES

# After model_evaluation
MODEL_THRESHOLDS = {
    "Logistic Regression": 0.44,
    "HistGradientBoosting": 0.30,
    "Random Forest": 0.61,
    "Decision Tree": 0.50,
    "K-Nearest Neighbors": 0.50,
    "Baseline (base rate)": 0.50,
    "XGBoost": 0.50,
    "CatBoost": 0.50,
    "LightGBM": 0.50,
}

# modeling

# Selected models (for training, evaluation and save if best model)
MODELS_SELECTED = [
    "Baseline (base rate)",
    "Logistic Regression",
    "Decision Tree",
    "Random Forest",
    "K-Nearest Neighbors",
    "HistGradientBoosting",
    "XGBoost",
    "CatBoost",
    "LightGBM",
]

"""
Model configurations for different machine learning models.

    class: The class of the model (e.g., LogisticRegression, RandomForestClassifier).
    params: A dictionary containing the hyperparameters for the model.
    pipeline: A list of dictionaries representing the preprocessing steps for the model, defined in src/z_config/pipelines.py
    feature_selection: ["All", "Keep", "Keep + Maybe"]
"""

# Define models hyperparameters
MODEL_CONFIGS = {
    "Baseline (base rate)": {
        "class": DummyClassifier,
        "params": {
            "strategy": "prior",  # Predicts the class that has the highest prior probability in the training set
        },
        "pipeline": [],
        "feature_selection": "Keep",
    },
    "Logistic Regression": {
        "class": LogisticRegression,
        "params": {
            "random_state": RANDOM_SEED,
            "max_iter": 1000,
            "solver": "lbfgs",
            "class_weight": None,
            "C": 1,
        },
        "pipeline": PIPELINES["Logistic Regression"],
        "feature_selection": "Keep",
    },
    "Decision Tree": {
        "class": DecisionTreeClassifier,
        "params": {
            "random_state": RANDOM_SEED,
            "max_depth": 5,
            "max_features": None,
            "min_samples_split": 2,
            "min_samples_leaf": 5,
            "class_weight": "balanced",
            "ccp_alpha": 0.0,
        },
        "pipeline": PIPELINES["Decision Tree"],
        "feature_selection": "Keep",
    },
    "Random Forest": {
        "class": RandomForestClassifier,
        "params": {
            "random_state": RANDOM_SEED,
            "n_estimators": 200,
            "n_jobs": -1,
            "min_samples_split": 10,
            "min_samples_leaf": 10,
            "max_features": 0.3,
            "max_depth": 10,
            "max_samples": None,
            "class_weight": "balanced",
        },
        "pipeline": PIPELINES["Random Forest"],
        "feature_selection": "Keep",
    },
    "K-Nearest Neighbors": {
        "class": KNeighborsClassifier,
        "params": {
            "n_neighbors": 31,
            "weights": "distance",
            "p": 1,
        },
        "pipeline": PIPELINES["K-Nearest Neighbors"],
        "feature_selection": "Keep",
    },
    "HistGradientBoosting": {
        "class": HistGradientBoostingClassifier,
        "params": {
            "random_state": RANDOM_SEED,
            "max_iter": 75,
            "learning_rate": 0.1,
            "min_samples_leaf": 40,
            "max_leaf_nodes": 15,
            "max_depth": 3,
            "l2_regularization": 0,
        },
        "pipeline": PIPELINES["HistGradientBoosting"],
        "feature_selection": "Keep",
    },
    "XGBoost": {
        "class": XGBClassifier,
        "params": {
            "random_state": RANDOM_SEED,
            "n_estimators": 150,
            "max_depth": 3,
            "learning_rate": 0.05,
            "subsample": 0.9,
            "colsample_bytree": 0.8,
            "min_child_weight": 3,
            "reg_lambda": 3,
            "reg_alpha": 1,
            "eval_metric": "logloss",
            "n_jobs": -1,
            "gamma": 0,
        },
        "pipeline": PIPELINES["XGBoost"],
        "feature_selection": "Keep",
    },
    "CatBoost": {
        "class": CatBoostClassifier,
        "params": {
            "random_seed": RANDOM_SEED,
            "iterations": 200,
            "depth": 5,
            "learning_rate": 0.03,
            "l2_leaf_reg": 5,
            "loss_function": "Logloss",
            "verbose": False,
            "thread_count": -1,
            "rsm": 0.7,
            "random_strength": 1,
            "allow_writing_files": False,
        },
        "pipeline": PIPELINES["CatBoost"],
        "feature_selection": "Keep",
    },
    "LightGBM": {
        "class": LGBMClassifier,
        "params": {
            "random_state": RANDOM_SEED,
            "n_estimators": 100,
            "max_depth": 3,
            "num_leaves": 7,
            "learning_rate": 0.1,
            "min_child_samples": 100,
            "min_split_gain": 1,
            "subsample": 1.0,
            "subsample_freq": 1,
            "colsample_bytree": 0.6,
            "reg_lambda": 1,
            "reg_alpha": 0.5,
            "verbosity": -1,
            "n_jobs": -1,
        },
        "pipeline": PIPELINES["LightGBM"],
        "feature_selection": "Keep",
    },
}
