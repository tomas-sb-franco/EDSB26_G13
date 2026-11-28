from pathlib import Path
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold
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

# Define the base directory and repository root
SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent

# Define the data directories
DATA_DIR = REPO_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
MERGED_DATA_DIR = DATA_DIR / "merged"
CLEANED_DATA_DIR = DATA_DIR / "cleaned"
ENGINEERED_DATA_DIR = DATA_DIR / "engineered"
SPLIT_DATA_DIR = DATA_DIR / "split"
PWTRANSFORMED_DATA_DIR = DATA_DIR / "power_transformed"
ENCODED_DATA_DIR = DATA_DIR / "encoded"
SCALED_DATA_DIR = DATA_DIR / "scaled"
CATEGORICAL_FEATURES_DIR = DATA_DIR / "a_categorical_features"  # ainda em teste
CORRELATION_DIR = DATA_DIR / "b_correlation"  # ainda em teste
NUMERICAL_FEATURES_DIR = DATA_DIR / "c_numerical_features"  # ainda em teste

# Other directories
REPORTS_DIR = REPO_ROOT / "reports"
BEST_MODEL_DIR = REPO_ROOT / "models" / "best_model"

# Define target column name
TARGET_COLUMN = "Customer Status"  # Set this to the actual target column name, e.g., "Customer Status"

# Define baseline parameters (used by transformer and outlier detection functions)
CARDINALITY_THRESHOLD = 25  # Exclude low-cardinality numerical features
ZERO_RATIO_THRESHOLD = 0.90  # Exclude zero-inflated features

# Define data transformer parameters for fitting function
SKEW_THRESHOLD = 0.75  # Applied to features with moderately high to severe skewness

# Define parameters for encoding
MAX_CARDINALITY = 10  # Maximum cardinality
MIN_FREQUENCY = 0.03  # Minimum frequency

# Define parameters for scaling
SCALER_TYPE = "standard"  # Scaler type: "standard", "minmax" or "robust".

# Define parameters for outlier detection
IQR_FACTOR = 1.5  # Interquartile range factor for outlier detection

# Type of data columns

NOMINAL_COLUMNS = [
    "City",
    "ZIP Code",
    "Offer",
    "Internet Type",
    "Contract",
    "Payment Method",
    "Zip Code Region",
]

ORDINAL_COLUMNS = [
    "Age Category",  # Feature engineered from Age column
    "Referral Category",  # Feature engineered from Number of Referrals column
    "Population Category",  # Feature engineered from Population column
    "Tenure Category",  # Feature engineered from Tenure in Months column
    "Months Until Expiry Category",  # Feature engineered from Months Until Expiry column
]

BINARY_COLUMNS = [
    "Married",
    "Dependents",
    "Phone Service",
    "Multiple Lines",
    "Internet Service",
    "Online Security",
    "Online Backup",
    "Device Protection Plan",
    "Premium Tech Support",
    "Streaming TV",
    "Streaming Movies",
    "Streaming Music",
    "Unlimited Data",
    "Paperless Billing",
    "Female",
]

CONTINUOUS_COLUMNS = [
    "Avg Monthly Long Distance Charges",
    "Monthly Charge",
    "Total Charges",
    "Total Refunds",
    "Total Long Distance Charges",
    "Total Revenue",
]

INTEGER_COLUMNS = [
    "Age",
    "Number of Referrals",
    "Tenure in Months",
    "Avg Monthly GB Download",
    "Total Extra Data Charges",
    "CLTV",
    "Population",
    "Core Services Score",  # Feature engineered from the number of core services a customer has (Phone Service and Internet Service)
    "Add-on Services Score",  # Feature engineered from the number of add-on services a customer has (Online Security, Online Backup, etc)
    "Revenue per Tenure",  # Feature engineered from Total Revenue and Tenure in Months columns
    "Months Until Expiry",  # Feature engineered from Contract and Tenure in Months columns
]

# d_feat_select

# Types of data columns for feature slection
categorical_features = NOMINAL_COLUMNS + ORDINAL_COLUMNS

binary_features = BINARY_COLUMNS

# We use K-Fold Cross-Validation with the default setting of 5 folds. This choice provides a good balance between computational
# efficiency and the reliability of the performance estimates.
# A fixed random seed is used to ensure reproducibility by keeping the data splits consistent across all experiments.

RANDOM_SEED = 42
FAST_MODE = False

skf = StratifiedKFold(n_splits=5, random_state=RANDOM_SEED, shuffle=True)   # tirar isto daqui e meter onde é utilziado (mfeature selection e tuning?)

# e_models


# Define statistical fields for model evaluation
MODEL_STATS = [
    "date",
    "model",
    "dataset",
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
    "log_loss",
    "brier",
    "matthews_corrcoef",
    "note",
]

#

# Selected models for training and evaluation
MODELS_SELECTED = [
    "Baseline (base rate)",
    "Logistic Regression",
    "Decision Tree",
    "Random Forest",
    "HistGradientBoosting",
    "K-Nearest Neighbors",
    "XGBoost", # acrescentado posteriormente
    "CatBoost", # acrescentado posteriormente
    "LightGBM", # acrescentado posteriormente
]

MODEL_PREPROCESSING = {
    "Baseline (base rate)": "none",
    "Logistic Regression": "full",
    "Decision Tree": "encoding",
    "Random Forest": "encoding",
    "HistGradientBoosting": "encoding",
    "K-Nearest Neighbors": "full",
    "XGBoost": "encoding",  # acrescentado posteriormente
    "CatBoost": "encoding", # acrescentado posteriormente
    "LightGBM": "encoding", # acrescentado posteriormente
}

#tuning

# define parameters for tuning

MODEL_PARAM_GRIDS = {
    "Logistic Regression": {
    "C": [0.001, 0.01, 0.1, 1, 10, 100],
    "class_weight": [None, "balanced"],
    "solver": ["saga"],
    "l1_ratio": [0.0, 0.5, 1.0],
},


    "Decision Tree": {
        "max_depth": [3, 5, 10, 15, 20, None],
        "min_samples_split": [2, 5, 10, 20],
        "min_samples_leaf": [1, 2, 5, 10],
        "max_features": [None, "sqrt", "log2"],
        "class_weight": [None, "balanced"],
        "ccp_alpha": [0.0, 0.001, 0.01],
    },

    "Random Forest": {
        "n_estimators": [200, 300, 500],
        "max_depth": [5, 7, 10, 12],
        "min_samples_split": [10, 20, 30, 40],
        "min_samples_leaf": [5, 8, 10, 15, 20],
        "max_features": [0.3, 0.5, 0.7],
        "max_samples": [0.7, 0.85, None],
        "class_weight": [None, "balanced", "balanced_subsample"],
    },

    "HistGradientBoosting": {
        "max_iter": [75, 100, 150, 200],
        "learning_rate": [0.03, 0.05, 0.1, 0.15],
        "max_leaf_nodes": [7, 10, 15, 20],
        "max_depth": [2, 3, 4],
        "min_samples_leaf": [10, 20, 30, 40],
        "l2_regularization": [0.0, 0.1, 1.0, 5.0],
    },


    "K-Nearest Neighbors": {
        "n_neighbors": [3, 5, 7, 11, 15, 21, 31],
        "weights": ["uniform", "distance"],
        "p": [1, 2],
    },

    # "XGBoost": {
    # "n_estimators": [100, 200, 300, 400, 600],
    # "max_depth": [2, 3, 4, 5],
    # "learning_rate": [0.01, 0.03, 0.05, 0.1],
    # "min_child_weight": [3, 5, 10, 15],
    # "gamma": [0, 0.1, 0.3, 0.5],
    # "subsample": [0.7, 0.8, 0.9, 1.0],
    # "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    # "reg_alpha": [0, 0.1, 0.5, 1],
    # "reg_lambda": [1, 3, 5, 10],
    # },

    # "CatBoost": {
    # "iterations": [150, 250, 350, 500, 700],
    # "depth": [3, 4, 5, 6],
    # "learning_rate": [0.01, 0.03, 0.05, 0.1],
    # "l2_leaf_reg": [3, 5, 8, 12, 20],
    # "random_strength": [0, 0.5, 1, 2, 5],
    # "rsm": [0.7, 0.8, 0.9, 1.0],
    # },

    # "LightGBM": {
    # "n_estimators": [100, 200, 300, 400, 600],
    # "max_depth": [2, 3, 4, 5, 6],
    # "num_leaves": [7, 15, 31],
    # "learning_rate": [0.01, 0.03, 0.05, 0.1],
    # "min_child_samples": [20, 40, 60, 80, 100],
    # "min_split_gain": [0, 0.1, 0.3, 0.5],
    # "subsample": [0.7, 0.8, 0.9, 1.0],
    # "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    # "reg_alpha": [0, 0.1, 0.5, 1],
    # "reg_lambda": [1, 3, 5, 10],
    # }

"XGBoost": {
    "n_estimators": [150, 250, 400, 600, 800],
    "max_depth": [2, 3, 4, 5],
    "learning_rate": [0.01, 0.03, 0.05, 0.1],
    "min_child_weight": [3, 5, 7, 10, 15],
    "gamma": [0, 0.5, 1, 2, 3],
    "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
    "reg_alpha": [0, 0.5, 1, 2, 5],
    "reg_lambda": [3, 5, 10, 15, 20],
},

"CatBoost": {
    "iterations": [200, 350, 500, 700, 900],
    "depth": [3, 4, 5, 6],
    "learning_rate": [0.01, 0.02, 0.03, 0.05],
    "l2_leaf_reg": [5, 10, 15, 20, 30],
    "random_strength": [1, 2, 3, 5, 10],
    "rsm": [0.6, 0.7, 0.8, 0.9, 1.0],
},

"LightGBM": {
    "n_estimators": [100, 150, 200, 300, 400],
    "max_depth": [3, 4, 5, 6],
    "num_leaves": [5, 7, 10, 15],
    "learning_rate": [0.01, 0.03, 0.05, 0.1],
    "min_child_samples": [30, 40, 60, 80, 100],
    "min_split_gain": [0, 0.1, 0.3, 0.5, 1],
    "subsample": [0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
    "reg_alpha": [0, 0.1, 0.5, 1, 3],
    "reg_lambda": [1, 3, 5, 10, 15],
},

}


MODELS_TO_TUNE = [
    "XGBoost",
    "CatBoost",
    "LightGBM",
]

# modeling

# Define models hyperparameters


MODEL_CONFIGS = {
    "Baseline (base rate)": {
        "class": DummyClassifier,
        "params": {
            "strategy": "prior",  # Predicts the class that has the highest prior probability in the training set
        },
    },
    "Logistic Regression": {
        "class": LogisticRegression,
        "params": {
            "random_state": RANDOM_SEED,
            "max_iter": 1000,
            "solver": 'lbfgs',
            'class_weight': None,
            'C': 1,
        },
    },

# Parametros Rosa

    # "Logistic Regression": {
    #     "class": LogisticRegression,
    #     "params": {
    #         "random_state": RANDOM_SEED,
    #         "max_iter": 1000,
    #     },
    # },


    "Decision Tree": {
        "class": DecisionTreeClassifier,
        "params": {
            "random_state": RANDOM_SEED,
            "max_depth": 5,
            'max_features': None,
            "min_samples_split": 2,
            "min_samples_leaf": 5,
            "class_weight": 'balanced',
            'ccp_alpha': 0.0,
        },
    },
    "Random Forest": {
        "class": RandomForestClassifier,
        "params": {
            "random_state": RANDOM_SEED,
            "n_estimators": 200,
            "n_jobs": -1,
            'min_samples_split': 10,
            'min_samples_leaf': 10,
            'max_features': 0.3,
            'max_depth': 10,
            'max_samples': None,
            'class_weight': 'balanced'
        },
    },

    # Parametros Rosa

    # "Random Forest": {
    #     "class": RandomForestClassifier,
    #     "params": {
    #         "random_state": RANDOM_SEED,
    #         "n_estimators": 500,
    #         "n_jobs": -1,
    #     },
    # },


    "HistGradientBoosting": {
        "class": HistGradientBoostingClassifier,
        "params": {
            "random_state": RANDOM_SEED,
            "max_iter": 75,
            "learning_rate": 0.1,
            'min_samples_leaf': 40,
            'max_leaf_nodes': 15, 
            'max_depth': 3,
            'l2_regularization': 0,
        },
    },

    # Parametros Rosa
    # "HistGradientBoosting": {
    #         "class": HistGradientBoostingClassifier,
    #         "params": {
    #             "random_state": RANDOM_SEED,
    #             "max_iter": 100,
    #             "learning_rate": 0.1,
    #         },
    #     },

    "K-Nearest Neighbors": {
        "class": KNeighborsClassifier,
        "params": {
            "n_neighbors": 31,
            "weights": "distance",
            "p": 1,
        },
    },
    # acrescentados posteriormente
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
            'random_strength': 1,
            "allow_writing_files": False,
        },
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
            'min_split_gain': 1,
            "subsample": 1.0,
            "subsample_freq": 1,
            "colsample_bytree": 0.6,
            "reg_lambda": 1,
            'reg_alpha': 0.5,
            "verbosity": -1,
            "n_jobs": -1,
        },
    },

}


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



# Models to analyse with Permutation Importance and SHAP
MODELS_TO_EXPLAIN = MODELS_SELECTED.copy()