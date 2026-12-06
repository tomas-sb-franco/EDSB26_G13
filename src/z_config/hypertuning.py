# tuning

MODELS_TO_TUNE = [
    "XGBoost",
    "CatBoost",
    "LightGBM",
]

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
