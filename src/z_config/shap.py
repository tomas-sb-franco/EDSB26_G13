# 1. GENERAL SETTINGS
# Random seed for reproducibility of SHAP results
SHAP_RANDOM_STATE = 42

# Number of observations used as background data
SHAP_BACKGROUND_SIZE = 200

# Maximum number of test observations to explain
SHAP_MAX_SAMPLES = 500


# 2. EXPLAINER SETTINGS
# Models supported by TreeExplainer
SHAP_TREE_MODELS = [
    "DecisionTreeClassifier",
    "RandomForestClassifier",
    "HistGradientBoostingClassifier",
    "XGBClassifier",
    "CatBoostClassifier",
    "LGBMClassifier",
]

# Models explained using a model-agnostic approach
# This also acts as a fallback if TreeExplainer fails.
SHAP_MODEL_AGNOSTIC_MODELS = [
    "KNeighborsClassifier",
    "LogisticRegression",
]

# Number of permutation cycles for PermutationExplainer
SHAP_PERMUTATION_CYCLES = 5


# 3. ANALYSIS SETTINGS
SHAP_ANALYSES = {
    "feature_importance": True,
    "beeswarm": True,
    "dependence": True,
}

# Number of features displayed in summary plots
SHAP_MAX_FEATURES = 15

# Number of top features for dependence plots
SHAP_DEPENDENCE_FEATURES = 5


# 4. OUTPUT SETTINGS
SHAP_SAVE_PLOTS = True
SHAP_SAVE_CSV = True
SHAP_SHOW_PLOTS = False
