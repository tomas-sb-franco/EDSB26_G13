from src.z_config.data_types import BINARY_COLUMNS, NOMINAL_COLUMNS, ORDINAL_COLUMNS

# We use K-Fold Cross-Validation with the default setting of 5 folds. This choice provides a good balance between computational
# efficiency and the reliability of the performance estimates.
# A fixed random seed is used to ensure reproducibility by keeping the data splits consistent across all experiments.

FAST_MODE = False

# Random seed for reproducibility
RANDOM_SEED = 42

# Define StratifiedKFold hyperparameters for cross-validation
SKF_N_SPLITS = 5
SKF_SHUFFLE = True

# Types of data columns for feature slection
categorical_features = NOMINAL_COLUMNS + ORDINAL_COLUMNS

# Binary features
binary_features = BINARY_COLUMNS

## Define hyperparameters for feature selection methods ##

# Chi-Square
CHI_ALPHA = 0.05

# Spearman Correlation
CORR_THRESHOLD = 0.8

# RFE
RFE_N_FEATURES = 10
RFE_MAX_ITER = 10000

# LASSO
LASSO_THRESHOLD = 0.001

# LOGISTIC REGRESSION L1
LR_L1_C = 0.1
LR_L1_THRESHOLD = 1e-6
LR_L1_MAX_ITER = 10000
