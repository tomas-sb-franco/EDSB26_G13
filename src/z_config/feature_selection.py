from src.z_config.data_types import BINARY_COLUMNS, NOMINAL_COLUMNS, ORDINAL_COLUMNS
from sklearn.model_selection import StratifiedKFold

# We use K-Fold Cross-Validation with the default setting of 5 folds. This choice provides a good balance between computational
# efficiency and the reliability of the performance estimates.
# A fixed random seed is used to ensure reproducibility by keeping the data splits consistent across all experiments.

RANDOM_SEED = 42
FAST_MODE = False

skf = StratifiedKFold(
    n_splits=5, random_state=RANDOM_SEED, shuffle=True
)  # tirar isto daqui e meter onde é utilziado (mfeature selection e tuning?)

# d_feat_select

# Types of data columns for feature slection
categorical_features = NOMINAL_COLUMNS + ORDINAL_COLUMNS

binary_features = BINARY_COLUMNS
