import pandas as pd
import numpy as np
from pathlib import Path
import scipy.stats as stats
from sklearn.model_selection import StratifiedKFold



# Choose DataFrame, Random Seed and Number of Splits for Cross-Validation


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Data directory
SPLIT_DATA_DIR = PROJECT_ROOT / "data" / "split"


# Restruturar frase: The DataFrame used for this analysis is df_engineered, which was created above in the Construct Data section. It contains all the newly created features, but it has not yet been imputed, clipped for outliers, corrected for skewness, or scaled. These preprocessing steps must be applied inside the cross-validation process to avoid data leakage.


# Load datasets
x_train_fs = pd.read_csv(SPLIT_DATA_DIR / "Telco_customer_X_train.csv",
                         sep=";"
                         )


y_train_fs = pd.read_csv(SPLIT_DATA_DIR / "Telco_customer_y_train.csv",
                         sep=";"
                         ).squeeze()




# We use K-Fold Cross-Validation with the default setting of 5 folds. This choice provides a good balance between computational efficiency and the reliability of the performance estimates.

# A fixed random seed is used to ensure reproducibility by keeping the data splits consistent across all experiments.


# Shared execution configuration
RANDOM_SEED = 42
FAST_MODE = False

np.random.seed(RANDOM_SEED)
print(f"Configured RANDOM_SEED={RANDOM_SEED} | FAST_MODE={FAST_MODE}")

skf = StratifiedKFold(n_splits = 5, random_state = RANDOM_SEED, shuffle = True)