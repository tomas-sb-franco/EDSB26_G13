from src.z_config.data_types import CATEGORICAL_COLUMNS
from src.d_feat_select.d_preprocessing import process_num_feat
from src.d_feat_select.e_fold_selection import run_selection_methods


def run_fold_selection(X, y):

    n_splits = skf.get_n_splits(X, y)

    selection_counts = initialize_selection_counts(X)

    for fold, (train_index, val_index) in enumerate(skf.split(X, y), start=1):

        print(f"Processing Feature Selection fold {fold}/{n_splits}")

        X_train = X.iloc[train_index].copy()
        y_train = y.iloc[train_index].copy()

        # Exclude categorical features
        X_train_num = X_train.drop(columns=CATEGORICAL_COLUMNS, errors="ignore").copy()

        # 1. Preprocessing
        X_train_transformed = process_num_feat(X_train_num)

        # 2. Feature Selection
        selected_features = run_selection_methods(
            X_train=X_train_num,
            X_train_transformed=X_train_transformed,
            y_train=y_train,
        )

        # 3. Count selected features
        for method, features in selected_features.items():
            for feature in features:
                selection_counts[method][feature] += 1

    return selection_counts
