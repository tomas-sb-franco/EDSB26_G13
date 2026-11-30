from sklearn.model_selection import train_test_split
from src.z_config.dir import SPLIT_DATA_DIR


def split_data(df, target=None, random_state=42, verbose=False):
    """
    Split dataset into:
    - Training: 70%
    - Validation set: 15%
    - Test set: 15%

    Using stratified sampling to preserve target distribution.

    Parameters
    ----------
    df : pd.DataFrame
        Full dataset.

    target : str
        Name of target column.

    random_state : int
        Random seed for reproducible splits.

    Returns
    -------
    x_train, x_validation, x_test, y_train, y_validation, y_test
    """

    if verbose == True:
        print("\nSplitting data into training, validation, and test sets...")

    # Define the path to the split data directory
    split_data_path = SPLIT_DATA_DIR

    # Check if target is provided
    if target is None:
        raise ValueError(
            "A target column must be provided. Example: target='Customer Status'"
        )

    # Features and target
    x = df.drop(columns=[target])
    y = df[target]

    # First split: 70% Training / 30% Validation + Test
    x_train, x_temp, y_train, y_temp = train_test_split(
        x,
        y,
        test_size=0.30,
        stratify=y,
        random_state=random_state,
    )

    # Second split: 15% Validation / 15% Test
    x_validation, x_test, y_validation, y_test = train_test_split(
        x_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=random_state,
    )

    if verbose == True:
        # Sanity check
        print("\nDataset Split")
        print("-" * 30)

        for name, X in [
            ("Training", x_train),
            ("Validation", x_validation),
            ("Test", x_test),
        ]:
            print(f"{name}: {len(X)} rows ({len(X)/len(df):.1%})")

        print("\nTarget Distribution")
        print("-" * 30)

        for name, target_values in [
            ("Training", y_train),
            ("Validation", y_validation),
            ("Test", y_test),
        ]:
            print(
                f"\n{name}:\n{(target_values.value_counts(normalize=True) * 100).round(2)}"
            )

        print("\nShapes")
        print("-" * 30)
        print(f"x_train:      {x_train.shape}")
        print(f"x_validation: {x_validation.shape}")
        print(f"x_test:       {x_test.shape}")

    # Save the split data to CSV files
    split_data_path.mkdir(
        parents=True, exist_ok=True
    )  # Ensure the split data directory exists

    datasets = {
        "x_train": x_train,
        "y_train": y_train,
        "x_validation": x_validation,
        "y_validation": y_validation,
        "x_test": x_test,
        "y_test": y_test,
    }

    for name, data in datasets.items():
        data.to_csv(
            SPLIT_DATA_DIR / f"Telco_customer_{name}.csv",
            index=False,
            sep=";",
        )

    if verbose == True:
        print("Data split completed successfully.")

    return (x_train, x_validation, x_test, y_train, y_validation, y_test)
