from sklearn.model_selection import train_test_split
from src.config import SPLIT_DATA_DIR


def split_data(df, target=None, random_state=42):
    """
    Split dataset into:
    - Training set: 70%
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
    x_train, x_val, x_test, y_train, y_val, y_test
    """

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

    # STEP 1: 70% Train + 30% Temp (Validation + Test)
    x_train, x_temp, y_train, y_temp = train_test_split(
        x,
        y,
        test_size=0.30,
        stratify=y,
        random_state=random_state,
    )

    # STEP 2: Split remaining 30% into 15% Validation + 15% Test
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=random_state,
    )

    # Sanity check
    print("\nDataset Split")
    print("-" * 30)
    print(f"Train set:      {len(x_train)} rows ({len(x_train)/len(df):.1%})")
    print(f"Validation set: {len(x_val)} rows ({len(x_val)/len(df):.1%})")
    print(f"Test set:       {len(x_test)} rows ({len(x_test)/len(df):.1%})")

    print("\nTarget Distribution")
    print("-" * 30)

    print(f"Train:\n{(y_train.value_counts(normalize=True) * 100).round(2)}")

    print(f"\nValidation:\n{(y_val.value_counts(normalize=True) * 100).round(2)}")

    print(f"\nTest:\n{(y_test.value_counts(normalize=True) * 100).round(2)}")

    print("\nShapes")
    print("-" * 30)

    print(f"x_train: {x_train.shape}")
    print(f"x_val:   {x_val.shape}")
    print(f"x_test:  {x_test.shape}")

    # Save the split data to CSV files
    split_data_path.mkdir(
        parents=True, exist_ok=True
    )  # Ensure the split data directory exists

    x_train.to_csv(
        split_data_path / "Telco_customer_x_train.csv",
        index=False,
        sep=";",
    )

    x_val.to_csv(
        split_data_path / "Telco_customer_x_val.csv",
        index=False,
        sep=";",
    )

    x_test.to_csv(
        split_data_path / "Telco_customer_x_test.csv",
        index=False,
        sep=";",
    )

    y_train.to_csv(
        split_data_path / "Telco_customer_y_train.csv",
        index=False,
        sep=";",
    )

    y_val.to_csv(
        split_data_path / "Telco_customer_y_val.csv",
        index=False,
        sep=";",
    )

    y_test.to_csv(
        split_data_path / "Telco_customer_y_test.csv",
        index=False,
        sep=";",
    )

    return (
        x_train,
        y_train,
        x_val,
        y_val,
        x_test,
        y_test,
    )
