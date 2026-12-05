import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"


def split_data(full: pd.DataFrame, y_train: pd.DataFrame, n_train: int):

    if not 0 < n_train < len(full):
        raise ValueError(
            "n_train must be between 0 and len(full)."
        )

    X_train = full.iloc[:n_train].copy()

    X_test = full.iloc[n_train:].copy()

    eda_data = X_train.copy()
    eda_data["is_fraud"] = y_train.to_numpy().astype(int)

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    X_train.to_parquet(
        DATA_DIR / "X_train.parquet",
        index=False
    )

    X_test.to_parquet(
        DATA_DIR / "X_test.parquet",
        index=False
    )

    eda_data.to_csv(
        DATA_DIR / "eda_data.csv",
        index=False
    )

    print("Processed data saved successfully.")

    return X_train, X_test, eda_data