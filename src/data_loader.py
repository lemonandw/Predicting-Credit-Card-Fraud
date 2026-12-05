import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"/"raw"


def load_data():

    train_data = pd.read_csv(DATA_DIR / "train.csv")

    test_data = pd.read_csv(DATA_DIR / "test.csv")

    full = pd.concat(
        [train_data, test_data],
        ignore_index=True
    )

    return train_data, test_data, full

def merge_data(train_data, test_data):

    y_train = train_data["is_fraud"].copy()

    y_train.to_csv(
        DATA_DIR / "y_train.csv",
        index=False
    )

    X_train = train_data.drop(columns=["is_fraud"])

    n_train = train_data.shape[0]

    full = pd.concat(
        [X_train, test_data],
        ignore_index=True
    )

    return full, y_train, n_train