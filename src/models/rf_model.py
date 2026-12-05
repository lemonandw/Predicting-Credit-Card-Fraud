import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from src.model_selection import optimize_model


X_train = pd.read_parquet(
    "data/processed/X_train.parquet"
)

y_train = pd.read_csv(
    "data/raw/y_train.csv"
)

X_test = pd.read_parquet(
    "data/processed/X_test.parquet"
)

categorical_columns = X_train.select_dtypes(
    include=["category", "object", "string"]
).columns

for col in categorical_columns:
    X_train[col] = X_train[col].astype("category")
    categories = X_train[col].cat.categories
    X_test[col] = pd.Categorical(X_test[col], categories=categories).codes
    X_train[col] = X_train[col].cat.codes

model = RandomForestClassifier(
    n_estimators=300,
    max_features="sqrt",
    random_state=42,
    n_jobs=-1
)

rf_params = [
    {"max_depth": 10, "min_samples_leaf": 5},
    {"max_depth": 20, "min_samples_leaf": 5},
    {"max_depth": 30, "min_samples_leaf": 10},
    {"max_depth": None, "min_samples_leaf": 20}
]

(
    rf_results_df,
    rf_group_df,
    best_rf_params,
    best_rf_oof
) = optimize_model(
    model=model,
    param_list=rf_params,
    X_train=X_train,
    y_train=y_train
)
