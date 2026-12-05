import pandas as pd 
from sklearn.ensemble import ExtraTreesClassifier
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

category_mapping = [
    "merchant_category",
    "card_type",
    "auth_method",
    "channel",
    "device_type"
]

for col in category_mapping:
     X_train[col] = X_train[col].cat.codes.astype(int)
     X_test[col] = X_test[col].cat.codes.astype(int)


model = ExtraTreesClassifier(
    n_estimators=500,
    max_features="sqrt",
    random_state=42,
    n_jobs=-1
)


extra_params = [
    {"max_depth": 10, "min_samples_leaf": 5},
    {"max_depth": 20, "min_samples_leaf": 5},
    {"max_depth": None, "min_samples_leaf": 5},
    {"max_depth": None, "min_samples_leaf": 20}
]


(
    extra_results_df,
    extra_group_df,
    best_extra_params,
    best_extra_oof
) = optimize_model(
    model=model,
    param_list=extra_params,
    X_train=X_train,
    y_train=y_train,
    n=5
)