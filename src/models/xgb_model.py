import pandas as pd

from xgboost import XGBClassifier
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

model = XGBClassifier(
    objective="binary:logistic",
    tree_method="hist",
    eval_metric="auc",
    random_state=42,
    n_jobs=-1
)

xgb_params = [
    {
        "n_estimators": 1500,
        "learning_rate": 0.05,
        "max_depth": 6,
        "min_child_weight": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8
    },
    {
        "n_estimators": 3000,
        "colsample_bytree": 0.7002364341174365,
        "max_depth": 5,
        "min_child_weight": 1,
        "subsample": 0.9032800610496148
    }
]

(
    xgb_results_df,
    xgb_group_df,
    best_xgb_params,
    best_xgb_oof
) = optimize_model(
    model=model,
    param_list=xgb_params,
    X_train=X_train,
    y_train=y_train
)