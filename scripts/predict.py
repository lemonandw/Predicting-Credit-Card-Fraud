
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.pipeline import Pipeline

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from IPython.display import display
from src.data_loader import load_data

from src.utils import (
    load_model,
    load_oof,
    save_submission
)

X_train = pd.read_parquet(
    "data/processed/X_train.parquet"
)

y_train = pd.read_csv(
    "data/raw/y_train.csv"
).squeeze("columns")

X_test = pd.read_parquet(
    "data/processed/X_test.parquet"
)

train_data, test_data, full = load_data()

hard_ebm_models = load_model("hard_ebm_models")
oof_train = pd.DataFrame({
    "xgb": load_oof("XGBClassifier"),
    "mlp": load_oof("Pipeline"),
    "extra": load_oof("ExtraTreesClassifier")
})

xgb_model = XGBClassifier(
    objective="binary:logistic",
    tree_method="hist",
    eval_metric="auc",
    n_estimators=3000,
    early_stopping_rounds=None,
    random_state=42,
    n_jobs=-1,
    **{
        "colsample_bytree": 0.7002364341174365,
        "max_depth": 5,
        "min_child_weight": 1,
        "subsample": 0.9032800610496148
    }
)

extra_model = ExtraTreesClassifier(
    n_estimators=500,
    max_features="sqrt",
    random_state=42,
    n_jobs=-1,
    **{
        "max_depth": None,
        "min_samples_leaf": 5
    }
)

category_mapping = [
    "merchant_category",
    "card_type",
    "auth_method",
    "channel",
    "device_type"
]

numeric_features = [
    col for col in X_train.columns
    if col not in category_mapping
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            numeric_features
        ),
        (
            "category",
            OneHotEncoder(handle_unknown="ignore"),
            category_mapping
        )
    ]
)

mlp_model = Pipeline([
    ("preprocessor", clone(preprocessor)),

    ("mlp", MLPClassifier(
        activation="relu",
        solver="adam",
        batch_size=1024,
        learning_rate_init=0.001,
        max_iter=100,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=10,
        random_state=42,
        **{
            "hidden_layer_sizes": (128, 64, 32),
            "alpha": 0.0001
        }
    ))
])

models = {
    "xgb": xgb_model,
    "extra": extra_model,
    "mlp": mlp_model
}

meta_model = LGBMClassifier(
    objective="binary",
    n_estimators=300,
    learning_rate=0.03,
    reg_lambda=5.0,
    random_state=42,
    verbosity=-1,
    n_jobs=-1,
    **{
        "max_depth": 2,
        "num_leaves": 3,
        "min_child_samples": 100
    }
)

assert X_train.columns.equals(X_test.columns)

oof_test_dict = {}

for model_name, model in models.items():

    model_X_train = X_train
    model_X_test = X_test

    if model_name == "extra":
        # Match ExtraTrees OOF training, keeping raw categories for other models.
        model_X_train = X_train.copy()
        model_X_test = X_test.copy()
        for col in category_mapping:
            categories = X_train[col].cat.categories
            model_X_train[col] = X_train[col].cat.codes.astype(int)
            model_X_test[col] = pd.Categorical(
                X_test[col], categories=categories
            ).codes.astype(int)

    model.fit(model_X_train, y_train)

    test_pred = model.predict_proba(model_X_test)[:, 1]

    oof_test_dict[model_name] = test_pred.copy()

    print(f"{model_name} Training Completed")

oof_test = pd.DataFrame(oof_test_dict)

display(oof_test.head())


hard_ebm_test_preds = []

for model in hard_ebm_models:

    pred = model.predict_proba(X_test)[:, 1]

    hard_ebm_test_preds.append(pred)

best_hard_ebm_test = np.mean(
    hard_ebm_test_preds,
    axis=0
)

print(best_hard_ebm_test.shape)
print(best_hard_ebm_test[:5])

oof_test = pd.DataFrame({
    "xgb": oof_test_dict["xgb"],
    "extra": oof_test_dict["extra"],
    "mlp": oof_test_dict["mlp"],
    "hard_ebm": best_hard_ebm_test
})

display(oof_test.head())

assert len(oof_test) == len(X_test)

oof_test = oof_test[oof_train.columns]

meta_model.fit(oof_train, y_train)

final_test_preds = meta_model.predict_proba(
    oof_test
)[:, 1]

submission = pd.DataFrame({
    "id": test_data["id"].to_numpy(),
    "is_fraud": final_test_preds
})

save_submission(submission)



