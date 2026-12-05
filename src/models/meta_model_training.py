
import pandas as pd
import numpy as np 
from src.utils import load_oof
from sklearn.metrics import roc_auc_score
from lightgbm import LGBMClassifier
from src.stacking_meta_model import StackingMetaModel
from interpret.glassbox import ExplainableBoostingClassifier
from IPython.display import display

X_train = pd.read_parquet(
    "data/processed/X_train.parquet"
)

y_train = pd.read_csv(
    "data/raw/y_train.csv"
)

X_test = pd.read_parquet(
    "data/processed/X_test.parquet"
)

oof_train = pd.DataFrame({
    "rf": load_oof("RandomForestClassifier"),
    "xgb": load_oof("XGBClassifier"),
    "mlp": load_oof("Pipeline"),
    "extra": load_oof("ExtraTreesClassifier")
})

#-------------------lgb model-------------------------------
meta_lgb_params = [
    {
        "max_depth": 2,
        "num_leaves": 3,
        "min_child_samples": 100
    },
    {
        "max_depth": 3,
        "num_leaves": 7,
        "min_child_samples": 100
    },
    {
        "max_depth": 3,
        "num_leaves": 7,
        "min_child_samples": 300
    },
    {
        "max_depth": 4,
        "num_leaves": 15,
        "min_child_samples": 100
    },
    {
        "max_depth": 4,
        "num_leaves": 15,
        "min_child_samples": 300
    },
    {
        "max_depth": 5,
        "num_leaves": 31,
        "min_child_samples": 300
    }
]

from lightgbm import LGBMClassifier

meta_lgb_group_results = []

meta_lgb_oof_dict = {}
meta_lgb_model_dict = {}

for params_id, params in enumerate(meta_lgb_params):

    meta_model = LGBMClassifier(
        objective="binary",
        n_estimators=300,
        learning_rate=0.03,
        reg_lambda=5.0,
        random_state=42,
        verbosity=-1,
        n_jobs=-1,
        **params
    )

    stack_lgb = StackingMetaModel(
        meta_model=meta_model
    )

    stack_lgb.fit(oof_train, y_train)

    meta_oof = stack_lgb.get_oof()

    auc = roc_auc_score(y_train, meta_oof)

    meta_lgb_group_results.append({
        "params_id": params_id,
        **params,
        "mean_auc": np.mean(stack_lgb.fold_scores),
        "std_auc": np.std(stack_lgb.fold_scores),
        "oof_auc": auc
    })

    meta_lgb_oof_dict[params_id] = (
        meta_oof.copy()
    )

    meta_lgb_model_dict[params_id] = stack_lgb

    print(
        f"Params: {params_id}, "
        f"OOF AUC: {auc:.6f}"
    )

meta_lgb_group_df = pd.DataFrame(
    meta_lgb_group_results
)

display(
    meta_lgb_group_df.sort_values(
        "oof_auc",
        ascending=False
    )
)

best_meta_lgb_id = int(
    meta_lgb_group_df.loc[
        meta_lgb_group_df["oof_auc"].idxmax(),
        "params_id"
    ]
)

best_stack_lgb_oof = (
    meta_lgb_oof_dict[best_meta_lgb_id].copy()
)

best_stack_lgb = (
    meta_lgb_model_dict[best_meta_lgb_id]
)

print("Best Params ID:", best_meta_lgb_id)

print(
    "Best Params:",
    meta_lgb_params[best_meta_lgb_id]
)

print(
    "Best Stacking AUC:",
    roc_auc_score(y_train, best_stack_lgb_oof)
)


#-------------------eb model-------------------------------
meta_ebm_model = ExplainableBoostingClassifier(
    interactions=5,
    learning_rate=0.02,
    max_rounds=3000,
    max_bins=128,
    outer_bags=8,
    random_state=42,
    n_jobs=-1
)

stack_ebm = StackingMetaModel(
    meta_model=meta_ebm_model
)

stack_ebm.fit(oof_train, y_train)

best_stack_ebm_oof = stack_ebm.get_oof()

print(
    "Stacking EBM AUC:",
    roc_auc_score(y_train, best_stack_ebm_oof)
)

print("Mean AUC:", np.mean(stack_ebm.fold_scores))
print("Std AUC:", np.std(stack_ebm.fold_scores))