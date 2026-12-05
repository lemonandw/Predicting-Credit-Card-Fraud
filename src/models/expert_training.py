import pandas as pd
import numpy as np 
from IPython.display import display
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from src.utils import save_model
from src.utils import save_oof

# fliter the datas where all four models failed at 
# name these datas as common bad samples

skf = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

error_df = pd.read_csv(
    "artifacts/error_analysis/error_df.csv"
)

X_train = pd.read_parquet(
    "data/processed/X_train.parquet"
)

y_train = pd.read_csv(
    "data/raw/y_train.csv"
)

X_test = pd.read_parquet(
    "data/processed/X_test.parquet"
)

common_bad_samples = error_df[
    error_df["bad_model_count"] == 4
].copy()

print("Common Bad Samples:", len(common_bad_samples))

display(
    common_bad_samples["y_true"].value_counts()
)

print("Common Bad Samples:", len(common_bad_samples))


display(
    common_bad_samples["y_true"].value_counts(
        normalize=True
    )
)

# pick up samples from common bad samples where its y is fraud
hard_fraud = common_bad_samples[
    common_bad_samples["y_true"] == 1
].copy()

normal_samples = error_df[
    error_df["y_true"] == 0
].copy()
# add some other samples where its y is not fraud as selected_normal
selected_normal = normal_samples.sample(
    n=min(len(hard_fraud) * 10, len(normal_samples)),
    random_state=42
)

hard_expert_df = pd.concat([
    hard_fraud,
    selected_normal
])

print("Hard Fraud:", len(hard_fraud))
print("Selected Normal:", len(selected_normal))
print("Total Samples:", len(hard_expert_df))

display(hard_expert_df["y_true"].value_counts())


X_hard_expert = hard_expert_df[
    X_train.columns
].copy()

y_hard_expert = hard_expert_df[
    "y_true"
].astype(int)

display(X_hard_expert.head())

print(X_hard_expert.shape)
print(y_hard_expert.shape)

assert len(error_df) == len(X_train)
assert error_df.index.is_unique

hard_mask = error_df.index.isin(
    hard_expert_df.index
)

print("Selected Samples:", hard_mask.sum())


hard_ebm_oof = np.full(
    len(X_train), np.nan
)

hard_ebm_models = []
fold_scores = []

for fold, (train_idx, valid_idx) in enumerate(
    skf.split(X_train, y_train)
):

    expert_train_idx = train_idx[
        hard_mask[train_idx]
    ]

    X_tr = X_train.iloc[expert_train_idx]
    y_tr = y_train.iloc[expert_train_idx]

    X_val = X_train.iloc[valid_idx]
    y_val = y_train.iloc[valid_idx]

    model = ExplainableBoostingClassifier(
        learning_rate=0.02,
        max_rounds=3000,
        max_bins=256,
        outer_bags=8,
        random_state=42,
        n_jobs=-1,
        interactions=10
    )

    model.fit(X_tr, y_tr)

    valid_pred = model.predict_proba(
        X_val
    )[:, 1]

    hard_ebm_oof[valid_idx] = valid_pred

    hard_ebm_models.append(model)

    auc = roc_auc_score(y_val, valid_pred)

    fold_scores.append(auc)

    print(
        f"Fold {fold+1}, "
        f"Train Count: {len(X_tr)}, "
        f"AUC: {auc:.6f}"
    )

best_hard_ebm_oof = hard_ebm_oof.copy()

print("Mean AUC:", np.mean(fold_scores))

print("Std AUC:", np.std(fold_scores))

print(
    "OOF AUC:",
    roc_auc_score(y_train, best_hard_ebm_oof)
)

save_oof(best_hard_ebm_oof, "hard_expert")

save_model(hard_ebm_models, "hard_ebm_models")







