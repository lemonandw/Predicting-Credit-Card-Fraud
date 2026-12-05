import pandas as pd
import numpy as np 
from src.utils import load_oof
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display

from pathlib import Path

oof_train = pd.DataFrame({
    "rf": load_oof("RandomForestClassifier"),
    "xgb": load_oof("XGBClassifier"),
    "mlp": load_oof("Pipeline"),
    "extra": load_oof("ExtraTreesClassifier")
})

X_train = pd.read_parquet(
    "data/processed/X_train.parquet"
)

y_train = pd.read_csv(
    "data/raw/y_train.csv"
)

error_df = X_train.copy()

error_df["y_true"] = y_train.to_numpy()

error_df["xgb_pred"] = oof_train.xgb
error_df["mlp_pred"] = oof_train.mlp
error_df["extra_pred"] = oof_train.extra
error_df["rf_pred"] = oof_train.rf

models = ["xgb","mlp", "extra", "rf"]

for model in models:

    error_df[f"{model}_error"] = abs(
        error_df[f"{model}_pred"] -
        error_df["y_true"]
    )
    
error_cols = [
    f"{model}_error"
    for model in models
]

error_df["mean_error"] = error_df[
    error_cols
].mean(axis=1)

xgb_bad_samples = error_df.sort_values(
    "xgb_error",
    ascending=False
).head(80)

mlp_bad_samples = error_df.sort_values(
    "mlp_error",
    ascending=False
).head(80)

extra_bad_samples = error_df.sort_values(
    "extra_error",
    ascending=False
).head(80)

rf_bad_samples = error_df.sort_values(
    "rf_error",
    ascending=False
).head(80)

models = ["xgb", "mlp", "extra", "rf"]

complement_df = pd.DataFrame(
    0.0,
    index=models,
    columns=models
)

for model_a in models:

    for model_b in models:

        bad_mask = (
            error_df[f"{model_a}_error"] > 0.8
        )

        good_mask = (
            error_df[f"{model_b}_error"] < 0.2
        )

        if bad_mask.sum() > 0:

            complement_df.loc[model_a, model_b] = (
                (bad_mask & good_mask).sum()
                / bad_mask.sum()
            )
        else:
            complement_df.loc[model_a, model_b] = np.nan

plt.figure(figsize=(8, 6))

sns.heatmap(
    complement_df,
    annot=True,
    fmt=".2%",
    cmap="YlGn",
    vmin=0,
    vmax=1
)

plt.xlabel("Model Providing Correction")
plt.ylabel("Model Making Errors")
plt.title("Model Complementarity")

plt.show()


error_cols = [
    "xgb_error",
    "mlp_error",
    "extra_error",
    "rf_error"
]

error_df["bad_model_count"] = (
    error_df[error_cols] > 0.8
).sum(axis=1)

display(
    error_df["bad_model_count"]
    .value_counts()
    .sort_index()
)

ERROR_DIR = Path("artifacts/error_analysis")

ERROR_DIR.mkdir(parents=True, exist_ok=True)

error_df.to_csv(
    ERROR_DIR / "error_df.csv",
    index=False
)

print("Error DataFrame saved successfully.")
