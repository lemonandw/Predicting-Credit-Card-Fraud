import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from src.utils import save_oof
from IPython.display import display


def optimize_model(
    model,
    param_list,
    X_train,
    y_train,
    n=5
):

    skf = StratifiedKFold(
        n_splits=n,
        shuffle=True,
        random_state=42
    )

    results = []
    group_results = []

    oof_dict = {}

    model_name = model.__class__.__name__

    for params_id, params in enumerate(param_list):

        fold_scores = []

        oof_preds = np.zeros(len(X_train))

        for fold, (train_idx, valid_idx) in enumerate(
            skf.split(X_train, y_train)
        ):

            X_tr = X_train.iloc[train_idx]
            X_val = X_train.iloc[valid_idx]

            y_tr = y_train.iloc[train_idx]
            y_val = y_train.iloc[valid_idx]

            # Create a new model for each fold
            current_model = clone(model)

            current_model.set_params(**params)

            # Train model
            current_model.fit(X_tr, y_tr)

            # Validation prediction
            valid_pred = current_model.predict_proba(
                X_val
            )[:, 1]

            oof_preds[valid_idx] = valid_pred

            # Calculate AUC
            auc = roc_auc_score(y_val, valid_pred)

            fold_scores.append(auc)

            results.append({
                "model": model_name,
                "params_id": params_id,
                **params,
                "fold": fold + 1,
                "auc": auc
            })

            print(
                f"Model: {model_name}, "
                f"Params {params_id}, "
                f"Fold {fold + 1}, "
                f"AUC: {auc:.6f}"
            )

        group_results.append({
            "model": model_name,
            "params_id": params_id,
            **params,
            "mean_auc": np.mean(fold_scores),
            "std_auc": np.std(fold_scores),
            "oof_auc": roc_auc_score(
                y_train,
                oof_preds
            )
        })

        oof_dict[params_id] = oof_preds.copy()

    # Create comparison tables
    results_df = pd.DataFrame(results)
    group_df = pd.DataFrame(group_results)

    # Select best parameters
    best_id = int(
        group_df.loc[
            group_df["mean_auc"].idxmax(),
            "params_id"
        ]
    )

    best_params = param_list[best_id].copy()

    best_oof = oof_dict[best_id].copy()

    group_df = group_df.sort_values(
        "mean_auc",
        ascending=False
    ).reset_index(drop=True)

    print("Best Params ID:", best_id)
    print("Best Params:", best_params)

    print(
        "Best OOF AUC:",
        roc_auc_score(y_train, best_oof)
    )
    save_oof(best_oof, model_name)
    display(group_df)
    return results_df, group_df, best_params, best_oof