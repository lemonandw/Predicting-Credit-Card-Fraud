import numpy as np 
from sklearn.model_selection import StratifiedKFold
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

class StackingMetaModel(ClassifierMixin, BaseEstimator):

    def __init__(self, meta_model, n_splits=5):

        self.meta_model = meta_model
        self.n_splits = n_splits

    def fit(self, oof_train, y_train):

        self.saved_models = []

        self.skf = StratifiedKFold(
            n_splits=self.n_splits,
            shuffle=True,
            random_state=42
        )

        self.oof_preds = np.zeros(len(oof_train))
        self.fold_scores = []

        for fold, (train_idx, valid_idx) in enumerate(
            self.skf.split(oof_train, y_train)
        ):

            X_tr = oof_train.iloc[train_idx]
            X_val = oof_train.iloc[valid_idx]

            y_tr = y_train.iloc[train_idx]
            y_val = y_train.iloc[valid_idx]

            model = clone(self.meta_model)

            model.fit(X_tr, y_tr)

            self.saved_models.append(model)

            valid_pred = model.predict_proba(X_val)[:, 1]

            self.oof_preds[valid_idx] = valid_pred

            auc = roc_auc_score(y_val, valid_pred)

            self.fold_scores.append(auc)

            print(f"Fold {fold + 1}, AUC: {auc:.6f}")

        self.oof_auc = roc_auc_score(
            y_train,
            self.oof_preds
        )

        self.classes_ = self.saved_models[0].classes_

        return self

    def predict_proba(self, oof_test):

        predictions = []

        for model in self.saved_models:

            pred = model.predict_proba(oof_test)

            predictions.append(pred)

        return np.mean(predictions, axis=0)

    def predict(self, oof_test):

        probabilities = self.predict_proba(oof_test)

        return self.classes_[probabilities.argmax(axis=1)]

    def get_oof(self):

        return self.oof_preds.copy()