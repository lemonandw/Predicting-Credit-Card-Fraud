import numpy as np
import pandas as pd
from pathlib import Path
import joblib


BASE_DIR = Path(__file__).resolve().parent.parent

OOF_DIR = BASE_DIR / "artifacts" / "oof"


# Save OOF predictions
def save_oof(oof_preds, model_name):

    OOF_DIR.mkdir(parents=True, exist_ok=True)

    file_path = OOF_DIR / f"best_{model_name}_oof.npy"

    np.save(file_path, oof_preds)

    print(f"OOF saved: {file_path}")


# Load OOF predictions
def load_oof(model_name):

    file_path = OOF_DIR / f"best_{model_name}_oof.npy"

    return np.load(file_path)


# Create stacking training dataset
def load_oof_train(models):

    oof_train = pd.DataFrame({
        model: load_oof(model)
        for model in models
    })

    return oof_train


MODEL_DIR = BASE_DIR / "artifacts" / "models"


def save_model(model, model_name):

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    file_path = MODEL_DIR / f"{model_name}.joblib"

    joblib.dump(model, file_path)

    print(f"Model saved: {file_path}")


def load_model(model_name):

    file_path = MODEL_DIR / f"{model_name}.joblib"

    return joblib.load(file_path)



SUBMISSION_DIR = BASE_DIR / "submissions"

def save_submission(submission, file_name="submission"):

    SUBMISSION_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    file_path = SUBMISSION_DIR / f"{file_name}.csv"

    submission.to_csv(
        file_path,
        index=False
    )

    print(f"Submission saved: {file_path}")
