import pandas as pd

from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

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

model = Pipeline([
    ("preprocessor", preprocessor),

    ("mlp", MLPClassifier(
        activation="relu",
        solver="adam",
        batch_size=1024,
        learning_rate_init=0.001,
        max_iter=100,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=10,
        random_state=42
    ))
])

mlp_params = [
    {"mlp__hidden_layer_sizes": (64, 32), 
     "mlp__alpha": 0.0001},

    {"mlp__hidden_layer_sizes": (128, 64, 32), 
     "mlp__alpha": 0.0001},

    {"mlp__hidden_layer_sizes": (128, 64, 32), 
     "mlp__alpha": 0.001},

    {"mlp__hidden_layer_sizes": (256, 128, 64), 
     "mlp__alpha": 0.001}
]

(
    mlp_results_df,
    mlp_group_df,
    best_mlp_params,
    best_mlp_oof
) = optimize_model(
    model=model,
    param_list=mlp_params,
    X_train=X_train,
    y_train=y_train
)