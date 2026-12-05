import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

from IPython.display import display
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_loader import load_data
from src.data_loader import merge_data
from src.data_split import split_data

train_data, test_data, full = load_data()

train_data.head(20)

test_data.head(20)

full, y_train, n_train = merge_data(
    train_data,
    test_data
)

print(full.columns.tolist())
display(full.isnull().sum())
print(full.describe())

full.dtypes

full["auth_method"].value_counts(dropna=False)
full["velocity_score"].value_counts(dropna=False)


category_mapping = [
    "merchant_category",
    "card_type",
    "auth_method",
    "channel",
    "device_type"
]

for col in category_mapping:
    full[col] = full[col].astype("category")


binary_features = [
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt"
]

for col in binary_features:
    full[col] = full[col].astype(int)

#----------------feature engineering---------------------------

full["amount_balance_ratio"]=full["amount_usd"]/full["account_balance_usd"]

full["is_age_over_70"] = (
    full["customer_age"] >= 70
).astype(int)

full["hour_sin"] = np.sin(
    2 * np.pi * full["time_of_day_hour"] / 24
)

full["hour_cos"] = np.cos(
    2 * np.pi * full["time_of_day_hour"] / 24
)

full["day_sin"] = np.sin(
    2 * np.pi * full["day_of_week"] / 7
)

full["day_cos"] = np.cos(
    2 * np.pi * full["day_of_week"] / 7
)

full.drop(columns=["time_of_day_hour","day_of_week","id"])

full["amount_velocity_ratio"] = (
    full["amount_usd"] /
    (1 + full["velocity_score"])
)

full["amount_merchant_risk_ratio"] = (
    full["amount_usd"] /
    (1 + full["merchant_risk_score"])
)

risk_features = [
    "velocity_score",
    "merchant_risk_score",
    "customer_age",
    "txn_count_last_24h",
    "prior_disputes"
]

risk_mean = full[risk_features].mean()

risk_std = full[risk_features].std().replace(0, 1)

risk_zscore = (
    full[risk_features] - risk_mean
) / risk_std

full["combined_risk_score"] = (
    risk_zscore.sum(axis=1)
)

#----------------feature engineering---------------------------

# ----------------split data for data visualization----------------

X_train, X_test, eda_data = split_data(
    full,
    y_train,
    n_train
)


#---------------------- data visualization---------------------------
feature = "customer_age"

plt.figure(figsize=(10, 5))

sns.histplot(
    data=eda_data,
    x=feature,
    hue="is_fraud",
    bins=50,
    stat="density",
    common_norm=False,
    element="step"
)

plt.title(f"{feature} Distribution by Fraud")
plt.show()


feature = "account_balance_usd"

bins = pd.qcut(
    eda_data[feature],
    q=10,
    duplicates="drop"
)

fraud_rate = eda_data.groupby(
    bins,
    observed=True
)["is_fraud"].mean()

display(fraud_rate)

plt.figure(figsize=(12, 5))

fraud_rate.plot(
    kind="line",
    marker="o"
)

plt.xlabel(feature)
plt.ylabel("Fraud Rate")
plt.title(f"Fraud Rate vs {feature}")
plt.xticks(rotation=45)
plt.grid(alpha=0.3)
plt.show()


feature = "amount_balance_ratio"

bins = pd.qcut(
    eda_data[feature],
    q=10,
    duplicates="drop"
)

fraud_rate = eda_data.groupby(
    bins,
    observed=True
)["is_fraud"].mean()

display(fraud_rate)

plt.figure(figsize=(12, 5))

fraud_rate.plot(
    kind="line",
    marker="o"
)

plt.xlabel(feature)
plt.ylabel("Fraud Rate")
plt.title(f"Fraud Rate vs {feature}")
plt.xticks(rotation=45)
plt.grid(alpha=0.3)

plt.show()


feature = "card_age_months"

plt.figure(figsize=(10, 5))

sns.histplot(
    data=eda_data,
    x=feature,
    hue="is_fraud",
    bins=50,
    stat="density",
    common_norm=False,
    element="step"
)

plt.title(f"{feature} Distribution by Fraud")
plt.show()


feature = "customer_age"

fraud_rate = eda_data.groupby(feature)["is_fraud"].mean()

display(fraud_rate)

plt.figure(figsize=(10, 5))

fraud_rate.sort_values(ascending=False).plot(kind="bar")

plt.ylabel("Fraud Rate")
plt.xlabel(feature)
plt.title(f"Fraud Rate by {feature}")
plt.xticks(rotation=45)
plt.show()


fraud_rate = eda_data.groupby(
    "customer_age"
)["is_fraud"].mean()

plt.figure(figsize=(14, 5))

fraud_rate.plot(
    kind="line",
    marker="o"
)

plt.xlabel("Customer Age")
plt.ylabel("Fraud Rate")
plt.grid(alpha=0.3)
plt.show()


plt.figure(figsize=(10, 6))

sns.histplot(
    data=eda_data,
    x="channel",
    y="device_type",
    bins=30,
    cbar=True
)

plt.show()







