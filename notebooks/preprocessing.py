import pandas as pd
from pathlib import Path
import json

print("===== DATA PREPROCESSING =====")

df = pd.read_csv("data/processed/feature_engineered_sales.csv")
df = df.dropna().copy()

features = [
    "Year", "Month", "Day", "DayOfWeek",
    "Previous_Day_Sales", "Previous_7_Day_Avg"
]

X = df[features]
y = df["Revenue"]

split = int(len(df) * 0.8)

X_train = X.iloc[:split].copy()
X_test = X.iloc[split:].copy()

y_train = y.iloc[:split]
y_test = y.iloc[split:]

means = X_train.mean()
stds = X_train.std(ddof=0).replace(0, 1)

X_train = (X_train - means) / stds
X_test = (X_test - means) / stds

out = Path("data/processed")
out.mkdir(parents=True, exist_ok=True)

train = X_train.reset_index(drop=True)
train["Revenue"] = y_train.reset_index(drop=True)
train.to_csv(out / "train_data.csv", index=False)

test = X_test.reset_index(drop=True)
test["Revenue"] = y_test.reset_index(drop=True)
test.to_csv(out / "test_data.csv", index=False)

Path("models").mkdir(exist_ok=True)

with open("models/scaler_parameters.json", "w") as f:
    json.dump({
        "features": features,
        "mean": means.to_dict(),
        "scale": stds.to_dict()
    }, f, indent=4)

print("Training records:", len(train))
print("Testing records:", len(test))
print("PREPROCESSING COMPLETED SUCCESSFULLY!")
