import pandas as pd
import numpy as np
import json
from pathlib import Path

print("===== SALES FORECASTING MODEL =====")

train = pd.read_csv("data/processed/train_data.csv")
test = pd.read_csv("data/processed/test_data.csv")

features = [
    "Year", "Month", "Day", "DayOfWeek",
    "Previous_Day_Sales", "Previous_7_Day_Avg"
]

X_train = train[features].to_numpy()
y_train = train["Revenue"].to_numpy()

X_test = test[features].to_numpy()
y_test = test["Revenue"].to_numpy()

# Linear regression using NumPy
X_train = np.column_stack([np.ones(len(X_train)), X_train])
X_test = np.column_stack([np.ones(len(X_test)), X_test])

coefficients = np.linalg.lstsq(X_train, y_train, rcond=None)[0]

predictions = X_test @ coefficients

# Save model
Path("models").mkdir(exist_ok=True)

with open("models/sales_model.json", "w") as f:
    json.dump({
        "features": features,
        "coefficients": coefficients.tolist()
    }, f, indent=4)

# Save predictions
result = pd.DataFrame({
    "Actual_Revenue": y_test,
    "Predicted_Revenue": predictions
})

result.to_csv("data/processed/sales_predictions.csv", index=False)

# Evaluation
mae = np.mean(np.abs(y_test - predictions))
rmse = np.sqrt(np.mean((y_test - predictions) ** 2))

with open("reports/model_metrics.txt", "w") as f:
    f.write("SALES FORECASTING MODEL REPORT\n")
    f.write(f"MAE: {mae:.2f}\n")
    f.write(f"RMSE: {rmse:.2f}\n")

print("Training records:", len(train))
print("Testing records:", len(test))
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("\nFORECASTING MODEL COMPLETED!")
print("Predictions saved successfully!")
