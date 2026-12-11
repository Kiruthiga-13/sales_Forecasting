import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

df = pd.read_csv("data/processed/sales_predictions.csv")

actual = df["Actual_Revenue"]
predicted = df["Predicted_Revenue"]

mae = np.mean(np.abs(actual - predicted))
rmse = np.sqrt(np.mean((actual - predicted) ** 2))

Path("reports").mkdir(exist_ok=True)

with open("reports/evaluation_report.txt", "w") as f:
    f.write("MODEL EVALUATION REPORT\n")
    f.write("=======================\n")
    f.write(f"MAE: {mae:.2f}\n")
    f.write(f"RMSE: {rmse:.2f}\n")
    f.write(f"Test Records: {len(df)}\n")

plt.figure(figsize=(10, 5))
plt.plot(actual.values, marker="o", label="Actual Revenue")
plt.plot(predicted.values, marker="x", label="Predicted Revenue")
plt.title("Actual vs Predicted Sales")
plt.xlabel("Test Record")
plt.ylabel("Revenue")
plt.legend()
plt.tight_layout()
plt.savefig("reports/actual_vs_predicted.png")
plt.close()

print("MODEL EVALUATION COMPLETED!")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("Evaluation files saved successfully!")
