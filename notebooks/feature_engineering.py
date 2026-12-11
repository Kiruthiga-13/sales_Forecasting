import pandas as pd
from pathlib import Path

print("FEATURE ENGINEERING STARTED")

df = pd.read_csv("data/cleaned_sales_data.csv")
df["Date"] = pd.to_datetime(df["Date"])

df["Revenue"] = df["Price"] * df["Quantity"]

# Create daily sales
daily = df.groupby("Date", as_index=False)["Revenue"].sum()
daily = daily.sort_values("Date")

# Create date features
daily["Year"] = daily["Date"].dt.year
daily["Month"] = daily["Date"].dt.month
daily["Day"] = daily["Date"].dt.day
daily["DayOfWeek"] = daily["Date"].dt.dayofweek

# Create lag features
daily["Previous_Day_Sales"] = daily["Revenue"].shift(1)
daily["Previous_7_Day_Avg"] = daily["Revenue"].shift(1).rolling(7).mean()

# Save outputs
out = Path("data/processed")
out.mkdir(parents=True, exist_ok=True)

daily.to_csv(out / "feature_engineered_sales.csv", index=False)

daily[["Date", "Revenue"]].to_csv(
    out / "daily_sales.csv", index=False
)

with open(out / "feature_summary.txt", "w") as f:
    f.write("FEATURE ENGINEERING REPORT\n")
    f.write(f"Total daily records: {len(daily)}\n")
    f.write(f"Total revenue: {daily['Revenue'].sum():.2f}\n")
    f.write(f"Features created: {len(daily.columns)}\n")

print("\nFeatures Created:")
print(daily.columns.tolist())
print("\nDataset Shape:", daily.shape)
print("\nFEATURE ENGINEERING COMPLETED!")
print("Output folder:", out.resolve())
