import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load dataset
df = pd.read_csv("data/cleaned_sales_data.csv")
df["Date"] = pd.to_datetime(df["Date"])
df["Revenue"] = df["Price"] * df["Quantity"]

# Create output folder
out = Path("data/outputs")
out.mkdir(parents=True, exist_ok=True)

# Analysis
product = df.groupby("Product", as_index=False).agg(
    Quantity=("Quantity", "sum"),
    Revenue=("Revenue", "sum")
).sort_values("Revenue", ascending=False)

city = df.groupby("City", as_index=False)["Revenue"].sum()
monthly = df.groupby(df["Date"].dt.to_period("M"))["Revenue"].sum()
monthly.index = monthly.index.astype(str)

purchase = df.groupby("Purchase Type", as_index=False)["Revenue"].sum()
payment = df.groupby("Payment Method", as_index=False)["Revenue"].sum()

# Save CSV files
product.to_csv(out / "product_sales.csv", index=False)
city.to_csv(out / "city_sales.csv", index=False)
monthly.to_csv(out / "monthly_sales.csv")
purchase.to_csv(out / "purchase_analysis.csv", index=False)
payment.to_csv(out / "payment_analysis.csv", index=False)

# Save text report
with open(out / "sales_summary.txt", "w") as f:
    f.write("SALES FORECASTING - EDA REPORT\n")
    f.write("=" * 40 + "\n")
    f.write(f"Total Orders: {len(df)}\n")
    f.write(f"Total Revenue: {df['Revenue'].sum():,.2f}\n")
    f.write(f"Average Revenue: {df['Revenue'].mean():,.2f}\n")
    f.write(f"Best Selling Product: {product.iloc[0]['Product']}\n")
    f.write(f"Top Revenue City: {city.sort_values('Revenue', ascending=False).iloc[0]['City']}\n")
    f.write("\nPRODUCT SALES:\n")
    f.write(product.to_string(index=False))
    f.write("\n\nCITY SALES:\n")
    f.write(city.to_string(index=False))

# Individual graphs
product.plot(x="Product", y="Revenue", kind="bar", legend=False, title="Product Wise Revenue")
plt.ylabel("Revenue")
plt.tight_layout()
plt.savefig(out / "product_sales.png")
plt.close()

monthly.plot(kind="line", marker="o", title="Monthly Revenue")
plt.ylabel("Revenue")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(out / "monthly_sales.png")
plt.close()

city.plot(x="City", y="Revenue", kind="bar", legend=False, title="City Wise Revenue")
plt.ylabel("Revenue")
plt.tight_layout()
plt.savefig(out / "city_sales.png")
plt.close()

# Combined dashboard
fig, axes = plt.subplots(2, 2, figsize=(14, 9))

product.plot(x="Product", y="Revenue", kind="bar", ax=axes[0, 0], legend=False, title="Product Revenue")
city.plot(x="City", y="Revenue", kind="bar", ax=axes[0, 1], legend=False, title="City Revenue")
monthly.plot(kind="line", marker="o", ax=axes[1, 0], title="Monthly Revenue")
purchase.plot(x="Purchase Type", y="Revenue", kind="bar", ax=axes[1, 1], legend=False, title="Purchase Type Revenue")

plt.tight_layout()
plt.savefig(out / "sales_dashboard.png")
plt.close()

print("EDA COMPLETED SUCCESSFULLY!")
print("Total Revenue:", round(df["Revenue"].sum(), 2))
print("Total Orders:", len(df))
print("All 10 output files saved in:", out.resolve())
