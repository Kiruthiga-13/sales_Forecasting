@'
import pandas as pd

df = pd.read_excel("data/raw/sales_data.xlsx")

print("===== DATA CLEANING =====")
print("Before Cleaning:", df.shape)
print("Missing Values:", df.isnull().sum().sum())
print("Duplicates:", df.duplicated().sum())

df = df.drop_duplicates()
df = df.dropna()
df["Date"] = pd.to_datetime(df["Date"])

df.to_csv("data/cleaned_sales_data.csv", index=False)

print("After Cleaning:", df.shape)
print("SUCCESS! Cleaned dataset saved.")
'@ | Set-Content .\notebooks\02_cleaning.py