import pandas as pd

print("SALES FORECASTING PROJECT")
print("-------------------------")

file_path = "data/raw/sales_data.xlsx"

df = pd.read_excel(file_path)

print("\nDataset loaded successfully!")
print("\nFirst 5 rows:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nDataset Shape:")
print(df.shape)
print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

print("\nStatistical Summary:")
print(df.describe())

print("\nColumn Names:")
print(df.columns.tolist())