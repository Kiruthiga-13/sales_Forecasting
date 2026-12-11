
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

st.set_page_config(page_title="Sales Dashboard", layout="wide")

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "data" / "outputs"
PROCESSED = BASE / "data" / "processed"

@st.cache_data
def load_csv(path):
    return pd.read_csv(path)

daily = load_csv(PROCESSED / "daily_sales.csv")
pred = load_csv(PROCESSED / "sales_predictions.csv")
products = load_csv(OUT / "product_sales.csv")
cities = load_csv(OUT / "city_sales.csv")
monthly = load_csv(OUT / "monthly_sales.csv")

st.title("📊 SALES FORECASTING DASHBOARD")

c1, c2, c3 = st.columns(3)
c1.metric("Total Revenue", f"{daily['Revenue'].sum():,.2f}")
c3.metric("Average Daily Sales", f"{daily['Revenue'].mean():,.2f}")
c3.metric("Average Daily Sales", f"{daily['Revenue'].mean():,.2f}")

st.subheader("Monthly Revenue")
fig, ax = plt.subplots()
ax.bar(monthly.iloc[:, 0].astype(str), monthly.iloc[:, 1])
st.pyplot(fig)
plt.close(fig)

st.subheader("Product-wise Revenue")
fig, ax = plt.subplots()
ax.bar(products.iloc[:, 0].astype(str), products.iloc[:, 1])
plt.xticks(rotation=30)
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.subheader("City-wise Revenue")
fig, ax = plt.subplots()
ax.bar(cities.iloc[:, 0].astype(str), cities.iloc[:, 1])
st.pyplot(fig)
plt.close(fig)

st.subheader("Actual vs Predicted Sales")
actual = next((c for c in pred.columns if "actual" in c.lower()), None)
predicted = next((c for c in pred.columns if "predicted" in c.lower()), None)

if actual and predicted:
    fig, ax = plt.subplots()
    ax.plot(pred[actual], label="Actual")
    ax.plot(pred[predicted], label="Predicted")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

st.success("Dashboard loaded successfully!")

