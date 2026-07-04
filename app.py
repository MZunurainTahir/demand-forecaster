import json
import pandas as pd
import streamlit as st
from src.forecast_engine import ForecastEngine

st.set_page_config(page_title="Retail Demand Forecasting", page_icon="📈", layout="wide")
st.title("📈 Multi-Store Retail Demand Forecasting")
st.caption("Prophet vs XGBoost (lag features) comparison, per-store time series forecasting")


@st.cache_data
def load_comparison():
    with open("models/model_comparison.json") as f:
        return json.load(f)


@st.cache_data
def load_history():
    return pd.read_csv("data/retail_sales.csv", parse_dates=["date"])


comparison = load_comparison()
history = load_history()
stores = sorted(history["store_id"].unique())

with st.sidebar:
    st.header("📊 Model Comparison (90-day holdout)")
    st.write(f"**Best overall approach:** `{comparison['best_approach']}`")
    for store, res in comparison["per_store_results"].items():
        st.write(f"**{store}**")
        st.table(res)
    st.caption(
        "Notice XGBoost wins on stores with strong short-term autocorrelation "
        "(recent lags predict well), while Prophet wins where seasonality "
        "dominates — a genuine, store-specific finding worth discussing."
    )

store_id = st.selectbox("Select Store", stores)
periods = st.slider("Forecast Horizon (days)", 7, 90, 30)

engine = ForecastEngine(store_id)
forecast_df = engine.forecast(periods)

store_hist = history[history["store_id"] == store_id].tail(120)

st.subheader(f"📊 {store_id}: Historical Sales + {periods}-Day Forecast")

chart_data = pd.concat([
    store_hist[["date", "sales"]].rename(columns={"sales": "Actual"}),
    forecast_df[["date", "forecast"]].rename(columns={"forecast": "Forecast"}),
], ignore_index=True).set_index("date")

st.line_chart(chart_data)

st.subheader("🔢 Forecast Table")
st.dataframe(forecast_df.round(1), use_container_width=True)
