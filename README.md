# 📈 Multi-Store Retail Demand Forecasting

Compares two fundamentally different forecasting approaches — **Prophet**
(classical decomposable time series) and **XGBoost** (gradient boosting on
lag/rolling/calendar features) — across 3 stores with different demand
patterns, then serves live forecasts through an interactive **Streamlit**
dashboard.

## 🎯 Features

- **Two forecasting paradigms compared** on the same data: Prophet (trend +
  seasonality decomposition) vs XGBoost (feature-engineered ML regression)
- **Per-store model selection**: the better approach differs by store —
  a genuine, defensible finding rather than declaring one method "best"
- **Confidence intervals** from Prophet's Bayesian forecasting
- **Interactive dashboard**: pick any store, adjust forecast horizon (7-90 days),
  see historical + forecasted sales on one chart

## 🗂️ Project Structure

```
10-demand-forecasting/
├── app.py
├── requirements.txt
├── data/retail_sales.csv         # 3 stores x 3 years of daily sales
├── src/
│   ├── generate_data.py          # Synthetic sales generator (trend + seasonality + promos)
│   ├── train.py                  # Trains & compares Prophet vs XGBoost per store
│   └── forecast_engine.py        # Generates forward forecasts with confidence intervals
└── models/                       # Saved Prophet + XGBoost models per store, comparison report
```

## ⚙️ How It Works

1. **Data**: `generate_data.py` creates 3 years of daily sales for 3 stores,
   each with distinct trend growth rates, promo frequencies, plus shared
   yearly/weekly seasonality and December holiday spikes.
2. **Prophet**: fits trend + yearly + weekly seasonality per store using
   Facebook's Prophet library — strong at capturing calendar effects with
   minimal feature engineering.
3. **XGBoost**: engineers lag features (1/7/14-day lags), rolling means,
   and calendar features (day-of-week, month, day-of-year), then trains a
   gradient boosting regressor per store.
4. **Evaluation**: both approaches are evaluated on the same 90-day holdout
   window using MAE, RMSE, and MAPE.

## 🚀 Setup & Run

```bash
pip install -r requirements.txt
python src/generate_data.py
python src/train.py
streamlit run app.py
```

## 📊 Example Model Comparison (90-day holdout MAPE)

| Store | Prophet | XGBoost |
|---|---|---|
| Store_A | 6.77% | **5.08%** |
| Store_B | 9.41% | **8.09%** |
| Store_C | **3.48%** | 5.24% |

> XGBoost wins on stores with strong short-term autocorrelation (recent
> days strongly predict the next), while Prophet wins where clean
> seasonality dominates and lag features add noise. This kind of
> store-by-store model selection — rather than a single blanket "winner" —
> is exactly what a production forecasting system would do.

## 🔮 Possible Extensions

- Hierarchical forecasting (reconcile store-level forecasts to a
  company-level total)
- Add an LSTM/N-BEATS deep learning baseline for comparison
- Incorporate external regressors (weather, local events, competitor promos)
- Automate model selection per store based on rolling backtest performance

## 🛠️ Tech Stack

Python · Prophet · XGBoost · pandas · Streamlit
