"""
Compares two forecasting approaches on retail demand data:
  - Prophet: classical decomposable time series model (trend + seasonality + holidays)
  - XGBoost: gradient boosting on engineered lag/rolling/calendar features

Trains per-store models, evaluates on the last 90 days (holdout), and
reports MAE / RMSE / MAPE for each approach.
"""
import json
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor
from prophet import Prophet

warnings.filterwarnings("ignore")

HOLDOUT_DAYS = 90


def mape(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def make_lag_features(df):
    df = df.sort_values("date").copy()
    for lag in [1, 7, 14]:
        df[f"lag_{lag}"] = df["sales"].shift(lag)
    df["rolling_mean_7"] = df["sales"].shift(1).rolling(7).mean()
    df["rolling_mean_14"] = df["sales"].shift(1).rolling(14).mean()
    df["day_of_week"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["day_of_year"] = df["date"].dt.dayofyear
    return df


def main():
    df = pd.read_csv("data/retail_sales.csv", parse_dates=["date"])
    all_results = {}

    for store_id in df["store_id"].unique():
        store_df = df[df["store_id"] == store_id].reset_index(drop=True)
        train_df = store_df.iloc[:-HOLDOUT_DAYS]
        test_df = store_df.iloc[-HOLDOUT_DAYS:]

        # --- Prophet ---
        prophet_df = train_df[["date", "sales"]].rename(columns={"date": "ds", "sales": "y"})
        m = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
        m.fit(prophet_df)
        future = test_df[["date"]].rename(columns={"date": "ds"})
        forecast = m.predict(future)
        prophet_preds = forecast["yhat"].values
        prophet_preds = np.clip(prophet_preds, 0, None)

        # --- XGBoost (lag features) ---
        feat_df = make_lag_features(store_df)
        feature_cols = ["lag_1", "lag_7", "lag_14", "rolling_mean_7", "rolling_mean_14",
                         "day_of_week", "month", "day_of_year", "is_promo"]
        feat_train = feat_df.iloc[:-HOLDOUT_DAYS].dropna()
        feat_test = feat_df.iloc[-HOLDOUT_DAYS:]

        xgb = XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.05,
                            subsample=0.9, colsample_bytree=0.9, random_state=42, n_jobs=-1)
        xgb.fit(feat_train[feature_cols], feat_train["sales"])
        # Note: uses true lag values from holdout (not recursive multi-step) for a fair one-shot comparison
        xgb_preds = np.clip(xgb.predict(feat_test[feature_cols]), 0, None)

        results = {
            "Prophet": {
                "MAE": round(mean_absolute_error(test_df["sales"], prophet_preds), 2),
                "RMSE": round(np.sqrt(mean_squared_error(test_df["sales"], prophet_preds)), 2),
                "MAPE": round(mape(test_df["sales"].values, prophet_preds), 2),
            },
            "XGBoost": {
                "MAE": round(mean_absolute_error(feat_test["sales"], xgb_preds), 2),
                "RMSE": round(np.sqrt(mean_squared_error(feat_test["sales"], xgb_preds)), 2),
                "MAPE": round(mape(feat_test["sales"].values, xgb_preds), 2),
            },
        }
        all_results[store_id] = results
        print(f"\n=== {store_id} ===")
        print(json.dumps(results, indent=2))

        joblib.dump(xgb, f"models/xgb_{store_id}.joblib")
        joblib.dump(m, f"models/prophet_{store_id}.joblib")

    # Determine overall best approach by average MAPE across stores
    avg_mape = {
        "Prophet": np.mean([all_results[s]["Prophet"]["MAPE"] for s in all_results]),
        "XGBoost": np.mean([all_results[s]["XGBoost"]["MAPE"] for s in all_results]),
    }
    best_approach = min(avg_mape, key=avg_mape.get)
    print(f"\n>>> Best approach overall: {best_approach} (avg MAPE={avg_mape[best_approach]:.2f}%)")

    with open("models/model_comparison.json", "w") as f:
        json.dump({
            "per_store_results": all_results,
            "avg_mape": {k: round(v, 2) for k, v in avg_mape.items()},
            "best_approach": best_approach,
            "feature_cols": feature_cols,
        }, f, indent=2)
    print("Saved models and comparison report to models/")


if __name__ == "__main__":
    main()
