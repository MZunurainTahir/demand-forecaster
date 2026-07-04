"""
Forecasting engine: given a store's historical sales, generates an N-day
forward forecast using Prophet, along with confidence intervals.
"""
import joblib
import pandas as pd


class ForecastEngine:
    def __init__(self, store_id):
        self.store_id = store_id
        self.prophet_model = joblib.load(f"models/prophet_{store_id}.joblib")

    def forecast(self, periods=30):
        future = self.prophet_model.make_future_dataframe(periods=periods)
        forecast = self.prophet_model.predict(future)
        result = forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(periods)
        result = result.rename(columns={"ds": "date", "yhat": "forecast",
                                          "yhat_lower": "lower_bound", "yhat_upper": "upper_bound"})
        result["forecast"] = result["forecast"].clip(lower=0)
        result["lower_bound"] = result["lower_bound"].clip(lower=0)
        return result


if __name__ == "__main__":
    engine = ForecastEngine("Store_A")
    fc = engine.forecast(14)
    print(fc)
