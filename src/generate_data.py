"""
Generates synthetic daily sales data for 3 retail stores over 3 years, with
yearly seasonality, weekly seasonality, an upward trend, holiday spikes, and
random promotion effects. Mirrors the structure of the classic Kaggle
"Store Sales" / Walmart forecasting datasets.
"""
import numpy as np
import pandas as pd

np.random.seed(42)


def generate_store_sales(store_id, n_days=1095, base_level=500, trend_rate=0.15, promo_rate=0.08):
    dates = pd.date_range("2022-01-01", periods=n_days, freq="D")
    t = np.arange(n_days)

    trend = base_level + trend_rate * t
    yearly_seasonality = 80 * np.sin(2 * np.pi * t / 365.25 + np.pi / 2)  # peak in winter holidays
    weekly_seasonality = 40 * np.sin(2 * np.pi * (dates.dayofweek.values) / 7)

    # holiday spikes (rough black friday / christmas / new year windows)
    holiday_boost = np.zeros(n_days)
    for year_offset in range(0, n_days, 365):
        for day in [359, 360, 361, 362, 363, 364]:  # late Dec
            idx = year_offset + day
            if idx < n_days:
                holiday_boost[idx] += 200

    promo_flags = (np.random.rand(n_days) < promo_rate).astype(int)
    promo_boost = promo_flags * np.random.uniform(80, 180, n_days)

    noise = np.random.normal(0, 35, n_days)

    sales = trend + yearly_seasonality + weekly_seasonality + holiday_boost + promo_boost + noise
    sales = np.clip(sales, 0, None).round(0)

    return pd.DataFrame({
        "date": dates,
        "store_id": store_id,
        "sales": sales,
        "is_promo": promo_flags,
        "day_of_week": dates.dayofweek,
        "month": dates.month,
    })


if __name__ == "__main__":
    df1 = generate_store_sales("Store_A", base_level=500, trend_rate=0.15, promo_rate=0.08)
    df2 = generate_store_sales("Store_B", base_level=300, trend_rate=0.08, promo_rate=0.12)
    df3 = generate_store_sales("Store_C", base_level=750, trend_rate=0.25, promo_rate=0.05)

    df = pd.concat([df1, df2, df3], ignore_index=True)
    df.to_csv("data/retail_sales.csv", index=False)
    print(f"Generated {len(df)} rows across {df['store_id'].nunique()} stores")
    print(df.groupby("store_id")["sales"].describe())
