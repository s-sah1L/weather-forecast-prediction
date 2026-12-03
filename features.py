"""Feature engineering. Every feature uses observations up to the current day only (no leakage)."""
import numpy as np
import pandas as pd

FEATURES = [
    # current observations (6)
    "tmax", "tmin", "humidity", "pressure", "wind", "rainfall",
    # lags (3)
    "tmax_lag1", "tmax_lag7", "humidity_lag1",
    # rolling 7-day means (4)
    "tmax_roll7", "humidity_roll7", "rainfall_roll7", "wind_roll7",
    # pressure changes (2)
    "pressure_change_1d", "pressure_change_3d",
    # seasonality (2)
    "doy_sin", "doy_cos",
]  # 17 features


def make_features(df):
    d = df.sort_values("date").reset_index(drop=True)
    f = pd.DataFrame({"date": d["date"]})
    for c in ["tmax", "tmin", "humidity", "pressure", "wind", "rainfall"]:
        f[c] = d[c]
    f["tmax_lag1"] = d["tmax"].shift(1)        # yesterday's max temperature
    f["tmax_lag7"] = d["tmax"].shift(7)        # one week ago
    f["humidity_lag1"] = d["humidity"].shift(1)
    f["tmax_roll7"] = d["tmax"].rolling(7).mean()
    f["humidity_roll7"] = d["humidity"].rolling(7).mean()
    f["rainfall_roll7"] = d["rainfall"].rolling(7).mean()
    f["wind_roll7"] = d["wind"].rolling(7).mean()
    f["pressure_change_1d"] = d["pressure"].diff(1)
    f["pressure_change_3d"] = d["pressure"].diff(3)
    doy = d["date"].dt.dayofyear
    f["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return f


def make_dataset(df):
    """Features plus targets (tomorrow's tmax and rain flag). Rows with NaN are dropped."""
    d = df.sort_values("date").reset_index(drop=True)
    f = make_features(d)
    f["target_tmax"] = d["tmax"].shift(-1)
    f["target_rain"] = d["rain"].shift(-1)
    f["baseline_rain"] = d["rain"]  # persistence: tomorrow's rain = today's rain
    f = f.dropna().reset_index(drop=True)
    f["target_rain"] = f["target_rain"].astype(int)
    return f
