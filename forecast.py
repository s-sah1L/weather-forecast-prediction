"""Forecast tomorrow from the latest observations.

Usage:  python forecast.py [path_to_csv]      (default: weather_data.csv)
The CSV needs at least 8 consecutive daily rows (no gaps) so that lag-7 features exist.
"""
import sys
import joblib
import numpy as np
import pandas as pd

from features import make_features


def main(path="weather_data.csv"):
    df = pd.read_csv(path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    if len(df) < 8:
        sys.exit("Need at least 8 days of data.")
    if (df["date"].diff().dropna() != pd.Timedelta(days=1)).any():
        sys.exit("Input data has gaps; the forecast script needs consecutive daily rows.")

    bundle = joblib.load("weather_models.joblib")
    reg, clf = bundle["regressor"], bundle["classifier"]
    features, threshold = bundle["features"], bundle["threshold"]

    latest = make_features(df.tail(30)).iloc[[-1]]
    X = latest[features]
    last = df.iloc[-1]
    tomorrow = last["date"] + pd.Timedelta(days=1)

    tree_preds = np.array([t.predict(X.values)[0] for t in reg.estimators_])
    temp, spread = tree_preds.mean(), tree_preds.std()
    p_rain = clf.predict_proba(X)[0, 1]

    if p_rain >= threshold:
        verdict = "Rain is likely"
    elif p_rain >= 0.25:
        verdict = "Rain is possible"
    else:
        verdict = "Rain is unlikely"

    line = "=" * 52
    print(line)
    print(f" Forecast for {tomorrow.strftime('%A, %d %B %Y')}")
    print(line)
    print(f" Latest observation ({last['date'].strftime('%d %b %Y')}): max {last['tmax']:.1f} C, "
          f"humidity {last['humidity']:.0f}%, pressure {last['pressure']:.1f} hPa")
    print(f" Expected maximum temperature : {temp:.1f} C (about +/- {spread:.1f} C)")
    print(f" Chance of rain : {p_rain:.0%} -> {verdict}")
    print(line)


if __name__ == "__main__":
    main(*sys.argv[1:2])
