# ML-Based Weather Forecast: Next-Day Temperature and Rain Prediction

Random Forest pipeline that forecasts tomorrow's maximum temperature (regressor) and
rain probability (classifier) from recent daily observations.

## Setup
    pip install -r requirements.txt     # Python 3.9+, no GPU needed

## Run (in order)
    python generate_data.py   # 1,825 simulated days ending 1 Dec 2026 -> weather_data.csv
    python train_model.py     # time-based split, metrics vs persistence baseline, saves weather_models.joblib
    python forecast.py        # forecast for tomorrow from the latest 8+ days (or: python forecast.py my.csv)

## Design (per the report)
- 17 features from current values, lags, 7-day rolling means, pressure changes, sin/cos day-of-year (no leakage)
- Targets: tomorrow's tmax and rain flag
- Split: last 365 days = test (1,452 train / 365 test rows)
- RandomForest(n_estimators=200, min_samples_leaf=3), rain threshold 0.5
- Baseline: "tomorrow equals today"
- Final models retrained on all rows and saved

## Real data
Replace weather_data.csv with real observations (e.g. Open-Meteo) using columns:
date, tmax, tmin, humidity, pressure, wind, rainfall, rain (0/1), then rerun train_model.py.
The data is simulated, so metrics are indicative only; exact values vary with the simulator seed.
