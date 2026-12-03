"""Generate a simulated five-year daily weather dataset (1,825 days ending 1 Dec 2026).

Columns: date, tmax, tmin, humidity, pressure, wind, rainfall, rain
Real observations (e.g. from Open-Meteo) can replace the CSV if they use the same columns.
"""
import numpy as np
import pandas as pd

N_DAYS = 1825
END_DATE = "2026-12-01"


def generate(seed=42):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=END_DATE, periods=N_DAYS, freq="D")
    doy = dates.dayofyear.values
    season = np.sin(2 * np.pi * (doy - 110) / 365.25)  # warm mid-year, cool at year end

    # Pressure: slow AR(1) weather systems around 1013 hPa, with a small seasonal term
    p_anom = np.zeros(N_DAYS)
    for t in range(1, N_DAYS):
        p_anom[t] = 0.85 * p_anom[t - 1] + rng.normal(0, 2.2)
    pressure = 1013 + p_anom - 1.5 * season

    # Rain occurrence: depends on falling pressure, season (wetter in warm months), persistence
    rain = np.zeros(N_DAYS, dtype=int)
    humidity = np.zeros(N_DAYS)
    rainfall = np.zeros(N_DAYS)
    h_state = 0.0
    for t in range(N_DAYS):
        h_state = 0.7 * h_state + rng.normal(0, 7)
        humidity[t] = np.clip(60 + 8 * season[t] + h_state - 1.2 * p_anom[t], 20, 100)
        # Rain tomorrow is driven by today's humidity and pressure trend (what a forecaster sees)
        if t > 0:
            dp = pressure[t] - pressure[t - 1]
            logit = (-4.0 + 0.15 * (humidity[t - 1] - 60) - 0.70 * dp
                     - 0.15 * p_anom[t - 1] + 0.5 * season[t]
                     + (0.5 if rain[t - 1] else 0.0))
        else:
            logit = -4.0
        prob = 1 / (1 + np.exp(-logit))
        rain[t] = int(rng.random() < prob)
        if rain[t]:
            rainfall[t] = round(float(rng.gamma(1.6, 4.5)) + 0.2, 1)

    # Temperature: season + AR(1) noise, cooler on rainy days and low-pressure days
    noise = np.zeros(N_DAYS)
    for t in range(1, N_DAYS):
        noise[t] = 0.55 * noise[t - 1] + rng.normal(0, 1.2)
    tmax = 22 + 7 * season + noise + 0.12 * p_anom - 2.0 * rain + rng.normal(0, 0.5, N_DAYS)
    tmin = tmax - (8 - 2.0 * rain + rng.normal(0, 1.0, N_DAYS))
    wind = np.clip(12 + 3 * rng.standard_normal(N_DAYS) - 0.4 * p_anom + 4 * rain, 0, None)

    return pd.DataFrame({
        "date": dates,
        "tmax": tmax.round(1),
        "tmin": tmin.round(1),
        "humidity": humidity.round(0),
        "pressure": pressure.round(1),
        "wind": wind.round(1),
        "rainfall": rainfall,
        "rain": rain,
    })


if __name__ == "__main__":
    df = generate()
    df.to_csv("weather_data.csv", index=False)
    print(f"Saved weather_data.csv: {len(df)} days, "
          f"{df.date.min().date()} to {df.date.max().date()}, "
          f"rain days = {df.rain.mean():.1%}")
