"""Train and evaluate the temperature regressor and rain classifier with a time-based split."""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             mean_squared_error, r2_score, roc_auc_score)

from features import FEATURES, make_dataset

RF_PARAMS = dict(n_estimators=200, min_samples_leaf=3, random_state=42)
RAIN_THRESHOLD = 0.5
TEST_DAYS = 365


def main():
    df = pd.read_csv("weather_data.csv", parse_dates=["date"])
    data = make_dataset(df)

    # ---- time-based split: last 365 days are the test set ----
    split = data["date"].max() - pd.Timedelta(days=TEST_DAYS)
    train, test = data[data.date <= split], data[data.date > split]
    print(f"Days of data: {len(df)} | usable rows: {len(data)} | features: {len(FEATURES)}")
    print(f"Train rows: {len(train)} | Test rows: {len(test)}")

    reg = RandomForestRegressor(**RF_PARAMS)
    reg.fit(train[FEATURES], train["target_tmax"])
    clf = RandomForestClassifier(**RF_PARAMS)
    clf.fit(train[FEATURES], train["target_rain"])

    # ---- evaluation ----
    pred_t = reg.predict(test[FEATURES])
    proba = clf.predict_proba(test[FEATURES])[:, 1]
    pred_r = (proba >= RAIN_THRESHOLD).astype(int)

    results = {
        "tmax_mae": mean_absolute_error(test["target_tmax"], pred_t),
        "tmax_mae_baseline": mean_absolute_error(test["target_tmax"], test["tmax"]),
        "tmax_rmse": float(np.sqrt(mean_squared_error(test["target_tmax"], pred_t))),
        "tmax_r2": r2_score(test["target_tmax"], pred_t),
        "rain_accuracy": accuracy_score(test["target_rain"], pred_r),
        "rain_accuracy_baseline": accuracy_score(test["target_rain"], test["baseline_rain"]),
        "rain_roc_auc": roc_auc_score(test["target_rain"], proba),
        "rain_f1": f1_score(test["target_rain"], pred_r),
        "rain_frequency_test": float(test["target_rain"].mean()),
    }
    results = {k: round(float(v), 3) for k, v in results.items()}

    print("\nTest-set results (last 365 days)")
    print(f"{'Task':<18}{'Metric':<12}{'Model':>9}{'Baseline':>10}")
    print(f"{'Max temperature':<18}{'MAE (C)':<12}{results['tmax_mae']:>9.3f}{results['tmax_mae_baseline']:>10.3f}")
    print(f"{'Max temperature':<18}{'RMSE (C)':<12}{results['tmax_rmse']:>9.3f}{'-':>10}")
    print(f"{'Max temperature':<18}{'R2':<12}{results['tmax_r2']:>9.3f}{'-':>10}")
    print(f"{'Rain tomorrow':<18}{'Accuracy':<12}{results['rain_accuracy']:>9.3f}{results['rain_accuracy_baseline']:>10.3f}")
    print(f"{'Rain tomorrow':<18}{'ROC AUC':<12}{results['rain_roc_auc']:>9.3f}{'-':>10}")
    print(f"{'Rain tomorrow':<18}{'F1-score':<12}{results['rain_f1']:>9.3f}{'-':>10}")
    print(f"\nRainy days in test year: {results['rain_frequency_test']:.1%}")

    with open("metrics.json", "w") as fh:
        json.dump(results, fh, indent=2)

    # ---- final models: retrain on all rows and save ----
    reg_final = RandomForestRegressor(**RF_PARAMS).fit(data[FEATURES], data["target_tmax"])
    clf_final = RandomForestClassifier(**RF_PARAMS).fit(data[FEATURES], data["target_rain"])
    joblib.dump({"regressor": reg_final, "classifier": clf_final,
                 "features": FEATURES, "threshold": RAIN_THRESHOLD}, "weather_models.joblib")
    print("\nSaved final models (trained on all rows) to weather_models.joblib")


if __name__ == "__main__":
    main()
