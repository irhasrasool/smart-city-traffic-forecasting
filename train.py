"""
train.py - Forecasts hourly vehicle counts at each of 4 city junctions
using calendar/time features + lag features, evaluated on a held-out
future time window (no shuffling - this is a time series).

Usage:
    python src/train.py
"""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_PATH = "data/traffic.csv"


def load_data(path=DATA_PATH):
    df = pd.read_csv(path, parse_dates=["DateTime"])
    return df


def add_features(df):
    df = df.sort_values(["Junction", "DateTime"]).copy()
    df["hour"] = df["DateTime"].dt.hour
    df["dayofweek"] = df["DateTime"].dt.dayofweek
    df["month"] = df["DateTime"].dt.month
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)

    # lag / rolling features per junction (previous hour, previous day, previous week)
    for lag, name in [(1, "lag_1"), (24, "lag_24"), (24 * 7, "lag_168")]:
        df[name] = df.groupby("Junction")["Vehicles"].shift(lag)
    df["rolling_mean_24"] = (
        df.groupby("Junction")["Vehicles"].shift(1).rolling(24).mean().reset_index(0, drop=True)
    )
    df = df.dropna().reset_index(drop=True)
    return df


FEATURES = ["Junction", "hour", "dayofweek", "month", "is_weekend", "IsHoliday",
            "lag_1", "lag_24", "lag_168", "rolling_mean_24"]


def main():
    df = load_data()
    df = add_features(df)

    # time-based split: last 15% of the timeline (per junction) is the test set
    cutoff = df["DateTime"].quantile(0.85)
    train_df = df[df["DateTime"] <= cutoff]
    test_df = df[df["DateTime"] > cutoff]

    X_train, y_train = train_df[FEATURES], train_df["Vehicles"]
    X_test, y_test = test_df[FEATURES], test_df["Vehicles"]

    model = RandomForestRegressor(n_estimators=150, max_depth=12, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    metrics = {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "R2": round(r2, 4),
               "test_start": str(test_df["DateTime"].min()), "test_end": str(test_df["DateTime"].max())}
    print("Test set performance:", metrics)

    with open("outputs/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Plot: actual vs predicted for Junction 1 over the test window
    j1_test = test_df[test_df["Junction"] == 1].copy()
    j1_test["pred"] = model.predict(j1_test[FEATURES])
    plt.figure(figsize=(11, 4))
    plt.plot(j1_test["DateTime"], j1_test["Vehicles"], label="Actual", linewidth=1)
    plt.plot(j1_test["DateTime"], j1_test["pred"], label="Predicted", linewidth=1, alpha=0.8)
    plt.title("Junction 1 - Actual vs Predicted Hourly Traffic (Test Window)")
    plt.xlabel("DateTime")
    plt.ylabel("Vehicles")
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/junction1_forecast.png", dpi=150)
    plt.close()

    # Feature importance plot
    importances = model.feature_importances_
    order = np.argsort(importances)
    plt.figure(figsize=(7, 5))
    plt.barh([FEATURES[i] for i in order], importances[order])
    plt.xlabel("Importance")
    plt.title("Feature Importances")
    plt.tight_layout()
    plt.savefig("outputs/feature_importance.png", dpi=150)
    plt.close()

    joblib.dump(model, "outputs/model.joblib", compress=3)
    print("Saved model, metrics, and plots to outputs/")


if __name__ == "__main__":
    main()
