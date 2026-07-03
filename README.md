# Smart City Traffic Forecasting 🚦

Forecasts hourly vehicle counts at 4 city junctions, accounting for daily
rush-hour patterns, weekday/weekend differences, holidays, and long-term
traffic growth.

## Problem Statement

A city government wants a robust traffic system that anticipates peaks in
advance, to plan infrastructure and manage congestion. Traffic patterns
differ meaningfully between weekdays, weekends, and holidays, so a
forecasting model needs to account for calendar effects, not just recent
trend.

## Dataset

Real source: [Smart City Traffic Patterns dataset](https://drive.google.com/file/d/1y61cDyuO9Zrp1fSchWcAmCxk0B6SMx7X/view?usp=sharing)
(hourly vehicle counts at 4 junctions).

This repo ships with a **synthetic dataset** (`src/generate_sample_data.py`)
generated with realistic daily/weekly seasonality, holiday dips, and growth
trend per junction, since the original is only distributed as a Drive
link. To use the real data, download it, save as `data/traffic.csv` with
columns `DateTime, Junction, Vehicles`, and skip the generation script.

| Column | Type | Description |
|---|---|---|
| DateTime | datetime | Hourly timestamp |
| Junction | int | Junction ID (1–4) |
| Vehicles | int | **Target** — vehicle count that hour |
| IsHoliday | int | 1 if date is a public holiday |

## Approach

1. **Feature engineering**: hour, day-of-week, month, weekend flag,
   holiday flag, plus lag features (t-1 hour, t-24 hours, t-168 hours /
   1 week) and a 24-hour rolling mean.
2. **Model**: `RandomForestRegressor` (300 trees, max depth 14).
3. **Evaluation**: **time-based split** — trained on the first 85% of the
   timeline, tested on the most recent 15% (no shuffling, since this is a
   time series and shuffling would leak future information into training).

## Results

| Metric | Value |
|---|---|
| MAE | ~2.7 vehicles/hour |
| RMSE | ~3.9 vehicles/hour |
| R² | ~0.95 |

![Junction 1 Forecast](outputs/junction1_forecast.png)
![Feature Importance](outputs/feature_importance.png)

## Project Structure

```
smart-city-traffic-forecasting/
├── data/                        # CSV data (generated or real)
├── src/
│   ├── generate_sample_data.py  # synthetic data generator
│   └── train.py                 # feature engineering + training + evaluation
├── outputs/                     # metrics.json, plots, saved model
├── requirements.txt
└── README.md
```

## How to Run

```bash
pip install -r requirements.txt
python src/generate_sample_data.py   # or supply your own data/traffic.csv
python src/train.py
```

Outputs (`metrics.json`, plots, `model.joblib`) are written to `outputs/`.

## Learnings

- Lag features (previous hour, previous day, previous week) are by far the
  strongest predictors for short-horizon traffic forecasting — recent
  history matters more than calendar features alone.
- A time-based train/test split is essential for time series problems;
  a random split would leak future values via lag features and
  overstate accuracy.
- Holiday effects are easy to model as a binary flag but require an
  accurate, externally maintained holiday calendar for real deployment.

## Next Steps

- Validate against the real dataset.
- Extend to multi-step-ahead forecasting (predict several hours out at
  once) instead of one-hour-ahead.
- Compare against classical time series models (SARIMA, Prophet) as
  baselines.
