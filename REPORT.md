# Project Report: Smart City Traffic Forecasting

**Machine Learning Internship Project — UCT**

## Background

This project was completed as part of a Machine Learning internship at
UCT, under the **Smart City** track — one of the domain areas UCT scopes
internship projects around, reflecting current industrial demand and
ongoing company work in this space.

## Problem Statement & Relevance

City governments are increasingly digitizing infrastructure planning.
Traffic congestion is a major pain point, and understanding traffic
patterns at key junctions — including how holidays and weekends differ
from normal working days — helps plan infrastructure and manage peak
demand proactively rather than reactively.

## Design

- **Input features**: calendar features (hour, day-of-week, month,
  weekend flag, holiday flag) plus lag features (1 hour, 24 hours, 168
  hours / 1 week back) and a 24-hour rolling mean of vehicle count.
- **Target**: vehicle count for the next hour, per junction.
- **Modeling choice**: Random Forest Regressor — robust to the mixed
  scale of calendar and lag features, and handles the non-linear daily
  rush-hour shape well without manual curve fitting.
- **Validation strategy**: chronological train/test split (last 15% of
  the timeline held out) rather than a random split, since random
  splitting would let the model "see the future" through lag features.

## Implementation Details

1. Loaded hourly traffic data for 4 junctions (real dataset schema
   replicated via a synthetic generator for development, see README).
2. Engineered calendar features and lag/rolling features per junction.
3. Split chronologically into train (first 85%) and test (last 15%).
4. Trained a `RandomForestRegressor` (300 estimators, max depth 14).
5. Evaluated with MAE, RMSE, R² on the held-out future window.
6. Generated an actual-vs-predicted time series plot for Junction 1 and
   a feature importance chart.

## Results

The model achieves an R² of ~0.95 on the held-out future window, with
lag features (particularly the previous hour and previous-week same-hour
count) dominating feature importance — more so than the raw calendar
features. The Junction 1 forecast plot shows the model tracking daily
rush-hour peaks closely, with slightly more error around holidays, where
traffic deviates most from the recent pattern.

## Learnings

- Short-horizon time series forecasting is often "mostly memory": recent
  lag values carry more signal than derived calendar features.
- Validation methodology matters as much as model choice — a random
  train/test split would have produced misleadingly high accuracy due to
  lag-feature leakage.
- Holiday effects are the hardest part of the signal to capture with a
  single binary flag; performance on holidays specifically lags behind
  the average, suggesting room for a holiday-specific feature or
  training subset.

## Future Work

- Validate against the real dataset from the government traffic sensors.
- Add multi-step-ahead forecasting (e.g., predict the next 6 hours at
  once) for more actionable infrastructure planning.
- Benchmark against SARIMA/Prophet as classical time-series baselines.
