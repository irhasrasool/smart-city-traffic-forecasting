"""
generate_sample_data.py

The original "Smart City Traffic Patterns" dataset is distributed via a
Google Drive link and can't be auto-downloaded in this environment. This
script generates a synthetic but realistic hourly traffic-count dataset for
4 junctions (daily/weekly seasonality + holiday effects + growth trend),
matching the structure of the real dataset, so the pipeline runs end to end.

To use the REAL dataset instead:
  1. Download it from the link in README.md
  2. Save it as data/traffic.csv with columns: DateTime, Junction, Vehicles
  3. Skip this script - train.py will use whatever CSV is in data/
"""
import numpy as np
import pandas as pd

RNG = np.random.default_rng(7)

START = pd.Timestamp("2016-11-01")
END = pd.Timestamp("2018-06-30 23:00:00")
dates = pd.date_range(START, END, freq="h")

# a handful of fixed "holidays" with traffic spikes/drops
HOLIDAYS = pd.to_datetime([
    "2017-01-01", "2017-01-26", "2017-08-15", "2017-10-02", "2017-10-19",
    "2017-12-25", "2018-01-01", "2018-01-26", "2018-03-02",
])

JUNCTION_BASE = {1: 40, 2: 25, 3: 15, 4: 8}
JUNCTION_GROWTH = {1: 0.00006, 2: 0.00004, 3: 0.00003, 4: 0.00002}

rows = []
for junction, base in JUNCTION_BASE.items():
    growth = JUNCTION_GROWTH[junction]
    for t in dates:
        hour = t.hour
        dow = t.dayofweek  # 0=Mon
        days_elapsed = (t - START).days

        # daily pattern: morning + evening rush peaks
        daily = 1 + 0.6 * np.exp(-((hour - 9) ** 2) / 8) + 0.8 * np.exp(-((hour - 18) ** 2) / 8)
        # weekly pattern: weekends lighter
        weekly = 0.7 if dow >= 5 else 1.0
        # long-term growth (city traffic increasing over time)
        trend = 1 + growth * days_elapsed
        # holiday effect
        holiday = 0.5 if t.normalize() in HOLIDAYS else 1.0

        noise = RNG.normal(1, 0.12)
        vehicles = max(base * daily * weekly * trend * holiday * noise, 0)

        rows.append({
            "DateTime": t,
            "Junction": junction,
            "Vehicles": int(round(vehicles)),
            "IsHoliday": int(t.normalize() in HOLIDAYS),
        })

df = pd.DataFrame(rows).sort_values(["Junction", "DateTime"]).reset_index(drop=True)
df.to_csv("data/traffic.csv", index=False)
print(f"Generated {len(df)} rows -> data/traffic.csv")
print(df.head())
