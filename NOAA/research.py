import pandas as pd
import numpy as np
import requests
from io import StringIO
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# -----------------------------
# CONFIG
# -----------------------------
BUOYS = {
    "42040": "Offshore Louisiana",
    "42019": "North Central Gulf",
    "42012": "Gulf of Mexico Central"
}

BASE_URL = "https://www.ndbc.noaa.gov/data/realtime2/{}.txt"

# -----------------------------
# FETCH DATA
# -----------------------------
def fetch_buoy(station_id):
    url = BASE_URL.format(station_id)
    response = requests.get(url)
    raw = response.text

    df = pd.read_csv(
        StringIO(raw),
        delim_whitespace=True,
        skiprows=[1]
    )

    df.replace("MM", np.nan, inplace=True)

    # Build datetime
    df["datetime"] = pd.to_datetime(
        df[["#YY", "MM", "DD", "hh", "mm"]].astype(str).agg("-".join, axis=1),
        errors="coerce"
    )

    df = df.rename(columns={
        "WVHT": "wave_height",
        "DPD": "dominant_period",
        "WSPD": "wind_speed",
        "PRES": "pressure",
        "WTMP": "water_temp"
    })

    df["station"] = station_id
    return df

# -----------------------------
# LOAD ALL BUOYS
# -----------------------------
dfs = []
for buoy in BUOYS:
    try:
        dfs.append(fetch_buoy(buoy))
    except Exception as e:
        print(f"Failed {buoy}: {e}")

data = pd.concat(dfs)

# -----------------------------
# CLEANING
# -----------------------------
data = data.sort_values("datetime")
data = data.dropna(subset=["wave_height", "wind_speed", "pressure"])

# -----------------------------
# FEATURE ENGINEERING
# -----------------------------

# Wave energy proxy (important for Gulf storm intensity)
data["wave_energy"] = data["wave_height"]**2 * data["dominant_period"]

# Pressure anomaly (storm detection)
data["pressure_anomaly"] = data["pressure"] - data["pressure"].rolling(24).mean()

# Wind-wave interaction
data["wind_wave_ratio"] = data["wind_speed"] / (data["wave_height"] + 0.1)

# Rolling volatility (ocean instability)
data["wave_volatility"] = data["wave_height"].rolling(12).std()

# -----------------------------
# STORM DETECTION LOGIC
# -----------------------------
def detect_storm(row):
    if (
        row["pressure_anomaly"] < -5 and
        row["wave_height"] > 2.5 and
        row["wind_speed"] > 10
    ):
        return 1
    return 0

data["storm_flag"] = data.apply(detect_storm, axis=1)

# -----------------------------
# CLUSTER OCEAN STATES
# -----------------------------
features = data[[
    "wave_height",
    "wind_speed",
    "pressure",
    "wave_energy"
]].dropna()

scaler = StandardScaler()
X = scaler.fit_transform(features)

kmeans = KMeans(n_clusters=4, random_state=42)
data.loc[features.index, "ocean_state"] = kmeans.fit_predict(X)

# -----------------------------
# ANALYTICS OUTPUT
# -----------------------------

# Storm frequency by station
storm_summary = data.groupby("station")["storm_flag"].sum()
print("\nStorm Events by Buoy:\n", storm_summary)

# Average wave energy
energy_summary = data.groupby("station")["wave_energy"].mean()
print("\nWave Energy (Mean):\n", energy_summary)

# -----------------------------
# VISUALIZATION
# -----------------------------
plt.figure(figsize=(12,6))
sns.lineplot(data=data, x="datetime", y="wave_height", hue="station")
plt.title("Wave Height Trends - Gulf Coast")
plt.show()

# Ocean state clusters
plt.figure(figsize=(8,6))
sns.scatterplot(
    data=data,
    x="wave_height",
    y="wind_speed",
    hue="ocean_state",
    palette="viridis"
)
plt.title("Ocean State Clustering")
plt.show()

# -----------------------------
# INSIGHT ENGINE
# -----------------------------
def interpret_conditions(row):
    if row["storm_flag"]:
        return "Storm Conditions"
    elif row["wave_height"] < 1:
        return "Calm"
    elif row["wave_height"] < 2:
        return "Moderate"
    else:
        return "Rough"

data["condition_label"] = data.apply(interpret_conditions, axis=1)

print("\nCondition Distribution:")
print(data["condition_label"].value_counts())