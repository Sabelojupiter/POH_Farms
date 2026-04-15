"""
NDBC Ocean Intelligence Engine
================================
Full-spectrum analysis of all accessible data from the
NOAA National Data Buoy Center (https://www.ndbc.noaa.gov/).

Data types covered:
  - Standard meteorological  (.txt)
  - Spectral wave summary    (.spec)
  - Raw spectral density     (.data_spec)
  - Spectral wave direction  (.swdir / .swdir2 / .swr1 / .swr2)
  - Continuous winds         (.cwind)
  - Oceanographic            (.ocean)
  - ADCP currents            (.adcp)
  - Tide / water level       (.tide)
  - Historical stdmet        (yearly .txt.gz archives)

Analysis pipeline:
  1. Fetch full active station inventory (activestations.xml)
  2. Parallel bulk fetch of real-time data
  3. Deep feature engineering (wave, pressure, wind, thermal)
  4. Multi-level storm detection
  5. Isolation-Forest anomaly detection
  6. K-Means ocean state clustering
  7. PCA decomposition
  8. Spectral (FFT) time-series analysis
  9. Per-station and per-region summaries
"""

# ─────────────────────────────────────────────────────────────
# IMPORTS
# ─────────────────────────────────────────────────────────────
import os
import json
import gzip
import time
import warnings
import concurrent.futures
import xml.etree.ElementTree as ET
from io import StringIO, BytesIO
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests
from scipy import signal, stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────
NDBC_BASE        = "https://www.ndbc.noaa.gov"
REALTIME_BASE    = f"{NDBC_BASE}/data/realtime2"
HISTORICAL_BASE  = f"{NDBC_BASE}/data/historical"
STATIONS_XML_URL = f"{NDBC_BASE}/activestations.xml"
STATION_TABLE    = f"{NDBC_BASE}/data/stations/station_table.txt"

REALTIME_EXTENSIONS = {
    "stdmet":    ".txt",
    "spec":      ".spec",
    "data_spec": ".data_spec",
    "swdir":     ".swdir",
    "swdir2":    ".swdir2",
    "swr1":      ".swr1",
    "swr2":      ".swr2",
    "cwind":     ".cwind",
    "ocean":     ".ocean",
    "adcp":      ".adcp",
    "tide":      ".tide",
}

HISTORICAL_TYPES = [
    "stdmet", "cwind", "swden", "swdir", "swdir2", "swr1", "swr2", "adcp", "ocean"
]

# NOAA missing-value sentinels
NOAA_NA = ["MM", "99.0", "999", "999.0", "9999", "9999.0",
           "99999", "99999.0", "999.00", "9999.00"]

OCEAN_REGIONS = {
    "Gulf of Mexico":   {"lat": (18,  31),  "lon": (-98,  -80)},
    "Atlantic Coast":   {"lat": (24,  47),  "lon": (-82,  -65)},
    "Pacific Coast":    {"lat": (30,  50),  "lon": (-130, -115)},
    "Alaska / Arctic":  {"lat": (54,  72),  "lon": (-180, -130)},
    "Hawaii":           {"lat": (18,  23),  "lon": (-162, -154)},
    "Great Lakes":      {"lat": (41,  49),  "lon": (-92,  -75)},
    "Caribbean":        {"lat": (14,  25),  "lon": (-85,  -60)},
    "W. Pacific / TAO": {"lat": (-15, 20),  "lon": (130,  180)},
}

STDMET_RENAME = {
    "WVHT": "wave_height",
    "DPD":  "dominant_period",
    "APD":  "avg_period",
    "MWD":  "wave_direction",
    "WSPD": "wind_speed",
    "WDIR": "wind_dir",
    "GST":  "gust",
    "PRES": "pressure",
    "ATMP": "air_temp",
    "WTMP": "water_temp",
    "DEWP": "dewpoint",
    "VIS":  "visibility",
    "PTDY": "pressure_tendency",
    "TIDE": "tide",
}

CACHE_DIR = os.path.join(os.path.dirname(__file__), "ndbc_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "POH-Farms-NDBC-Engine/1.0"})

# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────

def _cache_path(name: str) -> str:
    return os.path.join(CACHE_DIR, name)


def _cache_fresh(path: str, max_age_s: int = 3600) -> bool:
    return os.path.exists(path) and (time.time() - os.path.getmtime(path)) < max_age_s


def _get(url: str, timeout: int = 20) -> requests.Response | None:
    try:
        r = SESSION.get(url, timeout=timeout)
        return r if r.status_code == 200 else None
    except Exception:
        return None


def _build_datetime(df: pd.DataFrame) -> pd.DataFrame:
    """Construct a datetime column from NDBC date/time columns."""
    candidates = [
        ["YY", "MM", "DD", "hh", "mm"],
        ["#YY", "MM", "DD", "hh", "mm"],
        ["YYYY", "MM", "DD", "hh", "mm"],
        ["YY", "MM", "DD", "hh"],
        ["#YY", "MM", "DD", "hh"],
        ["YYYY", "MM", "DD", "hh"],
    ]

    for cols in candidates:
        if all(c in df.columns for c in cols):
            parts = df[cols].copy()
            rename = {}
            if "YY" in parts.columns:
                rename["YY"] = "year"
            if "#YY" in parts.columns:
                rename["#YY"] = "year"
            if "YYYY" in parts.columns:
                rename["YYYY"] = "year"
            if "MM" in parts.columns:
                rename["MM"] = "month"
            if "DD" in parts.columns:
                rename["DD"] = "day"
            if "hh" in parts.columns:
                rename["hh"] = "hour"
            if "mm" in parts.columns:
                rename["mm"] = "minute"

            parts = parts.rename(columns=rename)
            for c in parts.columns:
                parts[c] = pd.to_numeric(parts[c], errors="coerce")

            if "year" in parts.columns:
                parts.loc[parts["year"] < 100, "year"] += 2000

            df["datetime"] = pd.to_datetime(parts, errors="coerce")
            return df
    return df


# ─────────────────────────────────────────────────────────────
# STATION INVENTORY
# ─────────────────────────────────────────────────────────────

def fetch_all_stations(force: bool = False) -> pd.DataFrame:
    """
    Download the full NDBC active station inventory from activestations.xml.
    Returns a DataFrame with id, name, lat, lon, owner, data flags, and region.
    Results are cached for 1 hour.
    """
    path = _cache_path("stations.json")
    if not force and _cache_fresh(path, 3600):
        with open(path) as f:
            return pd.DataFrame(json.load(f))

    print("  Downloading station inventory...")
    resp = _get(STATIONS_XML_URL, timeout=30)
    if resp is None:
        raise RuntimeError("Could not fetch activestations.xml")

    root = ET.fromstring(resp.text)
    stations = []

    # NOAA examples show lowercase <station ... />
    station_nodes = (
        root.findall(".//station")
        or root.findall(".//{*}station")
        or root.findall(".//Station")
        or root.findall(".//{*}Station")
    )

    for s in station_nodes:
        lat  = s.get("lat", "0") or "0"
        lon  = s.get("lon", "0") or "0"
        elev = s.get("elev", "0") or "0"

        try:
            lat_f = float(lat)
        except Exception:
            lat_f = np.nan

        try:
            lon_f = float(lon)
        except Exception:
            lon_f = np.nan

        try:
            elev_f = float(elev)
        except Exception:
            elev_f = np.nan

        stations.append({
            "id":           s.get("id", ""),
            "name":         s.get("name", ""),
            "lat":          lat_f,
            "lon":          lon_f,
            "elev":         elev_f,
            "owner":        s.get("owner", ""),
            "pgm":          s.get("pgm", ""),
            "type":         s.get("type", "buoy"),
            "met":          s.get("met") == "y",
            "currents":     s.get("currents") == "y",
            "waterquality": s.get("waterquality") == "y",
            "dart":         s.get("dart") == "y",
            "seq":          s.get("seq", ""),   # TAO may include this
        })

    if not stations:
        raise RuntimeError(
            "activestations.xml was fetched, but no station nodes were parsed. "
            "Check the XML body and tag names."
        )

    df = pd.DataFrame(stations)

    def _assign_region(row):
        lat = row.get("lat")
        lon = row.get("lon")
        if pd.isna(lat) or pd.isna(lon):
            return "Other"
        for region, b in OCEAN_REGIONS.items():
            if b["lat"][0] <= lat <= b["lat"][1] and b["lon"][0] <= lon <= b["lon"][1]:
                return region
        return "Other"

    df["region"] = df.apply(_assign_region, axis=1)

    with open(path, "w") as f:
        json.dump(df.to_dict("records"), f)

    return df

# ─────────────────────────────────────────────────────────────
# REAL-TIME FETCHERS
# ─────────────────────────────────────────────────────────────

def fetch_stdmet(station_id: str) -> pd.DataFrame | None:
    """Fetch standard meteorological real-time data (.txt)."""
    url  = f"{REALTIME_BASE}/{station_id}.txt"
    resp = _get(url)
    if resp is None:
        return None
    try:
        df = pd.read_csv(
            StringIO(resp.text),
            delim_whitespace=True,
            skiprows=[1],
            na_values=NOAA_NA,
        )
        df.columns = [c.lstrip("#") for c in df.columns]
        df = _build_datetime(df)
        df = df.rename(columns={k: v for k, v in STDMET_RENAME.items() if k in df.columns})
        df["station"] = station_id

        # Cast numeric columns
        num_cols = [c for c in df.columns
                    if c not in ("station", "datetime") and df[c].dtype == object]
        for c in num_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce")

        return df if not df.empty else None
    except Exception:
        return None


def fetch_spec(station_id: str) -> pd.DataFrame | None:
    """Fetch spectral wave summary data (.spec)."""
    url  = f"{REALTIME_BASE}/{station_id}.spec"
    resp = _get(url)
    if resp is None:
        return None
    try:
        df = pd.read_csv(
            StringIO(resp.text),
            delim_whitespace=True,
            skiprows=[1],
            na_values=NOAA_NA,
        )
        df.columns = [c.lstrip("#") for c in df.columns]
        df = _build_datetime(df)
        df["station"] = station_id
        for c in df.select_dtypes("object").columns:
            if c not in ("station", "datetime"):
                df[c] = pd.to_numeric(df[c], errors="coerce")
        return df if not df.empty else None
    except Exception:
        return None


def fetch_ocean(station_id: str) -> pd.DataFrame | None:
    """Fetch oceanographic data (.ocean) — temp/salinity/conductivity profiles."""
    url  = f"{REALTIME_BASE}/{station_id}.ocean"
    resp = _get(url)
    if resp is None:
        return None
    try:
        df = pd.read_csv(
            StringIO(resp.text),
            delim_whitespace=True,
            skiprows=[1],
            na_values=NOAA_NA,
        )
        df.columns = [c.lstrip("#") for c in df.columns]
        df = _build_datetime(df)
        df["station"] = station_id
        return df if not df.empty else None
    except Exception:
        return None


def fetch_cwind(station_id: str) -> pd.DataFrame | None:
    """Fetch continuous wind data (.cwind) — 10-min averaged winds."""
    url  = f"{REALTIME_BASE}/{station_id}.cwind"
    resp = _get(url)
    if resp is None:
        return None
    try:
        df = pd.read_csv(
            StringIO(resp.text),
            delim_whitespace=True,
            skiprows=[1],
            na_values=NOAA_NA,
        )
        df.columns = [c.lstrip("#") for c in df.columns]
        df = _build_datetime(df)
        df["station"] = station_id
        return df if not df.empty else None
    except Exception:
        return None


def fetch_tide(station_id: str) -> pd.DataFrame | None:
    """Fetch tide / water-level data (.tide)."""
    url  = f"{REALTIME_BASE}/{station_id}.tide"
    resp = _get(url)
    if resp is None:
        return None
    try:
        df = pd.read_csv(
            StringIO(resp.text),
            delim_whitespace=True,
            skiprows=[1],
            na_values=NOAA_NA,
        )
        df.columns = [c.lstrip("#") for c in df.columns]
        df = _build_datetime(df)
        df["station"] = station_id
        return df if not df.empty else None
    except Exception:
        return None


def fetch_adcp(station_id: str) -> pd.DataFrame | None:
    """Fetch ADCP current profiler data (.adcp)."""
    url  = f"{REALTIME_BASE}/{station_id}.adcp"
    resp = _get(url)
    if resp is None:
        return None
    try:
        df = pd.read_csv(
            StringIO(resp.text),
            delim_whitespace=True,
            skiprows=[1],
            na_values=NOAA_NA,
        )
        df.columns = [c.lstrip("#") for c in df.columns]
        df = _build_datetime(df)
        df["station"] = station_id
        return df if not df.empty else None
    except Exception:
        return None


def fetch_data_spec(station_id: str) -> list[dict] | None:
    """
    Fetch raw spectral wave density data (.data_spec).
    Returns a list of dicts: {datetime, station, frequencies, spectral_energy}.
    """
    url  = f"{REALTIME_BASE}/{station_id}.data_spec"
    resp = _get(url)
    if resp is None:
        return None
    try:
        lines = resp.text.splitlines()
        if len(lines) < 3:
            return None

        # Row 0: header with timestamps + frequency labels
        # Row 1: units row (skip)
        freq_labels = lines[0].lstrip("#").split()[5:]
        records = []
        for line in lines[2:]:
            parts = line.split()
            if len(parts) < 6:
                continue
            try:
                dt = datetime(
                    int(parts[0]), int(parts[1]), int(parts[2]),
                    int(parts[3]), int(parts[4]),
                )
                values = [float(v) if v != "MM" else np.nan for v in parts[5:]]
                records.append({
                    "datetime":       dt,
                    "station":        station_id,
                    "freq_labels":    freq_labels,
                    "spectral_energy": values,
                })
            except Exception:
                continue
        return records if records else None
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────
# HISTORICAL DATA FETCHER
# ─────────────────────────────────────────────────────────────

def fetch_historical_stdmet(station_id: str, year: int) -> pd.DataFrame | None:
    """
    Fetch a full year of historical standard meteorological data.
    URL pattern: /data/historical/stdmet/{station_id}h{year}.txt.gz
    """
    url  = f"{HISTORICAL_BASE}/stdmet/{station_id}h{year}.txt.gz"
    resp = _get(url, timeout=60)
    if resp is None:
        return None
    try:
        if resp.content[:2] == b"\x1f\x8b":
            raw = gzip.decompress(resp.content).decode("utf-8", errors="replace")
        else:
            raw = resp.text

        df = pd.read_csv(
            StringIO(raw),
            delim_whitespace=True,
            skiprows=[1],
            na_values=NOAA_NA,
        )
        df.columns = [c.lstrip("#") for c in df.columns]
        df = _build_datetime(df)
        df = df.rename(columns={k: v for k, v in STDMET_RENAME.items() if k in df.columns})
        df["station"] = station_id
        df["data_year"] = year
        return df if not df.empty else None
    except Exception:
        return None


def fetch_historical_range(station_id: str, years: list[int],
                            max_workers: int = 4) -> pd.DataFrame | None:
    """Fetch multiple years of historical data in parallel."""
    dfs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(fetch_historical_stdmet, station_id, y): y for y in years}
        for fut in concurrent.futures.as_completed(futures):
            df = fut.result()
            if df is not None:
                dfs.append(df)
    if not dfs:
        return None
    return pd.concat(dfs, ignore_index=True).sort_values("datetime")


# ─────────────────────────────────────────────────────────────
# PARALLEL BULK FETCHER
# ─────────────────────────────────────────────────────────────

def bulk_fetch_stdmet(station_ids: list[str],
                      max_workers: int = 25) -> dict[str, pd.DataFrame]:
    """Fetch stdmet for many stations concurrently."""
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(fetch_stdmet, sid): sid for sid in station_ids}
        for fut in concurrent.futures.as_completed(futures):
            sid = futures[fut]
            df  = fut.result()
            if df is not None and not df.empty:
                results[sid] = df
    return results


def load_all_realtime(stations_df: pd.DataFrame,
                      max_stations: int | None = None,
                      max_workers: int = 25) -> pd.DataFrame:
    """
    Load real-time stdmet data for all active meteorological stations.
    Returns a single concatenated DataFrame.
    """
    met_ids = stations_df[stations_df["met"] == True]["id"].tolist()
    if max_stations:
        met_ids = met_ids[:max_stations]

    print(f"  Fetching real-time data for {len(met_ids)} stations "
          f"({max_workers} parallel workers)...")

    raw = bulk_fetch_stdmet(met_ids, max_workers=max_workers)
    dfs = list(raw.values())

    if not dfs:
        return pd.DataFrame()

    combined = pd.concat(dfs, ignore_index=True)
    combined = combined.sort_values("datetime")
    return combined


# ─────────────────────────────────────────────────────────────
# FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate the full suite of derived ocean/atmosphere features.
    Called per-station (via groupby.apply) so rolling windows are correct.
    """
    df = df.copy().sort_values("datetime")

    # ── Wave features ───────────────────────────────────────
    if "wave_height" in df.columns:
        h = df["wave_height"]
        t = df.get("dominant_period", pd.Series(8, index=df.index))

        df["wave_energy"]        = h ** 2 * t
        df["wave_steepness"]     = h / (t ** 2 + 1e-6)
        df["wave_height_z"]      = (h - h.rolling(48, min_periods=6).mean()) / \
                                   (h.rolling(48, min_periods=6).std() + 1e-6)
        df["wave_volatility_6h"] = h.rolling(6,  min_periods=2).std()
        df["wave_volatility_24h"]= h.rolling(24, min_periods=4).std()
        df["wave_height_max_24h"]= h.rolling(24, min_periods=4).max()
        df["wave_height_ema"]    = h.ewm(span=12).mean()

    # ── Pressure features ────────────────────────────────────
    if "pressure" in df.columns:
        p = df["pressure"]

        df["pressure_1h_change"]  = p.diff(1)
        df["pressure_3h_change"]  = p.diff(3)
        df["pressure_6h_change"]  = p.diff(6)
        df["pressure_12h_change"] = p.diff(12)
        df["pressure_anomaly_24h"]= p - p.rolling(24, min_periods=6).mean()
        df["pressure_anomaly_72h"]= p - p.rolling(72, min_periods=12).mean()
        df["pressure_trend"]      = p.rolling(6, min_periods=3).apply(
            lambda x: np.polyfit(range(len(x)), x, 1)[0], raw=True
        )

    # ── Wind features ────────────────────────────────────────
    if "wind_speed" in df.columns:
        ws = df["wind_speed"]

        df["wind_speed_ma_6h"]  = ws.rolling(6,  min_periods=2).mean()
        df["wind_speed_ma_24h"] = ws.rolling(24, min_periods=4).mean()
        df["wind_volatility"]   = ws.rolling(12, min_periods=3).std()
        df["wind_speed_max_6h"] = ws.rolling(6,  min_periods=2).max()

        if "wind_dir" in df.columns:
            rad = np.deg2rad(df["wind_dir"])
            df["wind_u"] = -ws * np.sin(rad)   # eastward component
            df["wind_v"] = -ws * np.cos(rad)   # northward component

        if "gust" in df.columns:
            df["gust_factor"] = df["gust"] / (ws + 0.1)

    # ── Wind-wave coupling ───────────────────────────────────
    if "wind_speed" in df.columns and "wave_height" in df.columns:
        df["wind_wave_ratio"] = df["wind_speed"] / (df["wave_height"] + 0.1)
        if "dominant_period" in df.columns:
            df["wave_age"] = (df["dominant_period"] * 9.81) / \
                             (2 * np.pi * (df["wind_speed"] + 0.1))

    # ── Thermal features ────────────────────────────────────
    if "water_temp" in df.columns:
        wt = df["water_temp"]
        df["water_temp_anomaly"] = wt - wt.rolling(48, min_periods=8).mean()
        df["sst_trend"]          = wt.rolling(24, min_periods=6).apply(
            lambda x: np.polyfit(range(len(x)), x, 1)[0], raw=True
        )

    if "water_temp" in df.columns and "air_temp" in df.columns:
        df["air_sea_temp_diff"]  = df["air_temp"] - df["water_temp"]
        df["marine_instability"] = (df["air_sea_temp_diff"] < -2).astype(int)

    if "air_temp" in df.columns and "dewpoint" in df.columns:
        df["relative_humidity"] = 100 - 5 * (df["air_temp"] - df["dewpoint"])

    # ── Cyclone composite score ──────────────────────────────
    score = pd.Series(0.0, index=df.index)
    if "pressure_anomaly_24h" in df.columns:
        score += (-df["pressure_anomaly_24h"].clip(upper=0) / 10).fillna(0)
    if "wave_height" in df.columns:
        score += (df["wave_height"].clip(lower=0) / 6).fillna(0)
    if "wind_speed" in df.columns:
        score += (df["wind_speed"].clip(lower=0) / 25).fillna(0)
    df["cyclone_score"] = score.clip(lower=0)

    return df


# ─────────────────────────────────────────────────────────────
# STORM DETECTION
# ─────────────────────────────────────────────────────────────

def detect_storms(df: pd.DataFrame) -> pd.DataFrame:
    """
    Multi-level storm classification:
      0 = Normal
      1 = Advisory  (one or more thresholds approaching)
      2 = Warning    (active storm conditions)
      3 = Severe     (major storm / near-hurricane intensity)
    """
    df = df.copy()

    pa  = df.get("pressure_anomaly_24h", pd.Series(0.0, index=df.index))
    wh  = df.get("wave_height",          pd.Series(0.0, index=df.index))
    ws  = df.get("wind_speed",           pd.Series(0.0, index=df.index))
    p6  = df.get("pressure_6h_change",   pd.Series(0.0, index=df.index))
    gst = df.get("gust",                 pd.Series(0.0, index=df.index))

    adv    = (pa < -3)  | (wh > 2.0)  | (ws > 8)
    warn   = (pa < -5)  & (wh > 2.5)  & (ws > 10)
    severe = (pa < -10) & (wh > 4.0)  & (ws > 17.5)
    rapid  = p6 < -6                                     # rapid intensification

    df["storm_level"] = 0
    df.loc[adv,    "storm_level"] = 1
    df.loc[warn,   "storm_level"] = 2
    df.loc[severe, "storm_level"] = 3
    df.loc[rapid & (df["storm_level"] < 2), "storm_level"] = 2

    df["storm_flag"]            = (df["storm_level"] >= 2).astype(int)
    df["rapid_intensification"] = rapid.astype(int)

    df["storm_category"] = df["storm_level"].map({
        0: "Normal", 1: "Advisory", 2: "Warning", 3: "Severe"
    })

    return df


# ─────────────────────────────────────────────────────────────
# ANOMALY DETECTION
# ─────────────────────────────────────────────────────────────

def detect_anomalies(df: pd.DataFrame,
                     features: list[str] | None = None,
                     contamination: float = 0.05) -> pd.DataFrame:
    """
    Isolation Forest multi-variate anomaly detection.
    Adds 'anomaly_flag' (1 = anomalous) and 'anomaly_score' (higher = weirder).
    """
    if features is None:
        features = ["wave_height", "wind_speed", "pressure",
                    "water_temp", "air_temp", "wave_energy"]

    available = [f for f in features if f in df.columns]
    sub = df[available].dropna()

    if len(sub) < max(30, len(available) * 5):
        df["anomaly_flag"]  = 0
        df["anomaly_score"] = 0.0
        return df

    iso = IsolationForest(
        contamination=contamination,
        random_state=42,
        n_estimators=150,
        n_jobs=-1,
    )
    preds  = iso.fit_predict(sub)
    scores = iso.score_samples(sub)

    df.loc[sub.index, "anomaly_flag"]  = (preds == -1).astype(int)
    df.loc[sub.index, "anomaly_score"] = -scores  # invert: higher = more anomalous
    df["anomaly_flag"]  = df["anomaly_flag"].fillna(0)
    df["anomaly_score"] = df["anomaly_score"].fillna(0.0)
    return df


# ─────────────────────────────────────────────────────────────
# K-MEANS OCEAN STATE CLUSTERING
# ─────────────────────────────────────────────────────────────

CLUSTER_LABELS_MAP = {}   # populated after fitting

def cluster_ocean_states(df: pd.DataFrame, n_clusters: int = 6) -> pd.DataFrame:
    """
    Cluster observations into discrete ocean state archetypes using K-Means.
    Assigns human-readable labels based on cluster centroids.
    """
    features = ["wave_height", "wind_speed", "pressure",
                "wave_energy", "water_temp", "dominant_period"]
    available = [f for f in features if f in df.columns]
    sub = df[available].dropna()

    if len(sub) < n_clusters * 15:
        df["ocean_state"]       = -1
        df["ocean_state_label"] = "Insufficient data"
        return df

    scaler = StandardScaler()
    X      = scaler.fit_transform(sub)

    km     = KMeans(n_clusters=n_clusters, random_state=42, n_init=15)
    labels = km.fit_predict(X)

    df.loc[sub.index, "ocean_state"] = labels.astype(float)

    # Auto-label each cluster from its centroid characteristics
    label_map = {}
    centroids_scaled = km.cluster_centers_
    centroids_raw    = scaler.inverse_transform(centroids_scaled)
    feat_idx = {f: i for i, f in enumerate(available)}

    for c in range(n_clusters):
        cv   = centroids_raw[c]
        wh   = cv[feat_idx["wave_height"]]  if "wave_height"  in feat_idx else 0
        ws   = cv[feat_idx["wind_speed"]]   if "wind_speed"   in feat_idx else 0
        pres = cv[feat_idx["pressure"]]     if "pressure"     in feat_idx else 1013

        if pres < 1000 and ws > 15:
            lbl = "Tropical / Severe"
        elif pres < 1005 and ws > 12:
            lbl = "Stormy"
        elif wh > 4:
            lbl = "Heavy Swell"
        elif wh > 2.5 and ws > 10:
            lbl = "Rough / Active"
        elif wh > 1.5 and ws > 6:
            lbl = "Choppy"
        elif wh < 0.5 and ws < 4:
            lbl = "Glassy Calm"
        elif wh < 1.5 and ws < 7:
            lbl = "Moderate / Calm"
        else:
            lbl = f"Mixed (C{c})"

        label_map[c] = lbl

    CLUSTER_LABELS_MAP.update(label_map)
    df["ocean_state_label"] = df["ocean_state"].map(
        lambda x: label_map.get(int(x), "Unknown") if pd.notna(x) else "Unknown"
    )
    return df


# ─────────────────────────────────────────────────────────────
# PCA DECOMPOSITION
# ─────────────────────────────────────────────────────────────

def run_pca(df: pd.DataFrame,
            n_components: int = 3) -> tuple[pd.DataFrame, PCA | None, list[str]]:
    """
    PCA on core ocean/atmosphere features.
    Returns (enriched_df, pca_object, feature_names_used).
    """
    features = ["wave_height", "wind_speed", "pressure", "water_temp",
                "wave_energy", "dominant_period", "gust", "air_temp"]
    available = [f for f in features if f in df.columns]
    sub = df[available].dropna()

    if len(sub) < 20:
        return df, None, available

    scaler     = StandardScaler()
    X          = scaler.fit_transform(sub)
    n          = min(n_components, len(available))
    pca        = PCA(n_components=n)
    components = pca.fit_transform(X)

    for i in range(n):
        df.loc[sub.index, f"pca_{i+1}"] = components[:, i]

    return df, pca, available


# ─────────────────────────────────────────────────────────────
# SPECTRAL ANALYSIS
# ─────────────────────────────────────────────────────────────

def spectral_analysis(series: pd.Series,
                      fs: float = 1.0) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    """
    Welch power spectral density estimate of a univariate time series.
    fs = sampling frequency in observations/hour (default 1 = hourly data).
    Returns (frequencies, psd) or (None, None) if insufficient data.
    """
    clean = series.dropna()
    if len(clean) < 16:
        return None, None

    nperseg = min(64, len(clean) // 2)
    f, psd  = signal.welch(clean.values, fs=fs, nperseg=nperseg)
    return f, psd


def compute_spectral_summary(df: pd.DataFrame) -> dict:
    """
    Run spectral analysis on wave height, wind speed, and pressure.
    Returns a dict of {variable: (frequencies, psd)}.
    """
    results = {}
    for col in ["wave_height", "wind_speed", "pressure"]:
        if col in df.columns:
            f, psd = spectral_analysis(df[col])
            if f is not None:
                dom_period_hrs = 1 / f[np.argmax(psd)] if f[np.argmax(psd)] > 0 else np.nan
                results[col] = {
                    "frequencies":     f.tolist(),
                    "psd":             psd.tolist(),
                    "dominant_period_hrs": dom_period_hrs,
                    "peak_frequency":  float(f[np.argmax(psd)]),
                }
    return results


# ─────────────────────────────────────────────────────────────
# CORRELATION & STATISTICS
# ─────────────────────────────────────────────────────────────

def compute_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation matrix for core numeric features."""
    features = [
        "wave_height", "dominant_period", "wind_speed", "gust",
        "pressure", "air_temp", "water_temp", "dewpoint",
        "wave_energy", "wave_steepness", "cyclone_score",
        "pressure_anomaly_24h", "air_sea_temp_diff",
    ]
    available = [f for f in features if f in df.columns]
    return df[available].dropna().corr()


def compute_regional_stats(data: pd.DataFrame,
                            stations_df: pd.DataFrame) -> pd.DataFrame:
    """Per-region aggregate statistics."""
    merged = data.merge(
        stations_df[["id", "region"]],
        left_on="station", right_on="id", how="left"
    )
    numeric = merged.select_dtypes(include=np.number)
    numeric["region"] = merged["region"]
    return numeric.groupby("region").agg(["mean", "std", "max", "min"]).round(3)


# ─────────────────────────────────────────────────────────────
# STATION SUMMARY
# ─────────────────────────────────────────────────────────────

def summarize_stations(data: pd.DataFrame,
                        stations_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a per-station summary table with latest conditions,
    storm counts, anomaly flags, and cluster labels.
    """
    rows = []
    info = stations_df.set_index("id")

    for sid, grp in data.groupby("station"):
        grp    = grp.sort_values("datetime")
        latest = grp.iloc[-1]

        meta   = info.loc[sid] if sid in info.index else pd.Series(dtype=object)

        def _g(key, default=np.nan):
            v = latest.get(key, default)
            return v if pd.notna(v) else default

        rows.append({
            "station":           sid,
            "name":              meta.get("name",   sid),
            "lat":               meta.get("lat",    np.nan),
            "lon":               meta.get("lon",    np.nan),
            "region":            meta.get("region", "Other"),
            "owner":             meta.get("owner",  ""),
            # Latest readings
            "wave_height":       _g("wave_height"),
            "wind_speed":        _g("wind_speed"),
            "pressure":          _g("pressure"),
            "water_temp":        _g("water_temp"),
            "air_temp":          _g("air_temp"),
            "gust":              _g("gust"),
            "wave_energy":       _g("wave_energy"),
            "cyclone_score":     _g("cyclone_score"),
            # Aggregate stats
            "storm_level_max":   grp["storm_level"].max()  if "storm_level"  in grp else 0,
            "storm_count":       grp["storm_flag"].sum()   if "storm_flag"   in grp else 0,
            "anomaly_count":     grp["anomaly_flag"].sum() if "anomaly_flag" in grp else 0,
            "wave_energy_mean":  grp["wave_energy"].mean() if "wave_energy"  in grp else np.nan,
            "obs_count":         len(grp),
            # State label from last observation
            "ocean_state_label": _g("ocean_state_label", "Unknown"),
            "storm_category":    _g("storm_category",    "Normal"),
        })

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────
# STORM EVENT LOG
# ─────────────────────────────────────────────────────────────

def extract_storm_events(data: pd.DataFrame,
                          stations_df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract discrete storm events (contiguous blocks of storm_flag==1)
    with start time, peak intensity, peak wave height, min pressure.
    """
    if "storm_flag" not in data.columns:
        return pd.DataFrame()

    events = []
    info   = stations_df.set_index("id")

    for sid, grp in data.groupby("station"):
        grp = grp.sort_values("datetime").reset_index(drop=True)
        if "storm_flag" not in grp:
            continue

        in_event = False
        start_i  = None
        for i, row in grp.iterrows():
            if row.get("storm_flag", 0) == 1 and not in_event:
                in_event = True
                start_i  = i
            elif row.get("storm_flag", 0) == 0 and in_event:
                segment = grp.loc[start_i:i-1]
                meta    = info.loc[sid] if sid in info.index else pd.Series(dtype=object)
                events.append({
                    "station":       sid,
                    "name":          meta.get("name", sid),
                    "region":        meta.get("region", "Other"),
                    "lat":           meta.get("lat", np.nan),
                    "lon":           meta.get("lon", np.nan),
                    "start":         segment["datetime"].min(),
                    "end":           segment["datetime"].max(),
                    "duration_hrs":  len(segment),
                    "peak_level":    segment["storm_level"].max() if "storm_level" in segment else 2,
                    "peak_wave_m":   segment["wave_height"].max() if "wave_height" in segment else np.nan,
                    "min_pressure":  segment["pressure"].min()    if "pressure"    in segment else np.nan,
                    "max_wind":      segment["wind_speed"].max()  if "wind_speed"  in segment else np.nan,
                })
                in_event = False
                start_i  = None

        if in_event and start_i is not None:
            segment = grp.loc[start_i:]
            meta    = info.loc[sid] if sid in info.index else pd.Series(dtype=object)
            events.append({
                "station":       sid,
                "name":          meta.get("name", sid),
                "region":        meta.get("region", "Other"),
                "lat":           meta.get("lat", np.nan),
                "lon":           meta.get("lon", np.nan),
                "start":         segment["datetime"].min(),
                "end":           segment["datetime"].max(),
                "duration_hrs":  len(segment),
                "peak_level":    segment["storm_level"].max() if "storm_level" in segment else 2,
                "peak_wave_m":   segment["wave_height"].max() if "wave_height" in segment else np.nan,
                "min_pressure":  segment["pressure"].min()    if "pressure"    in segment else np.nan,
                "max_wind":      segment["wind_speed"].max()  if "wind_speed"  in segment else np.nan,
            })

    return pd.DataFrame(events).sort_values("start", ascending=False) \
           if events else pd.DataFrame()


# ─────────────────────────────────────────────────────────────
# MASTER PIPELINE
# ─────────────────────────────────────────────────────────────

def run_full_pipeline(max_stations: int = 200,
                      max_workers: int  = 25,
                      use_cache: bool   = True,
                      ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Execute the complete NDBC analysis pipeline end-to-end.

    Parameters
    ----------
    max_stations : int
        Maximum number of active met stations to pull.
    max_workers : int
        Parallel HTTP workers for bulk fetching.
    use_cache : bool
        Use cached realtime CSV if fresh (< 30 min old).

    Returns
    -------
    data         : full observation DataFrame with all engineered features
    stations_df  : station inventory
    summary_df   : per-station summary
    events_df    : storm event log
    """
    bar = "=" * 62
    print(f"\n{bar}")
    print("  NDBC Ocean Intelligence Engine  —  Full Pipeline")
    print(bar)

    # ── 1. Station inventory ──────────────────────────────────
    print("\n[1/7] Station inventory ...")
    stations = fetch_all_stations()
    print(f"      {len(stations)} active stations  |  "
          f"{stations['met'].sum()} met  |  "
          f"{stations['region'].value_counts().to_dict()}")

    # ── 2. Real-time data ─────────────────────────────────────
    cache_rt = _cache_path("realtime_data.csv")
    print(f"\n[2/7] Real-time data (max {max_stations} stations) ...")

    if use_cache and _cache_fresh(cache_rt, 1800):
        print("      Using cached data (< 30 min old)")
        data = pd.read_csv(cache_rt, parse_dates=["datetime"])
    else:
        data = load_all_realtime(stations, max_stations, max_workers)
        if data.empty:
            print("      ERROR: No data retrieved")
            return pd.DataFrame(), stations, pd.DataFrame(), pd.DataFrame()
        data.to_csv(cache_rt, index=False)

    print(f"      {len(data):,} obs  |  "
          f"{data['station'].nunique()} stations")

    # ── 3. Feature engineering ────────────────────────────────
    print("\n[3/7] Feature engineering ...")
    data = (data
            .groupby("station", group_keys=False)
            .apply(engineer_features))
    print(f"      {len(data.columns)} columns")

    # ── 4. Storm detection ────────────────────────────────────
    print("\n[4/7] Storm detection ...")
    data = (data
            .groupby("station", group_keys=False)
            .apply(detect_storms))
    n_storm = int(data["storm_flag"].sum())
    n_severe= int((data["storm_level"] == 3).sum())
    print(f"      {n_storm:,} storm obs  |  {n_severe:,} severe obs")

    # ── 5. Anomaly detection ──────────────────────────────────
    print("\n[5/7] Anomaly detection (Isolation Forest) ...")
    data = detect_anomalies(data)
    n_anom = int(data["anomaly_flag"].sum())
    print(f"      {n_anom:,} anomalous observations flagged")

    # ── 6. Clustering + PCA ───────────────────────────────────
    print("\n[6/7] K-Means clustering + PCA ...")
    data = cluster_ocean_states(data)
    data, pca_obj, pca_feats = run_pca(data)
    dist = data["ocean_state_label"].value_counts().to_dict()
    print(f"      Cluster distribution: {dist}")

    # ── 7. Summaries ──────────────────────────────────────────
    print("\n[7/7] Summaries ...")
    summary = summarize_stations(data, stations)
    events  = extract_storm_events(data, stations)
    print(f"      {len(summary)} station summaries  |  {len(events)} storm events")

    # Persist
    summary.to_csv(_cache_path("station_summary.csv"), index=False)
    events.to_csv(_cache_path("storm_events.csv"), index=False)

    print(f"\n{bar}")
    print("  Pipeline complete.")
    print(f"{bar}\n")

    return data, stations, summary, events


# ─────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    data, stations, summary, events = run_full_pipeline(max_stations=200)

    print("\nTop 10 stations by storm activity:")
    print(summary.nlargest(10, "storm_count")[
        ["station", "name", "region", "storm_count", "wave_height", "wind_speed"]
    ].to_string(index=False))

    if not events.empty:
        print("\nMost recent storm events:")
        print(events.head(10)[
            ["station", "name", "region", "start", "duration_hrs",
             "peak_wave_m", "max_wind", "min_pressure"]
        ].to_string(index=False))
