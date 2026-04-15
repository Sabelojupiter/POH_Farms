"""
NDBC Ocean Intelligence Dashboard
===================================
Interactive Plotly Dash web application providing a deep, beautiful
visualization of all NOAA NDBC buoy data.

Tabs:
  1. Live Ocean Map       — global station map colored by condition
  2. Storm Tracker        — storm events timeline + severity heatmap
  3. Wave Analysis        — wave height trends, spectral heatmap, energy dist
  4. Wind & Atmosphere    — wind rose, pressure anomaly, temp cross-sections
  5. Ocean State Clusters — PCA scatter, cluster profiles, regional breakdown
  6. Anomaly Detector     — anomaly score map, distribution, timeline
  7. Station Deep Dive    — full single-station exploration
  8. Correlations         — heatmap + cross-scatter of all features

Run:
  python dashboard.py
  → http://localhost:8050
"""

# ─────────────────────────────────────────────────────────────
# IMPORTS
# ─────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
from datetime import datetime

import plotly.express       as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import dash
from dash import dcc, html, Input, Output, State, callback_context
import dash_bootstrap_components as dbc

from ndbc_engine_fixed import (
    run_full_pipeline,
    compute_correlation_matrix,
    compute_spectral_summary,
    spectral_analysis,
    fetch_historical_range,
)

# ─────────────────────────────────────────────────────────────
# THEME & PALETTE
# ─────────────────────────────────────────────────────────────
DARK_BG      = "#0d1117"
CARD_BG      = "#161b22"
BORDER_COLOR = "#30363d"
TEXT_PRIMARY = "#e6edf3"
TEXT_MUTED   = "#8b949e"
ACCENT_BLUE  = "#58a6ff"
ACCENT_TEAL  = "#3fb950"
ACCENT_WARN  = "#d29922"
ACCENT_DANGER= "#f85149"
ACCENT_PURPLE= "#bc8cff"

PLOTLY_TEMPLATE = dict(
    layout=dict(
        paper_bgcolor=DARK_BG,
        plot_bgcolor="#0d1117",
        font=dict(color=TEXT_PRIMARY, family="'JetBrains Mono', 'Fira Code', monospace"),
        colorway=[ACCENT_BLUE, ACCENT_TEAL, ACCENT_WARN, ACCENT_DANGER,
                  ACCENT_PURPLE, "#79c0ff", "#56d364", "#ffa657"],
        title=dict(font=dict(color=TEXT_PRIMARY, size=15)),
        xaxis=dict(gridcolor=BORDER_COLOR, zerolinecolor=BORDER_COLOR,
                   tickcolor=TEXT_MUTED, linecolor=BORDER_COLOR),
        yaxis=dict(gridcolor=BORDER_COLOR, zerolinecolor=BORDER_COLOR,
                   tickcolor=TEXT_MUTED, linecolor=BORDER_COLOR),
        legend=dict(bgcolor=CARD_BG, bordercolor=BORDER_COLOR, borderwidth=1,
                    font=dict(color=TEXT_MUTED)),
        margin=dict(l=50, r=20, t=50, b=40),
    )
)

STORM_COLORS = {
    "Normal":   ACCENT_TEAL,
    "Advisory": ACCENT_WARN,
    "Warning":  "#ff7b00",
    "Severe":   ACCENT_DANGER,
}

WAVE_COLORSCALE  = "Turbo"
STORM_COLORSCALE = [[0, ACCENT_TEAL], [0.33, ACCENT_WARN],
                    [0.66, "#ff7b00"],  [1, ACCENT_DANGER]]

# ─────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────
def _load_app_data():
    print("Running NDBC pipeline — this may take 1–2 minutes on first run...")
    return run_full_pipeline(max_stations=200, use_cache=True)

DATA, STATIONS, SUMMARY, EVENTS = _load_app_data()

# Convenience subsets
STORM_DATA   = DATA[DATA.get("storm_flag", pd.Series(0, index=DATA.index)) == 1] \
               if "storm_flag" in DATA.columns else pd.DataFrame()
ANOMALY_DATA = DATA[DATA.get("anomaly_flag", pd.Series(0, index=DATA.index)) == 1] \
               if "anomaly_flag" in DATA.columns else pd.DataFrame()

ALL_STATIONS = sorted(SUMMARY["station"].tolist())
ALL_REGIONS  = sorted(SUMMARY["region"].dropna().unique().tolist())

LAST_UPDATED = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")

# ─────────────────────────────────────────────────────────────
# HELPER — apply theme to a figure
# ─────────────────────────────────────────────────────────────

def _theme(fig: go.Figure, title: str = "") -> go.Figure:
    fig.update_layout(
        **PLOTLY_TEMPLATE["layout"],
        title_text=title,
    )
    return fig


def _card(children, style: dict | None = None):
    base = {
        "backgroundColor": CARD_BG,
        "border":          f"1px solid {BORDER_COLOR}",
        "borderRadius":    "8px",
        "padding":         "16px",
        "marginBottom":    "16px",
    }
    if style:
        base.update(style)
    return html.Div(children, style=base)


def _metric(label: str, value, unit: str = "", color: str = TEXT_PRIMARY):
    return html.Div([
        html.Div(label, style={"color": TEXT_MUTED, "fontSize": "11px",
                               "textTransform": "uppercase", "letterSpacing": "0.08em"}),
        html.Div([
            html.Span(f"{value}", style={"color": color, "fontSize": "26px",
                                          "fontWeight": "700"}),
            html.Span(f" {unit}", style={"color": TEXT_MUTED, "fontSize": "13px"}),
        ]),
    ], style={"textAlign": "center", "padding": "10px"})


# ─────────────────────────────────────────────────────────────
# FIGURE BUILDERS
# ─────────────────────────────────────────────────────────────

def build_station_map(color_by: str = "wave_height",
                      region_filter: list | None = None) -> go.Figure:
    df = SUMMARY.copy()
    if region_filter:
        df = df[df["region"].isin(region_filter)]
    df = df.dropna(subset=["lat", "lon"])

    col_cfg = {
        "wave_height":   ("Wave Height (m)",  WAVE_COLORSCALE,  0,  6),
        "wind_speed":    ("Wind Speed (m/s)", "Plasma",          0, 25),
        "pressure":      ("Pressure (hPa)",   "RdBu",          990, 1030),
        "cyclone_score": ("Cyclone Score",    STORM_COLORSCALE,  0,  2),
        "storm_level_max": ("Max Storm Level","Reds",            0,  3),
    }
    label, cs, cmin, cmax = col_cfg.get(color_by, ("Value", WAVE_COLORSCALE, None, None))

    text = [
        f"<b>{r['name']}</b><br>"
        f"Station: {r['station']}<br>"
        f"Region: {r['region']}<br>"
        f"Wave: {r['wave_height']:.1f} m<br>"
        f"Wind: {r['wind_speed']:.1f} m/s<br>"
        f"Pressure: {r['pressure']:.0f} hPa<br>"
        f"Water Temp: {r['water_temp']:.1f} °C<br>"
        f"State: {r['ocean_state_label']}<br>"
        f"Storm Level: {r['storm_category']}"
        for _, r in df.iterrows()
    ]

    fig = go.Figure(go.Scattergeo(
        lat=df["lat"],
        lon=df["lon"],
        mode="markers",
        marker=dict(
            size=8,
            color=df[color_by] if color_by in df.columns else ACCENT_BLUE,
            colorscale=cs,
            cmin=cmin, cmax=cmax,
            colorbar=dict(
                title=dict(text=label, font=dict(color=TEXT_MUTED, size=11)),
                tickfont=dict(color=TEXT_MUTED),
                bgcolor=CARD_BG,
                bordercolor=BORDER_COLOR,
            ),
            line=dict(width=0.5, color=DARK_BG),
            opacity=0.85,
        ),
        text=text,
        hoverinfo="text",
    ))

    base_layout = {k: v for k, v in PLOTLY_TEMPLATE["layout"].items() if k != "margin"}
    fig.update_layout(
        **base_layout,
        title_text=f"NDBC Active Buoy Network  ·  {label}",
        geo=dict(
            bgcolor=DARK_BG,
            landcolor="#1c2128",
            oceancolor="#0d1117",
            lakecolor="#0d1117",
            countrycolor=BORDER_COLOR,
            coastlinecolor="#444c56",
            showocean=True,
            showland=True,
            showlakes=True,
            showcoastlines=True,
            showcountries=True,
            framecolor=BORDER_COLOR,
            projection_type="natural earth",
        ),
        margin=dict(l=0, r=0, t=50, b=0),
    )
    return fig


def build_wave_timeseries(station_ids: list | None = None,
                           top_n: int = 8) -> go.Figure:
    df = DATA.copy()
    if "wave_height" not in df.columns:
        return go.Figure()

    if station_ids:
        df = df[df["station"].isin(station_ids)]
    else:
        # Pick stations with most wave data
        top = (df.groupby("station")["wave_height"]
               .count().nlargest(top_n).index.tolist())
        df = df[df["station"].isin(top)]

    df = df.dropna(subset=["datetime", "wave_height"])

    fig = go.Figure()
    for sid, grp in df.groupby("station"):
        grp = grp.sort_values("datetime")
        name = SUMMARY[SUMMARY["station"] == sid]["name"].values
        label = name[0] if len(name) else sid
        fig.add_trace(go.Scatter(
            x=grp["datetime"], y=grp["wave_height"],
            mode="lines", name=label,
            line=dict(width=1.5),
            hovertemplate=f"<b>{label}</b><br>%{{x}}<br>Wave: %{{y:.2f}} m<extra></extra>",
        ))

    # Shade storm periods
    if "storm_flag" in df.columns:
        storm_rows = df[df["storm_flag"] == 1]
        for _, row in storm_rows.iterrows():
            fig.add_vrect(
                x0=row["datetime"], x1=row["datetime"],
                fillcolor=ACCENT_DANGER, opacity=0.06, line_width=0,
            )

    return _theme(fig, "Wave Height Time Series")


def build_spectral_heatmap(station_id: str) -> go.Figure:
    grp = DATA[DATA["station"] == station_id].sort_values("datetime")
    if "wave_height" not in grp.columns or len(grp) < 24:
        return go.Figure()

    # Rolling window spectrogram
    window = 48
    step   = 6
    times, freqs_all, psds_all = [], None, []

    series = grp.set_index("datetime")["wave_height"].dropna()
    idx_list = list(range(0, len(series) - window, step))

    for i in idx_list:
        segment = series.iloc[i : i + window]
        f, psd  = spectral_analysis(segment)
        if f is not None:
            times.append(series.index[i + window // 2])
            freqs_all = f
            psds_all.append(psd)

    if not psds_all:
        return go.Figure()

    Z = np.array(psds_all).T  # shape: (freqs, times)

    fig = go.Figure(go.Heatmap(
        x=times,
        y=[f"{v:.3f}" for v in freqs_all],
        z=np.log1p(Z),
        colorscale=WAVE_COLORSCALE,
        colorbar=dict(
            title=dict(text="log(PSD)", font=dict(color=TEXT_MUTED, size=11)),
            tickfont=dict(color=TEXT_MUTED),
        ),
        hovertemplate="Time: %{x}<br>Freq: %{y} Hz<br>log(PSD): %{z:.2f}<extra></extra>",
    ))
    return _theme(fig, f"Spectral Energy Heatmap — {station_id}")


def build_wind_rose(station_ids: list | None = None) -> go.Figure:
    df = DATA.copy()
    if station_ids:
        df = df[df["station"].isin(station_ids)]

    if "wind_dir" not in df.columns or "wind_speed" not in df.columns:
        return go.Figure()

    df = df.dropna(subset=["wind_dir", "wind_speed"])
    bins   = np.arange(0, 361, 22.5)
    labels = [f"{int(b)}°" for b in bins[:-1]]
    df["dir_bin"]   = pd.cut(df["wind_dir"], bins=bins, labels=labels, include_lowest=True)
    df["speed_bin"] = pd.cut(df["wind_speed"],
                             bins=[0, 5, 10, 15, 20, 100],
                             labels=["0–5", "5–10", "10–15", "15–20", "20+"])

    grouped = df.groupby(["dir_bin", "speed_bin"], observed=True).size().reset_index(name="count")

    fig = go.Figure()
    speed_colors = [ACCENT_TEAL, ACCENT_BLUE, ACCENT_WARN, "#ff7b00", ACCENT_DANGER]
    for i, spd in enumerate(["0–5", "5–10", "10–15", "15–20", "20+"]):
        sub = grouped[grouped["speed_bin"] == spd]
        fig.add_trace(go.Barpolar(
            r=sub["count"],
            theta=sub["dir_bin"].astype(str),
            name=f"{spd} m/s",
            marker_color=speed_colors[i],
            opacity=0.85,
            hovertemplate="Dir: %{theta}<br>Count: %{r}<extra></extra>",
        ))

    fig.update_layout(
        **PLOTLY_TEMPLATE["layout"],
        title_text="Wind Rose  ·  Direction & Speed Distribution",
        polar=dict(
            bgcolor=CARD_BG,
            radialaxis=dict(tickcolor=TEXT_MUTED, gridcolor=BORDER_COLOR,
                            linecolor=BORDER_COLOR),
            angularaxis=dict(tickcolor=TEXT_MUTED, gridcolor=BORDER_COLOR,
                             linecolor=BORDER_COLOR),
        ),
    )
    return fig


def build_pressure_anomaly(station_ids: list | None = None) -> go.Figure:
    df = DATA.copy()
    if station_ids:
        df = df[df["station"].isin(station_ids)]
    if "pressure_anomaly_24h" not in df.columns:
        return go.Figure()

    df = df.dropna(subset=["datetime", "pressure_anomaly_24h"])

    fig = go.Figure()
    palette = [ACCENT_BLUE, ACCENT_TEAL, ACCENT_WARN, ACCENT_PURPLE,
               ACCENT_DANGER, "#79c0ff", "#56d364"]

    for i, (sid, grp) in enumerate(df.groupby("station")):
        grp  = grp.sort_values("datetime")
        name_val = SUMMARY[SUMMARY["station"] == sid]["name"].values
        label = name_val[0] if len(name_val) else sid
        color = palette[i % len(palette)]
        fig.add_trace(go.Scatter(
            x=grp["datetime"], y=grp["pressure_anomaly_24h"],
            mode="lines", name=label,
            line=dict(color=color, width=1.2),
            opacity=0.8,
        ))

    fig.add_hline(y=-5,  line_dash="dot", line_color=ACCENT_WARN,
                  annotation_text="Warning threshold (−5 hPa)", annotation_font_color=ACCENT_WARN)
    fig.add_hline(y=-10, line_dash="dot", line_color=ACCENT_DANGER,
                  annotation_text="Severe threshold (−10 hPa)", annotation_font_color=ACCENT_DANGER)
    fig.add_hline(y=0,   line_dash="solid", line_color=BORDER_COLOR, line_width=0.5)

    return _theme(fig, "24-Hour Pressure Anomaly")


def build_cluster_scatter(x_axis: str = "pca_1",
                           y_axis: str = "pca_2") -> go.Figure:
    df = DATA.copy()
    if x_axis not in df.columns or y_axis not in df.columns:
        return go.Figure()

    df = df.dropna(subset=[x_axis, y_axis, "ocean_state_label"])
    sample = df.sample(min(5000, len(df)), random_state=42)

    fig = px.scatter(
        sample, x=x_axis, y=y_axis,
        color="ocean_state_label",
        hover_data=["station", "wave_height", "wind_speed", "pressure"],
        opacity=0.55,
        title="Ocean State Clusters",
        template="plotly_dark",
    )
    fig.update_traces(marker_size=4)
    return _theme(fig, f"Ocean State Clusters  ·  {x_axis} vs {y_axis}")


def build_cluster_profiles() -> go.Figure:
    df = DATA.copy()
    if "ocean_state_label" not in df.columns:
        return go.Figure()

    features = ["wave_height", "wind_speed", "pressure",
                "water_temp", "wave_energy", "cyclone_score"]
    available = [f for f in features if f in df.columns]

    agg = df.groupby("ocean_state_label")[available].mean().reset_index()

    # Radar / parallel coords
    fig = px.parallel_coordinates(
        agg.dropna(),
        color_continuous_scale=px.colors.sequential.Turbo,
        title="Ocean State Cluster Profiles",
    )
    return _theme(fig, "Ocean State Cluster Profiles")


def build_anomaly_scatter() -> go.Figure:
    df = SUMMARY.copy().dropna(subset=["lat", "lon"])
    if "anomaly_count" not in df.columns:
        return go.Figure()

    fig = go.Figure(go.Scattergeo(
        lat=df["lat"], lon=df["lon"],
        mode="markers",
        marker=dict(
            size=df["anomaly_count"].clip(lower=1) * 2 + 4,
            color=df["anomaly_count"],
            colorscale="Reds",
            colorbar=dict(title=dict(text="Anomalies", font=dict(color=TEXT_MUTED, size=11)),
                          tickfont=dict(color=TEXT_MUTED)),
            opacity=0.8,
            line=dict(width=0.5, color=DARK_BG),
        ),
        text=[f"<b>{r['name']}</b><br>Anomalies: {int(r['anomaly_count'])}<br>"
              f"Region: {r['region']}"
              for _, r in df.iterrows()],
        hoverinfo="text",
    ))
    base_layout = {k: v for k, v in PLOTLY_TEMPLATE["layout"].items() if k != "margin"}
    fig.update_layout(
        **base_layout,
        title_text="Anomaly Concentration by Station",
        geo=dict(
            bgcolor=DARK_BG, landcolor="#1c2128",
            oceancolor="#0d1117", coastlinecolor="#444c56",
            showocean=True, showland=True, showcoastlines=True,
            projection_type="natural earth",
        ),
        margin=dict(l=0, r=0, t=50, b=0),
    )
    return fig


def build_anomaly_timeline(station_id: str | None = None) -> go.Figure:
    df = DATA.copy()
    if station_id:
        df = df[df["station"] == station_id]
    if "anomaly_score" not in df.columns:
        return go.Figure()
    df = df.dropna(subset=["datetime", "anomaly_score"])

    fig = go.Figure()
    norm = df[df.get("anomaly_flag", pd.Series(0, index=df.index)) == 0]
    anom = df[df.get("anomaly_flag", pd.Series(0, index=df.index)) == 1]

    fig.add_trace(go.Scatter(
        x=norm["datetime"], y=norm["anomaly_score"],
        mode="markers", name="Normal",
        marker=dict(color=ACCENT_TEAL, size=3, opacity=0.4),
    ))
    fig.add_trace(go.Scatter(
        x=anom["datetime"], y=anom["anomaly_score"],
        mode="markers", name="Anomaly",
        marker=dict(color=ACCENT_DANGER, size=6, opacity=0.8, symbol="x"),
    ))
    return _theme(fig, "Anomaly Score Over Time")


def build_storm_timeline() -> go.Figure:
    if EVENTS.empty:
        return go.Figure()

    df = EVENTS.copy()
    df["peak_label"] = df["peak_level"].map(
        {0: "Normal", 1: "Advisory", 2: "Warning", 3: "Severe"}
    ).fillna("Warning")

    fig = px.timeline(
        df.head(60),
        x_start="start", x_end="end",
        y="name",
        color="peak_label",
        color_discrete_map=STORM_COLORS,
        hover_data=["region", "peak_wave_m", "max_wind", "min_pressure", "duration_hrs"],
        title="Recent Storm Events",
    )
    fig.update_yaxes(autorange="reversed")
    return _theme(fig, "Recent Storm Events  ·  Gantt View")


def build_storm_heatmap() -> go.Figure:
    df = DATA.copy()
    if "storm_flag" not in df.columns or "datetime" not in df.columns:
        return go.Figure()

    df = df[df["storm_flag"] == 1].copy()
    if df.empty:
        return go.Figure()

    df["hour"]     = pd.to_datetime(df["datetime"]).dt.hour
    df["day_name"] = pd.to_datetime(df["datetime"]).dt.day_name()

    pivot = df.groupby(["day_name", "hour"]).size().reset_index(name="count")
    pivot = pivot.pivot(index="day_name", columns="hour", values="count").fillna(0)

    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    pivot     = pivot.reindex([d for d in day_order if d in pivot.index])

    fig = go.Figure(go.Heatmap(
        z=pivot.values,
        x=pivot.columns,
        y=pivot.index,
        colorscale="Reds",
        colorbar=dict(title=dict(text="Storm Obs", font=dict(color=TEXT_MUTED)),
                      tickfont=dict(color=TEXT_MUTED)),
        hovertemplate="Day: %{y}<br>Hour: %{x}:00<br>Events: %{z}<extra></extra>",
    ))
    return _theme(fig, "Storm Activity by Day & Hour")


def build_correlation_heatmap() -> go.Figure:
    corr = compute_correlation_matrix(DATA)
    if corr.empty:
        return go.Figure()

    fig = go.Figure(go.Heatmap(
        z=corr.values,
        x=corr.columns.tolist(),
        y=corr.index.tolist(),
        colorscale="RdBu",
        zmid=0, zmin=-1, zmax=1,
        text=corr.round(2).values,
        texttemplate="%{text}",
        textfont=dict(size=9),
        colorbar=dict(title=dict(text="Pearson r", font=dict(color=TEXT_MUTED)),
                      tickfont=dict(color=TEXT_MUTED)),
        hovertemplate="%{y} × %{x}<br>r = %{z:.3f}<extra></extra>",
    ))
    return _theme(fig, "Feature Correlation Matrix")


def build_wave_energy_dist(region_filter: list | None = None) -> go.Figure:
    df = SUMMARY.copy()
    if region_filter:
        df = df[df["region"].isin(region_filter)]
    if "wave_energy_mean" not in df.columns:
        return go.Figure()

    fig = px.box(
        df.dropna(subset=["wave_energy_mean", "region"]),
        x="region", y="wave_energy_mean",
        color="region", points="all",
        title="Wave Energy Distribution by Region",
    )
    fig.update_layout(**PLOTLY_TEMPLATE["layout"])
    return fig


def build_station_detail(station_id: str) -> go.Figure:
    grp = DATA[DATA["station"] == station_id].copy().sort_values("datetime")
    if grp.empty:
        return go.Figure()

    cols = [c for c in ["wave_height", "wind_speed", "pressure",
                         "water_temp", "air_temp"] if c in grp.columns]
    if not cols:
        return go.Figure()

    fig = make_subplots(
        rows=len(cols), cols=1,
        shared_xaxes=True,
        subplot_titles=[c.replace("_", " ").title() for c in cols],
        vertical_spacing=0.04,
    )

    colors = [ACCENT_BLUE, ACCENT_TEAL, ACCENT_WARN, ACCENT_PURPLE, ACCENT_DANGER]
    units  = {
        "wave_height": "m",  "wind_speed": "m/s",
        "pressure":  "hPa", "water_temp": "°C", "air_temp": "°C",
    }

    for i, col in enumerate(cols):
        sub = grp.dropna(subset=["datetime", col])
        fig.add_trace(
            go.Scatter(
                x=sub["datetime"], y=sub[col],
                mode="lines", name=col.replace("_", " ").title(),
                line=dict(color=colors[i % len(colors)], width=1.5),
                hovertemplate=f"%{{x}}<br>{col}: %{{y:.2f}} {units.get(col,'')}<extra></extra>",
            ),
            row=i + 1, col=1,
        )

        # Storm shading
        if "storm_flag" in grp.columns:
            storm_periods = grp[grp["storm_flag"] == 1]["datetime"]
            for t in storm_periods:
                fig.add_vrect(x0=t, x1=t, fillcolor=ACCENT_DANGER,
                              opacity=0.05, line_width=0, row=i+1, col=1)

    name_val = SUMMARY[SUMMARY["station"] == station_id]["name"].values
    title = f"Station Deep Dive  ·  {name_val[0] if len(name_val) else station_id}"

    fig.update_layout(
        **PLOTLY_TEMPLATE["layout"],
        title_text=title,
        height=200 * len(cols) + 80,
        showlegend=False,
    )
    for i in range(1, len(cols) + 1):
        fig.update_xaxes(gridcolor=BORDER_COLOR, linecolor=BORDER_COLOR, row=i, col=1)
        fig.update_yaxes(gridcolor=BORDER_COLOR, linecolor=BORDER_COLOR, row=i, col=1)
    return fig


def build_regional_comparison() -> go.Figure:
    df = SUMMARY.copy().dropna(subset=["region"])
    metrics = ["wave_height", "wind_speed", "pressure", "water_temp"]
    available = [m for m in metrics if m in df.columns]
    if not available:
        return go.Figure()

    fig = px.box(
        df.melt(id_vars=["region"], value_vars=available,
                var_name="metric", value_name="value"),
        x="region", y="value",
        color="metric",
        facet_col="metric",
        title="Regional Parameter Comparison",
        template="plotly_dark",
    )
    fig.update_layout(**PLOTLY_TEMPLATE["layout"])
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    return fig


# ─────────────────────────────────────────────────────────────
# SUMMARY STATS
# ─────────────────────────────────────────────────────────────
def _safe_mean(col):
    try:
        return f"{SUMMARY[col].mean():.1f}" if col in SUMMARY else "—"
    except Exception:
        return "—"

def _safe_max(col):
    try:
        return f"{SUMMARY[col].max():.1f}" if col in SUMMARY else "—"
    except Exception:
        return "—"

def _safe_sum(col):
    try:
        return f"{int(SUMMARY[col].sum())}" if col in SUMMARY else "—"
    except Exception:
        return "—"

# ─────────────────────────────────────────────────────────────
# LAYOUT HELPERS
# ─────────────────────────────────────────────────────────────

def _tab_style():
    return {
        "backgroundColor": CARD_BG,
        "color": TEXT_MUTED,
        "border": f"1px solid {BORDER_COLOR}",
        "borderRadius": "6px 6px 0 0",
        "padding": "10px 18px",
        "fontFamily": "'JetBrains Mono', monospace",
        "fontSize": "12px",
    }

def _tab_selected_style():
    return {**_tab_style(), "backgroundColor": DARK_BG,
            "color": ACCENT_BLUE, "borderBottom": f"2px solid {ACCENT_BLUE}"}


# ─────────────────────────────────────────────────────────────
# DASH APP
# ─────────────────────────────────────────────────────────────
app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.CYBORG,
                           "https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;700&display=swap"],
    title="NDBC Ocean Intelligence",
    suppress_callback_exceptions=True,
)
server = app.server

# ─────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────
header = html.Div([
    html.Div([
        html.Div("◈", style={"color": ACCENT_BLUE, "fontSize": "28px", "marginRight": "12px"}),
        html.Div([
            html.H1("NDBC Ocean Intelligence",
                    style={"color": TEXT_PRIMARY, "fontSize": "20px",
                           "margin": 0, "fontWeight": 700,
                           "fontFamily": "'JetBrains Mono', monospace"}),
            html.Div(f"NOAA National Data Buoy Center  ·  {SUMMARY.shape[0]} stations  ·  Updated {LAST_UPDATED}",
                     style={"color": TEXT_MUTED, "fontSize": "11px",
                            "fontFamily": "'JetBrains Mono', monospace"}),
        ]),
    ], style={"display": "flex", "alignItems": "center"}),

    # KPI bar
    html.Div([
        _metric("Stations",     SUMMARY.shape[0],        "",    ACCENT_BLUE),
        _metric("Avg Wave",     _safe_mean("wave_height"), "m",  ACCENT_TEAL),
        _metric("Max Wave",     _safe_max("wave_height"),  "m",  ACCENT_WARN),
        _metric("Storm Events", _safe_sum("storm_count"),  "",   ACCENT_DANGER),
        _metric("Anomalies",    _safe_sum("anomaly_count"),"",   ACCENT_PURPLE),
        _metric("Avg Pressure", _safe_mean("pressure"),   "hPa", TEXT_PRIMARY),
        _metric("Avg Wind",     _safe_mean("wind_speed"),  "m/s",ACCENT_TEAL),
    ], style={"display": "flex", "gap": "20px", "flexWrap": "wrap"}),
], style={
    "display":         "flex",
    "justifyContent":  "space-between",
    "alignItems":      "center",
    "padding":         "16px 24px",
    "backgroundColor": CARD_BG,
    "borderBottom":    f"1px solid {BORDER_COLOR}",
    "flexWrap":        "wrap",
    "gap":             "12px",
})

# ─────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────
tabs = dcc.Tabs(id="main-tabs", value="map", children=[
    dcc.Tab(label="🌊  Live Map",        value="map",       style=_tab_style(), selected_style=_tab_selected_style()),
    dcc.Tab(label="⛈  Storm Tracker",   value="storm",     style=_tab_style(), selected_style=_tab_selected_style()),
    dcc.Tab(label="📈  Wave Analysis",   value="wave",      style=_tab_style(), selected_style=_tab_selected_style()),
    dcc.Tab(label="💨  Wind & Pressure", value="wind",      style=_tab_style(), selected_style=_tab_selected_style()),
    dcc.Tab(label="🔵  Ocean States",    value="cluster",   style=_tab_style(), selected_style=_tab_selected_style()),
    dcc.Tab(label="⚠  Anomalies",       value="anomaly",   style=_tab_style(), selected_style=_tab_selected_style()),
    dcc.Tab(label="🔬  Station Dive",    value="station",   style=_tab_style(), selected_style=_tab_selected_style()),
    dcc.Tab(label="🔗  Correlations",    value="corr",      style=_tab_style(), selected_style=_tab_selected_style()),
], style={"backgroundColor": CARD_BG, "borderBottom": f"1px solid {BORDER_COLOR}",
          "padding": "0 24px"})

# ─────────────────────────────────────────────────────────────
# APP LAYOUT
# ─────────────────────────────────────────────────────────────
app.layout = html.Div([
    header,
    tabs,
    html.Div(id="tab-content", style={"padding": "20px 24px",
                                       "backgroundColor": DARK_BG, "minHeight": "85vh"}),
], style={"backgroundColor": DARK_BG, "minHeight": "100vh",
          "fontFamily": "'JetBrains Mono', monospace"})


# ─────────────────────────────────────────────────────────────
# TAB CONTENT LAYOUTS
# ─────────────────────────────────────────────────────────────

def layout_map():
    return html.Div([
        _card([
            html.Div([
                html.Label("Color by:", style={"color": TEXT_MUTED, "fontSize": "12px",
                                                "marginRight": "8px"}),
                dcc.Dropdown(
                    id="map-color-by",
                    options=[
                        {"label": "Wave Height",    "value": "wave_height"},
                        {"label": "Wind Speed",     "value": "wind_speed"},
                        {"label": "Pressure",       "value": "pressure"},
                        {"label": "Cyclone Score",  "value": "cyclone_score"},
                        {"label": "Storm Level",    "value": "storm_level_max"},
                    ],
                    value="wave_height",
                    clearable=False,
                    style={"width": "200px", "backgroundColor": CARD_BG,
                           "color": TEXT_PRIMARY, "fontSize": "12px"},
                ),
                html.Label("Regions:", style={"color": TEXT_MUTED, "fontSize": "12px",
                                               "marginLeft": "24px", "marginRight": "8px"}),
                dcc.Dropdown(
                    id="map-region-filter",
                    options=[{"label": r, "value": r} for r in ALL_REGIONS],
                    multi=True, placeholder="All regions",
                    style={"width": "400px", "backgroundColor": CARD_BG,
                           "color": TEXT_PRIMARY, "fontSize": "12px"},
                ),
            ], style={"display": "flex", "alignItems": "center", "flexWrap": "wrap", "gap": "8px"}),
        ]),
        _card([dcc.Graph(id="station-map", style={"height": "600px"})]),
        dbc.Row([
            dbc.Col(_card([dcc.Graph(id="wave-energy-dist", style={"height": "320px"})]), width=6),
            dbc.Col(_card([dcc.Graph(id="regional-comparison", figure=build_regional_comparison(),
                                     style={"height": "320px"})]), width=6),
        ]),
    ])


def layout_storm():
    return html.Div([
        dbc.Row([
            dbc.Col(_card([
                html.Div("Active Warnings", style={"color": TEXT_MUTED, "fontSize": "11px",
                                                    "textTransform": "uppercase"}),
                html.Div(str(int(SUMMARY["storm_level_max"].ge(2).sum())) if "storm_level_max" in SUMMARY else "—",
                         style={"color": ACCENT_DANGER, "fontSize": "40px", "fontWeight": 700}),
            ], style={"textAlign": "center"}), width=3),
            dbc.Col(_card([
                html.Div("Severe Events", style={"color": TEXT_MUTED, "fontSize": "11px",
                                                  "textTransform": "uppercase"}),
                html.Div(str(int(SUMMARY["storm_level_max"].ge(3).sum())) if "storm_level_max" in SUMMARY else "—",
                         style={"color": "#ff7b00", "fontSize": "40px", "fontWeight": 700}),
            ], style={"textAlign": "center"}), width=3),
            dbc.Col(_card([
                html.Div("Rapid Intensification Events",
                         style={"color": TEXT_MUTED, "fontSize": "11px", "textTransform": "uppercase"}),
                html.Div(str(int(DATA["rapid_intensification"].sum())) if "rapid_intensification" in DATA.columns else "—",
                         style={"color": ACCENT_WARN, "fontSize": "40px", "fontWeight": 700}),
            ], style={"textAlign": "center"}), width=3),
            dbc.Col(_card([
                html.Div("Regions Affected", style={"color": TEXT_MUTED, "fontSize": "11px",
                                                     "textTransform": "uppercase"}),
                html.Div(str(EVENTS["region"].nunique()) if not EVENTS.empty else "—",
                         style={"color": ACCENT_PURPLE, "fontSize": "40px", "fontWeight": 700}),
            ], style={"textAlign": "center"}), width=3),
        ]),
        _card([dcc.Graph(figure=build_storm_timeline(), style={"height": "400px"})]),
        dbc.Row([
            dbc.Col(_card([dcc.Graph(figure=build_storm_heatmap(), style={"height": "320px"})]), width=6),
            dbc.Col(_card([dcc.Graph(figure=build_pressure_anomaly(), style={"height": "320px"})]), width=6),
        ]),
        _card([
            html.H4("Storm Event Log", style={"color": TEXT_PRIMARY, "fontSize": "13px",
                                               "marginBottom": "12px"}),
            html.Div(
                dash.dash_table.DataTable(
                    data=EVENTS.head(30).to_dict("records") if not EVENTS.empty else [],
                    columns=[{"name": c.replace("_", " ").title(), "id": c}
                             for c in (EVENTS.columns if not EVENTS.empty else [])],
                    style_table={"overflowX": "auto"},
                    style_header={"backgroundColor": CARD_BG, "color": TEXT_MUTED,
                                  "border": f"1px solid {BORDER_COLOR}", "fontSize": "11px"},
                    style_cell={"backgroundColor": DARK_BG, "color": TEXT_PRIMARY,
                                "border": f"1px solid {BORDER_COLOR}", "fontSize": "11px",
                                "fontFamily": "'JetBrains Mono', monospace"},
                    style_data_conditional=[
                        {"if": {"filter_query": '{peak_level} = 3'},
                         "backgroundColor": "#2d1b1b", "color": ACCENT_DANGER},
                        {"if": {"filter_query": '{peak_level} = 2'},
                         "backgroundColor": "#2d2010", "color": ACCENT_WARN},
                    ],
                    page_size=15,
                    sort_action="native",
                    filter_action="native",
                ) if not EVENTS.empty else html.Div("No storm events detected.",
                                                     style={"color": TEXT_MUTED})
            ),
        ]),
    ])


def layout_wave():
    return html.Div([
        _card([
            html.Div([
                html.Label("Stations (leave blank for top 8):",
                           style={"color": TEXT_MUTED, "fontSize": "12px", "marginRight": "8px"}),
                dcc.Dropdown(
                    id="wave-station-filter",
                    options=[{"label": f"{s}", "value": s} for s in ALL_STATIONS],
                    multi=True, placeholder="Top 8 by data density",
                    style={"width": "500px", "backgroundColor": CARD_BG,
                           "color": TEXT_PRIMARY, "fontSize": "12px"},
                ),
            ], style={"display": "flex", "alignItems": "center"}),
        ]),
        _card([dcc.Graph(id="wave-timeseries", style={"height": "400px"})]),
        dbc.Row([
            dbc.Col(_card([
                html.Label("Station for spectral heatmap:",
                           style={"color": TEXT_MUTED, "fontSize": "12px"}),
                dcc.Dropdown(
                    id="spec-station",
                    options=[{"label": s, "value": s} for s in ALL_STATIONS],
                    value=ALL_STATIONS[0] if ALL_STATIONS else None,
                    clearable=False,
                    style={"backgroundColor": CARD_BG, "color": TEXT_PRIMARY,
                           "fontSize": "12px", "marginBottom": "10px"},
                ),
                dcc.Graph(id="spectral-heatmap", style={"height": "320px"}),
            ]), width=8),
            dbc.Col(_card([
                dcc.Graph(id="wave-energy-box", style={"height": "380px"}),
            ]), width=4),
        ]),
    ])


def layout_wind():
    return html.Div([
        _card([
            html.Div([
                html.Label("Filter stations:",
                           style={"color": TEXT_MUTED, "fontSize": "12px", "marginRight": "8px"}),
                dcc.Dropdown(
                    id="wind-station-filter",
                    options=[{"label": s, "value": s} for s in ALL_STATIONS],
                    multi=True, placeholder="All stations",
                    style={"width": "500px", "backgroundColor": CARD_BG,
                           "color": TEXT_PRIMARY, "fontSize": "12px"},
                ),
            ], style={"display": "flex", "alignItems": "center"}),
        ]),
        dbc.Row([
            dbc.Col(_card([dcc.Graph(id="wind-rose", style={"height": "420px"})]), width=5),
            dbc.Col(_card([dcc.Graph(id="pressure-anomaly", style={"height": "420px"})]), width=7),
        ]),
        dbc.Row([
            dbc.Col(_card([
                dcc.Graph(
                    figure=_theme(
                        px.scatter(
                            DATA.dropna(subset=["air_temp", "water_temp"]).sample(min(3000, len(DATA))),
                            x="air_temp", y="water_temp",
                            color="cyclone_score" if "cyclone_score" in DATA.columns else None,
                            color_continuous_scale="Inferno",
                            opacity=0.4,
                            hover_data=["station"],
                        ),
                        "Air vs Water Temperature"
                    ),
                    style={"height": "320px"}
                ),
            ]), width=6),
            dbc.Col(_card([
                dcc.Graph(
                    figure=_theme(
                        px.histogram(
                            DATA.dropna(subset=["wind_speed"]),
                            x="wind_speed", nbins=50,
                            color_discrete_sequence=[ACCENT_BLUE],
                        ),
                        "Wind Speed Distribution"
                    ),
                    style={"height": "320px"}
                ),
            ]), width=6),
        ]),
    ])


def layout_cluster():
    return html.Div([
        dbc.Row([
            dbc.Col(_card([
                html.Div([
                    html.Label("X axis:", style={"color": TEXT_MUTED, "fontSize": "12px"}),
                    dcc.Dropdown(
                        id="cluster-x",
                        options=[{"label": c, "value": c} for c in
                                 ["pca_1", "pca_2", "pca_3", "wave_height", "wind_speed",
                                  "pressure", "wave_energy"]],
                        value="pca_1", clearable=False,
                        style={"backgroundColor": CARD_BG, "color": TEXT_PRIMARY, "fontSize": "12px"},
                    ),
                ]),
                html.Div([
                    html.Label("Y axis:", style={"color": TEXT_MUTED, "fontSize": "12px",
                                                  "marginTop": "8px"}),
                    dcc.Dropdown(
                        id="cluster-y",
                        options=[{"label": c, "value": c} for c in
                                 ["pca_1", "pca_2", "pca_3", "wave_height", "wind_speed",
                                  "pressure", "wave_energy"]],
                        value="pca_2", clearable=False,
                        style={"backgroundColor": CARD_BG, "color": TEXT_PRIMARY, "fontSize": "12px"},
                    ),
                ]),
                dcc.Graph(id="cluster-scatter", style={"height": "450px"}),
            ]), width=7),
            dbc.Col([
                _card([dcc.Graph(figure=build_cluster_profiles(), style={"height": "260px"})]),
                _card([
                    html.H4("Cluster Distribution", style={"color": TEXT_MUTED, "fontSize": "12px",
                                                             "marginBottom": "8px"}),
                    dcc.Graph(
                        figure=_theme(
                            px.pie(
                                DATA["ocean_state_label"].value_counts().reset_index(),
                                names="ocean_state_label", values="count",
                                color_discrete_sequence=px.colors.sequential.Turbo,
                            ),
                            "Ocean State Share"
                        ),
                        style={"height": "220px"},
                    ),
                ]),
            ], width=5),
        ]),
    ])


def layout_anomaly():
    return html.Div([
        _card([dcc.Graph(figure=build_anomaly_scatter(), style={"height": "450px"})]),
        dbc.Row([
            dbc.Col(_card([
                html.Label("Station for timeline (leave blank = all):",
                           style={"color": TEXT_MUTED, "fontSize": "12px"}),
                dcc.Dropdown(
                    id="anomaly-station",
                    options=[{"label": s, "value": s} for s in ALL_STATIONS],
                    value=None, placeholder="All stations",
                    style={"backgroundColor": CARD_BG, "color": TEXT_PRIMARY,
                           "fontSize": "12px", "marginBottom": "10px"},
                ),
                dcc.Graph(id="anomaly-timeline", style={"height": "320px"}),
            ]), width=8),
            dbc.Col(_card([
                dcc.Graph(
                    figure=_theme(
                        px.histogram(
                            DATA.dropna(subset=["anomaly_score"]),
                            x="anomaly_score", nbins=60,
                            color_discrete_sequence=[ACCENT_PURPLE],
                        ),
                        "Anomaly Score Distribution"
                    ),
                    style={"height": "380px"},
                ),
            ]), width=4),
        ]),
    ])


def layout_station():
    return html.Div([
        _card([
            html.Div([
                html.Label("Select station:",
                           style={"color": TEXT_MUTED, "fontSize": "12px", "marginRight": "8px"}),
                dcc.Dropdown(
                    id="dive-station",
                    options=[
                        {"label": f"{s}  —  {SUMMARY[SUMMARY['station']==s]['name'].values[0] if (SUMMARY['station']==s).any() else ''}",
                         "value": s}
                        for s in ALL_STATIONS
                    ],
                    value=ALL_STATIONS[0] if ALL_STATIONS else None,
                    clearable=False,
                    style={"width": "500px", "backgroundColor": CARD_BG,
                           "color": TEXT_PRIMARY, "fontSize": "12px"},
                ),
            ], style={"display": "flex", "alignItems": "center"}),
        ]),
        html.Div(id="dive-stats-row"),
        _card([dcc.Graph(id="station-detail", style={"height": "900px"})]),
        dbc.Row([
            dbc.Col(_card([dcc.Graph(id="dive-spectral-heatmap", style={"height": "320px"})]), width=8),
            dbc.Col(_card([dcc.Graph(id="dive-wind-rose",         style={"height": "320px"})]), width=4),
        ]),
    ])


def layout_correlations():
    return html.Div([
        _card([dcc.Graph(figure=build_correlation_heatmap(), style={"height": "560px"})]),
        dbc.Row([
            dbc.Col(_card([
                html.Label("X axis:", style={"color": TEXT_MUTED, "fontSize": "12px"}),
                dcc.Dropdown(id="scatter-x",
                             options=[{"label": c, "value": c} for c in
                                      ["wave_height", "wind_speed", "pressure", "water_temp",
                                       "air_temp", "wave_energy", "cyclone_score",
                                       "pressure_anomaly_24h"]],
                             value="wind_speed", clearable=False,
                             style={"backgroundColor": CARD_BG, "color": TEXT_PRIMARY,
                                    "fontSize": "12px"}),
                html.Label("Y axis:", style={"color": TEXT_MUTED, "fontSize": "12px",
                                              "marginTop": "8px"}),
                dcc.Dropdown(id="scatter-y",
                             options=[{"label": c, "value": c} for c in
                                      ["wave_height", "wind_speed", "pressure", "water_temp",
                                       "air_temp", "wave_energy", "cyclone_score",
                                       "pressure_anomaly_24h"]],
                             value="wave_height", clearable=False,
                             style={"backgroundColor": CARD_BG, "color": TEXT_PRIMARY,
                                    "fontSize": "12px"}),
                dcc.Graph(id="cross-scatter", style={"height": "380px"}),
            ]), width=6),
            dbc.Col(_card([
                dcc.Graph(
                    figure=_theme(
                        px.scatter_matrix(
                            DATA[["wave_height", "wind_speed", "pressure",
                                  "water_temp", "wave_energy"]].dropna().sample(min(1000, len(DATA))),
                            dimensions=["wave_height", "wind_speed", "pressure",
                                        "water_temp", "wave_energy"],
                            color=DATA.loc[
                                DATA[["wave_height","wind_speed","pressure","water_temp","wave_energy"]]
                                .dropna().sample(min(1000,len(DATA)), random_state=0).index,
                                "ocean_state_label"
                            ] if "ocean_state_label" in DATA.columns else None,
                            opacity=0.4,
                        ),
                        "Scatter Matrix"
                    ),
                    style={"height": "460px"},
                ),
            ]), width=6),
        ]),
    ])


# ─────────────────────────────────────────────────────────────
# CALLBACKS
# ─────────────────────────────────────────────────────────────

@app.callback(Output("tab-content", "children"), Input("main-tabs", "value"))
def render_tab(tab):
    dispatch = {
        "map":     layout_map,
        "storm":   layout_storm,
        "wave":    layout_wave,
        "wind":    layout_wind,
        "cluster": layout_cluster,
        "anomaly": layout_anomaly,
        "station": layout_station,
        "corr":    layout_correlations,
    }
    return dispatch.get(tab, layout_map)()


# Map callbacks
@app.callback(
    Output("station-map", "figure"),
    Output("wave-energy-dist", "figure"),
    Input("map-color-by", "value"),
    Input("map-region-filter", "value"),
)
def update_map(color_by, regions):
    return build_station_map(color_by or "wave_height", regions), \
           build_wave_energy_dist(regions)


# Wave callbacks
@app.callback(
    Output("wave-timeseries",  "figure"),
    Output("spectral-heatmap", "figure"),
    Output("wave-energy-box",  "figure"),
    Input("wave-station-filter", "value"),
    Input("spec-station",        "value"),
)
def update_wave(stations, spec_station):
    ts   = build_wave_timeseries(stations or None)
    spec = build_spectral_heatmap(spec_station) if spec_station else go.Figure()
    box  = _theme(
        px.violin(
            SUMMARY.dropna(subset=["wave_energy_mean", "region"]),
            x="region", y="wave_energy_mean",
            color="region", box=True,
        ),
        "Wave Energy by Region"
    )
    return ts, spec, box


# Wind callbacks
@app.callback(
    Output("wind-rose",        "figure"),
    Output("pressure-anomaly", "figure"),
    Input("wind-station-filter", "value"),
)
def update_wind(stations):
    return build_wind_rose(stations or None), \
           build_pressure_anomaly(stations or None)


# Cluster callbacks
@app.callback(
    Output("cluster-scatter", "figure"),
    Input("cluster-x", "value"),
    Input("cluster-y", "value"),
)
def update_cluster(x, y):
    return build_cluster_scatter(x or "pca_1", y or "pca_2")


# Anomaly timeline callback
@app.callback(
    Output("anomaly-timeline", "figure"),
    Input("anomaly-station", "value"),
)
def update_anomaly_timeline(station):
    return build_anomaly_timeline(station)


# Station deep dive callbacks
@app.callback(
    Output("station-detail",      "figure"),
    Output("dive-stats-row",      "children"),
    Output("dive-spectral-heatmap","figure"),
    Output("dive-wind-rose",       "figure"),
    Input("dive-station",          "value"),
)
def update_station_dive(station):
    if not station:
        empty = go.Figure()
        return empty, html.Div(), empty, empty

    row = SUMMARY[SUMMARY["station"] == station]
    stats_row = dbc.Row([
        dbc.Col(_card([_metric("Wave Height", f"{row['wave_height'].values[0]:.1f}" if not row.empty and pd.notna(row['wave_height'].values[0]) else "—", "m", ACCENT_BLUE)]), width=2),
        dbc.Col(_card([_metric("Wind Speed",  f"{row['wind_speed'].values[0]:.1f}"  if not row.empty and pd.notna(row['wind_speed'].values[0])  else "—", "m/s", ACCENT_TEAL)]), width=2),
        dbc.Col(_card([_metric("Pressure",    f"{row['pressure'].values[0]:.0f}"    if not row.empty and pd.notna(row['pressure'].values[0])    else "—", "hPa")]), width=2),
        dbc.Col(_card([_metric("Water Temp",  f"{row['water_temp'].values[0]:.1f}"  if not row.empty and pd.notna(row['water_temp'].values[0])  else "—", "°C", ACCENT_WARN)]), width=2),
        dbc.Col(_card([_metric("Storm Events",f"{int(row['storm_count'].values[0])}"if not row.empty else "—", "", ACCENT_DANGER)]), width=2),
        dbc.Col(_card([_metric("Ocean State", row['ocean_state_label'].values[0]    if not row.empty else "—", "", ACCENT_PURPLE)]), width=2),
    ], style={"marginBottom": "4px"}) if not row.empty else html.Div()

    return (
        build_station_detail(station),
        stats_row,
        build_spectral_heatmap(station),
        build_wind_rose([station]),
    )


# Cross-scatter callback
@app.callback(
    Output("cross-scatter", "figure"),
    Input("scatter-x", "value"),
    Input("scatter-y", "value"),
)
def update_cross_scatter(x, y):
    if not x or not y:
        return go.Figure()
    avail = [c for c in [x, y, "ocean_state_label", "station"] if c in DATA.columns]
    sample = DATA[avail].dropna().sample(min(3000, len(DATA)), random_state=42)
    fig = px.scatter(
        sample, x=x, y=y,
        color="ocean_state_label" if "ocean_state_label" in sample.columns else None,
        hover_data=["station"] if "station" in sample.columns else None,
        trendline="ols",
        opacity=0.45,
        template="plotly_dark",
    )
    return _theme(fig, f"{x}  vs  {y}")


# ─────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  NDBC Ocean Intelligence Dashboard")
    print("  → http://localhost:8050")
    print("=" * 60 + "\n")
    app.run(debug=False, host="0.0.0.0", port=8050)
