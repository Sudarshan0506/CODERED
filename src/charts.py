"""Plotly visualizations tailored for the CampusPulse dark-navy theme."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

ZONE_COLORS = {
    "Classrooms": "#00E5FF",
    "Laboratories": "#3B82F6",
    "Hostels": "#38BDF8",
    "Administration Blocks": "#818CF8",
}


def _apply_dark_layout(fig: go.Figure, title: str, height: int = 380) -> go.Figure:
    """Apply consistent dark-navy styling to any Plotly figure."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#E2E8F0", family="Inter, sans-serif"), x=0.01),
        paper_bgcolor="rgba(10, 20, 42, 0.55)",
        plot_bgcolor="rgba(6, 13, 31, 0.35)",
        font=dict(color="#CBD5E1", family="Inter, sans-serif", size=12),
        height=height,
        margin=dict(l=16, r=16, t=48, b=16),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11, color="#CBD5E1"),
        ),
        xaxis=dict(
            gridcolor="rgba(148, 163, 184, 0.12)",
            zerolinecolor="rgba(148, 163, 184, 0.16)",
            showline=False,
        ),
        yaxis=dict(
            gridcolor="rgba(148, 163, 184, 0.12)",
            zerolinecolor="rgba(148, 163, 184, 0.16)",
            showline=False,
        ),
    )
    return fig


def plot_campus_energy_trend(df: pd.DataFrame, hours_window: int = 48) -> go.Figure:
    """Plot total campus energy consumption + baseline reference over recent hours."""
    max_ts = df["timestamp"].max()
    start_ts = max_ts - pd.Timedelta(hours=hours_window)
    window_df = df[df["timestamp"] >= start_ts]

    agg = (
        window_df.groupby("timestamp", as_index=False)[["energy_kwh", "baseline_kwh", "power_kw"]]
        .sum()
        .sort_values("timestamp")
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=agg["timestamp"],
            y=agg["baseline_kwh"],
            name="Unoptimized Baseline (kWh / 15m)",
            line=dict(color="#64748B", width=1.6, dash="dot"),
            hovertemplate="%{y:.1f} kWh<extra>Baseline</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=agg["timestamp"],
            y=agg["energy_kwh"],
            name="Actual Simulated Load (kWh / 15m)",
            line=dict(color="#00E5FF", width=2.5),
            fill="tozeroy",
            fillcolor="rgba(0, 229, 255, 0.12)",
            hovertemplate="%{y:.1f} kWh<extra>Actual</extra>",
        )
    )
    return _apply_dark_layout(fig, f"Campus Energy Consumption (Last {hours_window} Hours)", height=370)


def plot_zone_usage_charts(df: pd.DataFrame) -> tuple[go.Figure, go.Figure]:
    """Return stacked area trend by zone and 24h zone energy breakdown bar chart."""
    max_ts = df["timestamp"].max()
    recent = df[df["timestamp"] >= max_ts - pd.Timedelta(hours=24)]

    fig_area = px.area(
        recent,
        x="timestamp",
        y="energy_kwh",
        color="zone",
        color_discrete_map=ZONE_COLORS,
    )
    fig_area.update_traces(line=dict(width=1.6))
    fig_area = _apply_dark_layout(fig_area, "24-Hour Zone-Wise Consumption Profile (kWh / 15m)", height=350)

    zone_totals = (
        recent.groupby("zone", as_index=False)[["energy_kwh", "cost_inr"]]
        .sum()
        .sort_values("energy_kwh", ascending=True)
    )
    fig_bar = go.Figure(
        go.Bar(
            x=zone_totals["energy_kwh"],
            y=zone_totals["zone"],
            orientation="h",
            marker=dict(
                color=[ZONE_COLORS.get(z, "#38BDF8") for z in zone_totals["zone"]],
                line=dict(color="rgba(255,255,255,0.18)", width=1),
            ),
            text=[f"{v:,.0f} kWh (₹{c:,.0f})" for v, c in zip(zone_totals["energy_kwh"], zone_totals["cost_inr"])],
            textposition="inside",
            insidetextanchor="end",
            hovertemplate="%{y}: %{x:,.1f} kWh<extra></extra>",
        )
    )
    fig_bar = _apply_dark_layout(fig_bar, "24-Hour Energy & Cost by Zone", height=350)
    fig_bar.update_layout(hovermode="y unified", showlegend=False)
    return fig_area, fig_bar


def plot_forecast_results(
    validation_df: pd.DataFrame,
    future_df: pd.DataFrame,
    target_zone: str,
) -> go.Figure:
    """Plot Random Forest Actual vs Validation Prediction and Next-24h Forecast."""
    fig = go.Figure()

    # Uncertainty band for validation + future
    fig.add_trace(
        go.Scatter(
            x=list(future_df["timestamp"]) + list(future_df["timestamp"])[::-1],
            y=list(future_df["upper_kwh"]) + list(future_df["lower_kwh"])[::-1],
            fill="toself",
            fillcolor="rgba(0, 229, 255, 0.13)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            name="90% Forecast Interval",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=validation_df["timestamp"],
            y=validation_df["energy_kwh"],
            name="Actual Energy (Last 24h)",
            line=dict(color="#E2E8F0", width=2.2),
            hovertemplate="%{y:.2f} kWh<extra>Actual</extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=validation_df["timestamp"],
            y=validation_df["predicted_kwh"],
            name="RF Validation Fit",
            line=dict(color="#38BDF8", width=2.0, dash="dash"),
            hovertemplate="%{y:.2f} kWh<extra>Validation Fit</extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=future_df["timestamp"],
            y=future_df["predicted_kwh"],
            name="Next 24h RF Forecast",
            line=dict(color="#00E5FF", width=2.8),
            hovertemplate="%{y:.2f} kWh<extra>24h Forecast</extra>",
        )
    )

    # Vertical divider at forecast origin
    origin_ts = validation_df["timestamp"].iloc[-1]
    fig.add_vline(x=origin_ts, line_width=1.4, line_dash="dot", line_color="#FBBF24")

    return _apply_dark_layout(
        fig,
        f"Random Forest Energy Forecast — {target_zone} (15-Min Intervals)",
        height=420,
    )


def plot_feature_importance(fi_df: pd.DataFrame) -> go.Figure:
    """Plot Random Forest feature importance bar chart."""
    top = fi_df.head(8).sort_values("importance", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=top["importance"] * 100.0,
            y=top["feature"],
            orientation="h",
            marker=dict(color="#38BDF8"),
            text=[f"{v * 100:.1f}%" for v in top["importance"]],
            textposition="outside",
        )
    )
    fig = _apply_dark_layout(fig, "Top Forecast Drivers (Feature Importance %)", height=340)
    fig.update_layout(xaxis_title="Importance (%)", hovermode="y unified", showlegend=False)
    return fig


def plot_anomaly_scatter(equip_df: pd.DataFrame) -> go.Figure:
    """Visualize equipment temperature ratio vs current ratio colored by health status."""
    color_map = {"Healthy": "#34D399", "Warning": "#FBBF24", "Critical": "#FB7185"}
    fig = px.scatter(
        equip_df,
        x="temperature_c",
        y="current_a",
        size="anomaly_risk_score",
        color="health_status",
        color_discrete_map=color_map,
        hover_name="equipment_name",
        hover_data={
            "location": True,
            "room_occupancy": True,
            "power_kw": ":.1f",
            "anomaly_risk_score": ":.1f",
        },
        size_max=28,
    )
    fig = _apply_dark_layout(fig, "Isolation Forest Anomaly Map (Temp vs Current)", height=360)
    fig.update_layout(
        hovermode="closest",
        xaxis_title="Equipment Temperature (°C)",
        yaxis_title="Electrical Current (A)",
    )
    return fig


def plot_whatif_comparison(hourly_df: pd.DataFrame, delta_temp_c: float) -> go.Figure:
    """Plot simulated before-and-after hourly kWh curve."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=hourly_df["timestamp"],
            y=hourly_df["before_kwh"],
            name="Baseline Load (22.0°C)",
            marker_color="rgba(100, 116, 139, 0.55)",
            hovertemplate="%{y:.1f} kWh<extra>Baseline</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hourly_df["timestamp"],
            y=hourly_df["after_kwh"],
            name=f"Simulated Load ({22.0 + delta_temp_c:.1f}°C)",
            line=dict(color="#00E5FF", width=2.8),
            fill="tozeroy",
            fillcolor="rgba(0, 229, 255, 0.14)",
            hovertemplate="%{y:.1f} kWh<extra>Simulated</extra>",
        )
    )
    return _apply_dark_layout(
        fig,
        f"Simulated 24h Before vs After Comparison (Setpoint {delta_temp_c:+.1f}°C)",
        height=380,
    )
