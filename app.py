"""CampusPulse – Smart Campus Operations Streamlit Application."""

from __future__ import annotations

import hashlib
import html

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.anomaly_detection import detect_equipment_anomalies, detect_timeseries_anomalies
from src.auth import (
    add_user_account,
    is_authenticated,
    list_user_accounts,
    logout_user,
    remove_user_account,
    render_login_page,
    update_user_credentials,
)
from src.charts import (
    ZONE_COLORS,
    plot_anomaly_scatter,
    plot_campus_energy_trend,
    plot_feature_importance,
    plot_forecast_results,
    plot_whatif_comparison,
    plot_zone_usage_charts,
)
from src.data_generator import (
    BASELINE_SETPOINT_C,
    TARIFF_INR_PER_KWH,
    ZONES,
    ZONE_METADATA,
    generate_campus_timeseries,
    generate_equipment_telemetry,
    validate_and_load_csv,
)
from src.forecasting import train_and_forecast
from src.simulator import simulate_hvac_setpoint
from src.ui_styles import (
    inject_custom_css,
    render_alert_card,
    render_hero_header,
    render_kpi_card,
)

st.set_page_config(
    page_title="CampusPulse – Smart Campus Operations",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()


@st.cache_data(show_spinner=False)
def get_simulated_timeseries(days: int = 14) -> pd.DataFrame:
    return generate_campus_timeseries(days=days, seed=42)


@st.cache_data(show_spinner=False)
def get_simulated_equipment() -> pd.DataFrame:
    return generate_equipment_telemetry(seed=42)


@st.cache_data(show_spinner=False)
def run_cached_forecast(df_hash: str, _df: pd.DataFrame, target_zone: str, n_estimators: int):
    return train_and_forecast(_df, target_zone=target_zone, horizon_steps=96, n_estimators=n_estimators)


def _df_signature(df: pd.DataFrame) -> str:
    payload = f"{len(df)}-{df['timestamp'].min()}-{df['timestamp'].max()}-{df['energy_kwh'].sum():.2f}"
    return hashlib.md5(payload.encode("utf-8")).hexdigest()


def main() -> None:
    if not is_authenticated():
        render_login_page()
        return

    current_user = st.session_state["auth_user"]

    # Session state for custom CSV upload
    if "uploaded_df" not in st.session_state:
        st.session_state["uploaded_df"] = None
    if "data_source_name" not in st.session_state:
        st.session_state["data_source_name"] = "Simulated 15-Min Telemetry"

    # Sidebar Controls
    with st.sidebar:
        st.markdown("### ⚡ CampusPulse")
        st.caption("Smart Campus Operations & Energy Intelligence")
        st.markdown(
            f"""
            <div style="background: rgba(0, 229, 255, 0.08); border: 1px solid rgba(0, 229, 255, 0.22);
                        border-radius: 12px; padding: 0.65rem 0.8rem; margin: 0.4rem 0 0.65rem 0;">
                <div style="font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.05em; color: #7DD3FC; font-weight: 700;">
                    {html.escape(current_user["role"])}
                </div>
                <div style="font-size: 0.9rem; font-weight: 600; color: #F8FAFC; margin-top: 0.15rem;">
                    {html.escape(current_user["display_name"])}
                </div>
                <div style="font-size: 0.74rem; color: #94A3B8;">
                    {html.escape(current_user["email"])}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("🚪 Sign Out", width="stretch"):
            logout_user()
            st.rerun()
        st.divider()

        sim_days = st.select_slider(
            "Simulation History Window",
            options=[7, 14, 21],
            value=14,
            format_func=lambda d: f"{d} Days ({d * 96:,} intervals)",
            disabled=st.session_state["uploaded_df"] is not None,
        )

        available_zones = ZONES
        if st.session_state["uploaded_df"] is not None:
            uploaded_zones = sorted(st.session_state["uploaded_df"]["zone"].unique().tolist())
            if uploaded_zones:
                available_zones = uploaded_zones

        zone_filter = st.multiselect(
            "Active Campus Zones",
            options=available_zones,
            default=available_zones,
        )
        if not zone_filter:
            zone_filter = available_zones

        contamination = st.slider(
            "Anomaly Sensitivity (Isolation Forest)",
            min_value=0.08,
            max_value=0.30,
            value=0.16,
            step=0.02,
            help="Controls the expected anomaly proportion in the Isolation Forest detector.",
        )

        st.divider()
        if st.session_state["uploaded_df"] is not None:
            st.success(f"Using Uploaded CSV:\n{st.session_state['data_source_name']}")
            if st.button("Revert to Simulated Data", width="stretch"):
                st.session_state["uploaded_df"] = None
                st.session_state["data_source_name"] = "Simulated 15-Min Telemetry"
                st.rerun()
        else:
            st.info(
                "Data Transparency: All metrics use deterministic simulated campus data "
                "(no live hardware sensors connected)."
            )

    # Load active dataset
    if st.session_state["uploaded_df"] is not None:
        raw_df = st.session_state["uploaded_df"].copy()
        source_badge = f"CSV Upload: {st.session_state['data_source_name']}"
    else:
        raw_df = get_simulated_timeseries(days=sim_days)
        source_badge = "Simulated Campus Telemetry"

    active_df = raw_df[raw_df["zone"].isin(zone_filter)].copy()
    if active_df.empty:
        st.error("No data matches the selected zone filters.")
        st.stop()

    # Equipment telemetry & Isolation Forest anomaly detection
    base_equip_df = get_simulated_equipment()
    equip_scored_df, alerts_df = detect_equipment_anomalies(base_equip_df, contamination=contamination)
    ts_anomalies_df = detect_timeseries_anomalies(active_df, contamination=0.025)

    last_ts = active_df["timestamp"].max()
    render_hero_header(source_badge, last_ts.strftime("%d %b %Y, %H:%M"))

    # Compute top-level 24h KPIs
    day_window_start = last_ts - pd.Timedelta(hours=24) + pd.Timedelta(minutes=15)
    last_24h_df = active_df[active_df["timestamp"] >= day_window_start]
    daily_kwh = float(last_24h_df["energy_kwh"].sum())
    daily_baseline_kwh = float(last_24h_df["baseline_kwh"].sum())
    daily_cost_inr = daily_kwh * TARIFF_INR_PER_KWH
    savings_pct = (
        ((daily_baseline_kwh - daily_kwh) / daily_baseline_kwh) * 100.0
        if daily_baseline_kwh > 0
        else 0.0
    )
    active_alert_count = int(len(alerts_df))
    critical_count = int((alerts_df["severity"] == "Critical").sum()) if not alerts_df.empty else 0

    # Top Navigation Tabs
    tabs = st.tabs(
        [
            "📊 Dashboard",
            "📈 Energy Forecasting",
            "🚨 Anomaly Detection",
            "🏛️ Campus Zones",
            "🎛️ What-If Simulator",
            "⚙️ Equipment Monitoring",
            "🗂️ Data Management",
            "🔐 Access Settings",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: DASHBOARD
    # ------------------------------------------------------------------
    with tabs[0]:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_kpi_card(
                "24h Campus Energy",
                f"{daily_kwh:,.1f} kWh",
                f"Total window: {active_df['energy_kwh'].sum():,.0f} kWh",
                tone="cyan",
            )
        with c2:
            render_kpi_card(
                "Est. Daily Electricity Cost",
                f"₹{daily_cost_inr:,.0f}",
                f"Simulated at ₹{TARIFF_INR_PER_KWH:.0f}/kWh tariff",
                tone="amber",
            )
        with c3:
            render_kpi_card(
                "Energy Savings vs Baseline",
                f"{savings_pct:.1f}%",
                f"Saved {max(0.0, daily_baseline_kwh - daily_kwh):,.1f} kWh today",
                tone="green",
            )
        with c4:
            render_kpi_card(
                "Active Anomaly Alerts",
                f"{active_alert_count}",
                f"{critical_count} Critical • Isolation Forest",
                tone="red" if critical_count > 0 else "amber",
            )

        st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)
        trend_col, ctrl_col = st.columns([5, 1])
        with ctrl_col:
            window_hours = st.radio(
                "Trend Window",
                options=[24, 48, 96],
                index=1,
                format_func=lambda h: f"{h} Hours",
            )
        with trend_col:
            st.plotly_chart(
                plot_campus_energy_trend(active_df, hours_window=window_hours),
                width="stretch",
            )

        z_col1, z_col2 = st.columns(2)
        fig_area, fig_bar = plot_zone_usage_charts(active_df)
        with z_col1:
            st.plotly_chart(fig_area, width="stretch")
        with z_col2:
            st.plotly_chart(fig_bar, width="stretch")

        st.markdown('<div class="cp-section-title">Priority Anomaly Alerts Snapshot</div>', unsafe_allow_html=True)
        if alerts_df.empty:
            st.success("No active equipment anomalies detected under current sensitivity.")
        else:
            for _, alert_row in alerts_df.head(3).iterrows():
                render_alert_card(alert_row.to_dict())

    # ------------------------------------------------------------------
    # TAB 2: ENERGY FORECASTING (Random Forest)
    # ------------------------------------------------------------------
    with tabs[1]:
        st.markdown('<div class="cp-section-title">Random Forest 24-Hour Load Forecasting (15-Min Intervals)</div>', unsafe_allow_html=True)
        st.caption(
            "Trains a scikit-learn RandomForestRegressor on calendar cycles, ambient temperature, occupancy, "
            "and 24-hour lagged consumption to validate accuracy and forecast the next 96 intervals (24 hours)."
        )

        fc_col1, fc_col2 = st.columns([2, 1])
        with fc_col1:
            forecast_scope = st.selectbox(
                "Forecast Target",
                options=["All Campus"] + available_zones,
                index=0,
            )
        with fc_col2:
            n_trees = st.slider("Random Forest Estimators", min_value=60, max_value=240, value=120, step=20)

        try:
            df_sig = _df_signature(active_df)
            forecast_res = run_cached_forecast(
                df_sig,
                active_df,
                forecast_scope,
                n_trees,
            )

            m = forecast_res.metrics
            mc1, mc2, mc3, mc4, mc5 = st.columns(5)
            with mc1:
                render_kpi_card("Validation MAE", f"{m['mae_kwh']:.2f} kWh", "Per 15-min interval", "cyan")
            with mc2:
                render_kpi_card("Validation RMSE", f"{m['rmse_kwh']:.2f} kWh", "Root mean sq. error", "cyan")
            with mc3:
                render_kpi_card("Validation MAPE", f"{m['mape_pct']:.2f}%", "Mean abs. % error", "green")
            with mc4:
                render_kpi_card("Model R² Score", f"{m['r2_score']:.3f}", "Held-out 24h fit", "green")
            with mc5:
                render_kpi_card(
                    "Next 24h Forecast",
                    f"{m['next_24h_total_kwh']:,.0f} kWh",
                    f"Est. ₹{m['next_24h_total_kwh'] * TARIFF_INR_PER_KWH:,.0f} • Peak {m['next_24h_peak_kw']:.0f} kW",
                    "amber",
                )

            st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
            st.plotly_chart(
                plot_forecast_results(
                    forecast_res.validation_df,
                    forecast_res.future_df,
                    forecast_res.target_zone,
                ),
                width="stretch",
            )

            fi_col, tbl_col = st.columns([1, 1.2])
            with fi_col:
                st.plotly_chart(plot_feature_importance(forecast_res.feature_importance_df), width="stretch")
            with tbl_col:
                st.markdown("**Next 24-Hour Forecast Schedule (Sampled 15-Min Intervals)**")
                display_future = forecast_res.future_df[
                    ["timestamp", "predicted_kwh", "predicted_kw", "lower_kwh", "upper_kwh", "projected_occupancy_pct"]
                ].copy()
                display_future.columns = [
                    "Timestamp",
                    "Forecast (kWh)",
                    "Power (kW)",
                    "Lower 90% (kWh)",
                    "Upper 90% (kWh)",
                    "Proj. Occupancy (%)",
                ]
                st.dataframe(display_future, width="stretch", height=300, hide_index=True)

        except Exception as exc:
            st.error(f"Forecasting failed for '{forecast_scope}': {exc}")

    # ------------------------------------------------------------------
    # TAB 3: ANOMALY DETECTION (Isolation Forest)
    # ------------------------------------------------------------------
    with tabs[2]:
        st.markdown('<div class="cp-section-title">Isolation Forest Anomaly Intelligence</div>', unsafe_allow_html=True)
        st.caption(
            "Scans equipment thermal/current ratios and room occupancy telemetry to flag HVAC waste in empty spaces "
            "and abnormal electro-thermal equipment behavior."
        )

        f1, f2 = st.columns([2, 1])
        with f1:
            sev_filter = st.multiselect(
                "Filter Alert Severity",
                options=["Critical", "High", "Medium"],
                default=["Critical", "High", "Medium"],
            )
        with f2:
            ts_anom_only = ts_anomalies_df[ts_anomalies_df["is_ts_anomaly"]]
            st.metric("15-Min Time-Series Anomalies", f"{len(ts_anom_only)}", help="Detected across active interval history")

        filtered_alerts = (
            alerts_df[alerts_df["severity"].isin(sev_filter)] if not alerts_df.empty else alerts_df
        )

        a_left, a_right = st.columns([1.3, 1])
        with a_left:
            st.markdown("**Active Equipment & Zone Alerts**")
            if filtered_alerts.empty:
                st.info("No alerts match the selected severity filter.")
            else:
                for _, row in filtered_alerts.iterrows():
                    render_alert_card(row.to_dict())
        with a_right:
            st.plotly_chart(plot_anomaly_scatter(equip_scored_df), width="stretch")

        with st.expander("View Time-Series Isolation Forest Detections (15-Min Intervals)", expanded=False):
            if ts_anom_only.empty:
                st.write("No time-series anomalies detected.")
            else:
                show_ts = ts_anom_only.sort_values("timestamp", ascending=False)[
                    ["timestamp", "zone", "occupancy_pct", "hvac_kw", "equipment_temp_c", "current_a", "ts_risk_score", "anomaly_reason"]
                ].head(30)
                show_ts.columns = [
                    "Timestamp",
                    "Zone",
                    "Occupancy %",
                    "HVAC (kW)",
                    "Equip Temp (°C)",
                    "Current (A)",
                    "Risk Score",
                    "Detected Pattern",
                ]
                st.dataframe(show_ts, width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # TAB 4: CAMPUS ZONES
    # ------------------------------------------------------------------
    with tabs[3]:
        st.markdown('<div class="cp-section-title">Campus Zone Operations Overview</div>', unsafe_allow_html=True)
        zone_cols = st.columns(2)
        for idx, zone_name in enumerate(ZONES):
            z_24h = last_24h_df[last_24h_df["zone"] == zone_name]
            z_latest = active_df[active_df["zone"] == zone_name].sort_values("timestamp").tail(1)
            z_equip = equip_scored_df[equip_scored_df["zone"] == zone_name]

            if z_24h.empty or z_latest.empty:
                continue

            latest_row = z_latest.iloc[0]
            z_kwh = float(z_24h["energy_kwh"].sum())
            z_cost = z_kwh * TARIFF_INR_PER_KWH
            occ_count = int(latest_row["occupancy_count"])
            occ_cap = int(latest_row["occupancy_capacity"])
            occ_pct = float(latest_row["occupancy_pct"])

            crit_n = int((z_equip["health_status"] == "Critical").sum())
            warn_n = int((z_equip["health_status"] == "Warning").sum())
            if crit_n > 0:
                status_text, pill_cls = f"{crit_n} Critical Asset", "cp-pill-crit"
            elif warn_n > 0:
                status_text, pill_cls = f"{warn_n} Warning Asset", "cp-pill-warn"
            else:
                status_text, pill_cls = "All Systems Normal", "cp-pill-ok"

            with zone_cols[idx % 2]:
                st.markdown(
                    f"""
                    <div class="cp-zone-card">
                        <div class="cp-zone-header">
                            <span class="cp-zone-name">{html.escape(zone_name)}</span>
                            <span class="cp-status-pill {pill_cls}">{html.escape(status_text)}</span>
                        </div>
                        <div style="color:#94A3B8; font-size:0.83rem; margin-bottom:0.6rem;">
                            {html.escape(ZONE_METADATA.get(zone_name, {}).get('description', 'Campus Zone'))}
                        </div>
                        <div style="display:flex; justify-content:space-between; font-size:0.85rem;">
                            <span>Occupancy: <strong style="color:#F8FAFC;">{occ_count:,} / {occ_cap:,}</strong> ({occ_pct:.1f}%)</span>
                            <span>Current Load: <strong style="color:#00E5FF;">{latest_row['power_kw']:.1f} kW</strong></span>
                        </div>
                        <div class="cp-progress-track">
                            <div class="cp-progress-fill" style="width:{min(100.0, occ_pct):.1f}%;"></div>
                        </div>
                        <div style="display:grid; grid-template-columns: repeat(3, 1fr); gap:0.5rem; font-size:0.82rem; color:#CBD5E1;">
                            <div>24h Energy<br><strong style="color:#F8FAFC;">{z_kwh:,.0f} kWh</strong></div>
                            <div>24h Cost<br><strong style="color:#FBBF24;">₹{z_cost:,.0f}</strong></div>
                            <div>Assets Online<br><strong style="color:#34D399;">{len(z_equip) - crit_n - warn_n}/{len(z_equip)} Healthy</strong></div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
        selected_zone_detail = st.selectbox("Inspect Zone Load vs Occupancy", options=available_zones)
        z_hist = last_24h_df[last_24h_df["zone"] == selected_zone_detail].sort_values("timestamp")
        if not z_hist.empty:
            fig_z = go.Figure()
            fig_z.add_trace(
                go.Bar(
                    x=z_hist["timestamp"],
                    y=z_hist["hvac_kw"],
                    name="HVAC Load (kW)",
                    marker_color=ZONE_COLORS.get(selected_zone_detail, "#00E5FF"),
                    opacity=0.82,
                )
            )
            fig_z.add_trace(
                go.Bar(
                    x=z_hist["timestamp"],
                    y=z_hist["lighting_kw"] + z_hist["equipment_kw"],
                    name="Lighting & Equipment (kW)",
                    marker_color="#1E40AF",
                    opacity=0.85,
                )
            )
            fig_z.add_trace(
                go.Scatter(
                    x=z_hist["timestamp"],
                    y=z_hist["occupancy_pct"],
                    name="Occupancy (%)",
                    yaxis="y2",
                    line=dict(color="#FBBF24", width=2.4),
                )
            )
            fig_z.update_layout(
                barmode="stack",
                title=dict(text=f"{selected_zone_detail} — 24h Load Breakdown vs Occupancy (%)", font=dict(color="#E2E8F0", size=15)),
                paper_bgcolor="rgba(10, 20, 42, 0.55)",
                plot_bgcolor="rgba(6, 13, 31, 0.35)",
                font=dict(color="#CBD5E1"),
                height=360,
                hovermode="x unified",
                yaxis=dict(title="Power (kW)", gridcolor="rgba(148,163,184,0.12)"),
                yaxis2=dict(title="Occupancy (%)", overlaying="y", side="right", range=[0, 105], showgrid=False),
                legend=dict(orientation="h", y=1.08, x=0.0),
                margin=dict(l=16, r=16, t=55, b=16),
            )
            st.plotly_chart(fig_z, width="stretch")

    # ------------------------------------------------------------------
    # TAB 5: WHAT-IF SAVINGS SIMULATOR
    # ------------------------------------------------------------------
    with tabs[4]:
        st.markdown('<div class="cp-section-title">What-If HVAC Setpoint Savings Simulator</div>', unsafe_allow_html=True)
        st.warning(
            "SIMULATION DISCLAIMER: All kWh and ₹ cost figures below are simulated thermodynamic projections "
            f"relative to a {BASELINE_SETPOINT_C:.1f}°C baseline at ₹{TARIFF_INR_PER_KWH:.2f}/kWh, not live meter measurements."
        )

        sc1, sc2 = st.columns([2, 1])
        with sc1:
            delta_temp = st.slider(
                "HVAC Temperature Setpoint Adjustment (°C)",
                min_value=-4.0,
                max_value=4.0,
                value=2.0,
                step=0.5,
                help="Adjust campus HVAC cooling setpoint by up to ±4.0°C (e.g., +2.0°C shifts 22.0°C → 24.0°C).",
            )
        with sc2:
            sim_zones = st.multiselect(
                "Zones Included in Simulation",
                options=available_zones,
                default=available_zones,
            )
            if not sim_zones:
                sim_zones = available_zones

        sim_res = simulate_hvac_setpoint(
            active_df,
            delta_temp_c=delta_temp,
            selected_zones=sim_zones,
            tariff_inr=TARIFF_INR_PER_KWH,
        )

        sk1, sk2, sk3, sk4 = st.columns(4)
        with sk1:
            render_kpi_card(
                "Simulated Setpoint",
                f"{sim_res['new_setpoint_c']:.1f}°C",
                f"Adjustment: {sim_res['delta_temp_c']:+.1f}°C vs {sim_res['baseline_setpoint_c']:.1f}°C",
                "cyan",
            )
        with sk2:
            render_kpi_card(
                "Simulated Daily kWh Savings",
                f"{sim_res['saved_daily_kwh']:+,.1f} kWh",
                f"{sim_res['savings_pct']:+.2f}% vs baseline ({sim_res['before_daily_kwh']:,.0f} kWh)",
                "green" if sim_res["saved_daily_kwh"] >= 0 else "red",
            )
        with sk3:
            render_kpi_card(
                "Simulated Daily Savings (₹8/kWh)",
                f"₹{sim_res['saved_daily_cost_inr']:+,.0f}",
                f"Before ₹{sim_res['before_daily_cost_inr']:,.0f} → After ₹{sim_res['after_daily_cost_inr']:,.0f}",
                "green" if sim_res["saved_daily_cost_inr"] >= 0 else "red",
            )
        with sk4:
            render_kpi_card(
                "Simulated Annual Projection",
                f"₹{sim_res['saved_annual_cost_inr']:+,.0f}/yr",
                f"Monthly: ₹{sim_res['saved_monthly_cost_inr']:+,.0f} • CO₂ {sim_res['co2_saved_kg_day']:+.1f} kg/day",
                "amber",
            )

        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
        sim_chart_col, sim_tbl_col = st.columns([1.4, 1])
        with sim_chart_col:
            st.plotly_chart(plot_whatif_comparison(sim_res["hourly_df"], delta_temp), width="stretch")
        with sim_tbl_col:
            st.markdown("**Simulated Before vs After by Zone (24h)**")
            z_sim_tbl = sim_res["zone_summary_df"][
                ["zone", "before_kwh", "after_kwh", "saved_kwh", "savings_inr_day", "savings_pct"]
            ].copy()
            z_sim_tbl.columns = ["Zone", "Before (kWh)", "After (kWh)", "Saved (kWh)", "Saved (₹/day)", "Savings (%)"]
            st.dataframe(z_sim_tbl, width="stretch", hide_index=True, height=340)

    # ------------------------------------------------------------------
    # TAB 6: EQUIPMENT MONITORING
    # ------------------------------------------------------------------
    with tabs[5]:
        st.markdown('<div class="cp-section-title">Equipment Health & Telemetry Monitor (Simulated Assets)</div>', unsafe_allow_html=True)
        st.caption("Tracks AC units, Pumps, Chillers, and Lifts with simulated temperature, current draw, and Isolation Forest risk scores.")

        eq_c1, eq_c2, eq_c3 = st.columns(3)
        with eq_c1:
            type_filter = st.multiselect(
                "Equipment Type",
                options=["AC", "Pump", "Chiller", "Lift"],
                default=["AC", "Pump", "Chiller", "Lift"],
            )
        with eq_c2:
            eq_zone_filter = st.multiselect(
                "Equipment Zone",
                options=ZONES,
                default=ZONES,
            )
        with eq_c3:
            health_filter = st.multiselect(
                "Health Status",
                options=["Critical", "Warning", "Healthy"],
                default=["Critical", "Warning", "Healthy"],
            )

        eq_filtered = equip_scored_df[
            equip_scored_df["equipment_type"].isin(type_filter)
            & equip_scored_df["zone"].isin(eq_zone_filter)
            & equip_scored_df["health_status"].isin(health_filter)
        ].sort_values("anomaly_risk_score", ascending=False)

        em1, em2, em3, em4 = st.columns(4)
        with em1:
            render_kpi_card("Monitored Assets", f"{len(eq_filtered)}", "AC • Pumps • Chillers • Lifts", "cyan")
        with em2:
            render_kpi_card("Healthy Units", f"{int((eq_filtered['health_status'] == 'Healthy').sum())}", "Within rated limits", "green")
        with em3:
            render_kpi_card(
                "Flagged Units",
                f"{int((eq_filtered['health_status'] != 'Healthy').sum())}",
                "Warning or Critical status",
                "red",
            )
        with em4:
            avg_risk = float(eq_filtered["anomaly_risk_score"].mean()) if not eq_filtered.empty else 0.0
            render_kpi_card("Mean Risk Score", f"{avg_risk:.1f}/100", "Isolation Forest score", "amber")

        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
        disp_eq = eq_filtered[
            [
                "equipment_id",
                "equipment_name",
                "equipment_type",
                "location",
                "operating_state",
                "room_occupancy",
                "temperature_c",
                "rated_temp_c",
                "current_a",
                "rated_current_a",
                "power_kw",
                "health_status",
                "anomaly_risk_score",
            ]
        ].copy()
        disp_eq.columns = [
            "ID",
            "Equipment",
            "Type",
            "Location",
            "State",
            "Occupancy",
            "Temp (°C)",
            "Rated Temp (°C)",
            "Current (A)",
            "Rated Curr (A)",
            "Power (kW)",
            "Health",
            "Risk Score",
        ]
        st.dataframe(disp_eq, width="stretch", hide_index=True, height=390)

        if not eq_filtered.empty:
            fig_risk = px.bar(
                eq_filtered.sort_values("anomaly_risk_score", ascending=True),
                x="anomaly_risk_score",
                y="equipment_name",
                orientation="h",
                color="health_status",
                color_discrete_map={"Healthy": "#34D399", "Warning": "#FBBF24", "Critical": "#FB7185"},
                title="Equipment Anomaly Risk Scores (0–100)",
            )
            fig_risk.update_layout(
                paper_bgcolor="rgba(10, 20, 42, 0.55)",
                plot_bgcolor="rgba(6, 13, 31, 0.35)",
                font=dict(color="#CBD5E1"),
                height=440,
                xaxis_title="Isolation Forest Risk Score",
                yaxis_title="",
                margin=dict(l=16, r=16, t=44, b=16),
            )
            st.plotly_chart(fig_risk, width="stretch")

    # ------------------------------------------------------------------
    # TAB 7: DATA MANAGEMENT
    # ------------------------------------------------------------------
    with tabs[6]:
        st.markdown('<div class="cp-section-title">Simulated Data Export & Real-World CSV Integration</div>', unsafe_allow_html=True)
        st.info(
            "CampusPulse does not simulate fake live hardware sockets. Use the deterministic simulated dataset "
            "below for demonstration or upload a real campus smart-meter CSV (15-min intervals)."
        )

        dl_col, ul_col = st.columns(2)
        with dl_col:
            st.markdown("#### Download Simulated Sample Datasets")
            sim_export_df = get_simulated_timeseries(days=sim_days)
            st.download_button(
                label="⬇️ Download 15-Min Campus Energy CSV",
                data=sim_export_df.to_csv(index=False).encode("utf-8"),
                file_name="campuspulse_simulated_15min.csv",
                mime="text/csv",
                width="stretch",
            )
            st.download_button(
                label="⬇️ Download Equipment Telemetry CSV",
                data=equip_scored_df.to_csv(index=False).encode("utf-8"),
                file_name="campuspulse_equipment_telemetry.csv",
                mime="text/csv",
                width="stretch",
            )

        with ul_col:
            st.markdown("#### Upload Custom Campus CSV")
            st.caption(
                "Required columns: `timestamp`, and `energy_kwh` or `power_kw` (min 96 rows). "
                "Optional: `zone`, `occupancy_count`, `ambient_temp_c`, `hvac_kw`, `equipment_temp_c`, `current_a`."
            )
            uploaded_file = st.file_uploader("Upload 15-minute CSV", type=["csv"])
            if uploaded_file is not None:
                parsed_df, err_msg = validate_and_load_csv(uploaded_file)
                if err_msg:
                    st.error(err_msg)
                else:
                    st.success(f"Validated {len(parsed_df):,} rows across {parsed_df['zone'].nunique()} zone(s).")
                    if st.button("Activate Uploaded Dataset", type="primary", width="stretch"):
                        st.session_state["uploaded_df"] = parsed_df
                        st.session_state["data_source_name"] = uploaded_file.name
                        st.rerun()

        st.markdown("#### Active Dataset Preview (Latest 25 Rows)")
        st.dataframe(active_df.tail(25), width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # TAB 8: ACCESS SETTINGS
    # ------------------------------------------------------------------
    with tabs[7]:
        st.markdown('<div class="cp-section-title">Portal Access &amp; Credential Management</div>', unsafe_allow_html=True)
        st.info(
            "Update your sign-in email or password below. Changes are salted with PBKDF2-HMAC-SHA256 "
            "and saved locally across server restarts."
        )

        acc_col1, acc_col2 = st.columns([1, 1.1])
        with acc_col1:
            st.markdown("#### Update My Login Email & Password")
            with st.form("update_my_credentials_form", clear_on_submit=True):
                new_email_in = st.text_input("New Login Email", value=current_user["email"])
                new_name_in = st.text_input("Display Name", value=current_user["display_name"])
                cur_pw_in = st.text_input("Current Password (Required)", type="password")
                new_pw_in = st.text_input(
                    "New Password (leave blank to keep existing)",
                    type="password",
                    placeholder="Minimum 8 characters",
                )
                confirm_pw_in = st.text_input("Confirm New Password", type="password")
                save_creds = st.form_submit_button("Save Updated Credentials", type="primary", width="stretch")

            if save_creds:
                if new_pw_in and new_pw_in != confirm_pw_in:
                    st.error("New password and confirmation do not match.")
                else:
                    ok_upd, new_profile, msg_upd = update_user_credentials(
                        current_email=current_user["email"],
                        current_password=cur_pw_in,
                        new_email=new_email_in,
                        new_password=new_pw_in,
                        new_display_name=new_name_in,
                    )
                    if ok_upd and new_profile is not None:
                        st.session_state["auth_user"] = new_profile
                        st.success(msg_upd)
                        st.rerun()
                    else:
                        st.error(msg_upd)

        with acc_col2:
            st.markdown("#### Authorized Campus Accounts")
            accounts_df = pd.DataFrame(list_user_accounts())
            st.dataframe(accounts_df, width="stretch", hide_index=True)

            if current_user["role"] == "Campus Energy Admin":
                st.markdown("#### Add New Authorized Email")
                with st.form("add_user_form", clear_on_submit=True):
                    add_email = st.text_input("User Email", placeholder="engineer@campuspulse.edu")
                    add_name = st.text_input("Display Name", placeholder="Energy Analyst")
                    add_role = st.selectbox("Role", options=["Operations Engineer", "Campus Energy Admin", "Viewer"])
                    add_pw = st.text_input("Initial Password", type="password", placeholder="Minimum 8 characters")
                    add_btn = st.form_submit_button("Create Account", width="stretch")
                if add_btn:
                    ok_add, msg_add = add_user_account(add_email, add_pw, add_role, add_name)
                    if ok_add:
                        st.success(msg_add)
                        st.rerun()
                    else:
                        st.error(msg_add)

                removable = [a["Email"] for a in list_user_accounts() if a["Email"] != current_user["email"]]
                if removable:
                    rem_target = st.selectbox("Revoke Account Access", options=removable)
                    if st.button("Remove Selected Account", width="stretch"):
                        ok_rem, msg_rem = remove_user_account(rem_target, current_user["email"])
                        if ok_rem:
                            st.success(msg_rem)
                            st.rerun()
                        else:
                            st.error(msg_rem)


if __name__ == "__main__":
    main()
