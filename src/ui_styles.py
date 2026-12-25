"""Premium dark-navy UI theme, CSS injection, and reusable HTML card components."""

from __future__ import annotations

import html
import streamlit as st


def inject_custom_css() -> None:
    """Inject modern dark-navy dashboard CSS with cyan/blue accents."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        :root {
            --bg-navy-deep: #060D1F;
            --bg-navy-card: rgba(13, 25, 48, 0.82);
            --bg-navy-elevated: rgba(18, 34, 66, 0.92);
            --accent-cyan: #00E5FF;
            --accent-blue: #38BDF8;
            --accent-indigo: #3B82F6;
            --text-primary: #F1F5F9;
            --text-muted: #94A3B8;
            --border-subtle: rgba(56, 189, 248, 0.18);
        }

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }

        .stApp {
            background:
                radial-gradient(circle at 12% 8%, rgba(0, 229, 255, 0.09) 0%, transparent 38%),
                radial-gradient(circle at 88% 12%, rgba(37, 99, 235, 0.13) 0%, transparent 42%),
                linear-gradient(180deg, #060D1F 0%, #09132A 55%, #060D1F 100%);
            color: var(--text-primary);
        }

        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #071024 0%, #0B1733 100%);
            border-right: 1px solid rgba(56, 189, 248, 0.16);
        }

        /* Clean top padding */
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1400px;
        }

        /* Hero Header */
        .cp-hero {
            background: linear-gradient(135deg, rgba(14, 30, 62, 0.92) 0%, rgba(9, 20, 44, 0.96) 100%);
            border: 1px solid rgba(0, 229, 255, 0.24);
            border-radius: 18px;
            padding: 1.35rem 1.6rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 12px 32px rgba(2, 8, 23, 0.55);
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 1rem;
        }
        .cp-hero-title {
            font-size: 1.65rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            background: linear-gradient(90deg, #FFFFFF 0%, #7DD3FC 60%, #00E5FF 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 0;
            line-height: 1.2;
        }
        .cp-hero-sub {
            color: #94A3B8;
            font-size: 0.92rem;
            margin-top: 0.3rem;
        }
        .cp-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.32rem 0.78rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            background: rgba(0, 229, 255, 0.12);
            color: #00E5FF;
            border: 1px solid rgba(0, 229, 255, 0.35);
            white-space: nowrap;
        }
        .cp-badge-warn {
            background: rgba(245, 158, 11, 0.14);
            color: #FBBF24;
            border-color: rgba(245, 158, 11, 0.35);
        }

        /* KPI Cards */
        .cp-kpi-card {
            background: linear-gradient(145deg, rgba(14, 28, 56, 0.88), rgba(9, 18, 38, 0.94));
            border: 1px solid rgba(56, 189, 248, 0.2);
            border-radius: 16px;
            padding: 1.1rem 1.2rem;
            box-shadow: 0 8px 24px rgba(2, 6, 23, 0.45);
            transition: transform 0.18s ease, border-color 0.18s ease;
            height: 100%;
        }
        .cp-kpi-card:hover {
            transform: translateY(-2px);
            border-color: rgba(0, 229, 255, 0.45);
        }
        .cp-kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94A3B8;
            margin-bottom: 0.45rem;
        }
        .cp-kpi-value {
            font-size: 1.75rem;
            font-weight: 800;
            color: #F8FAFC;
            font-variant-numeric: tabular-nums;
            line-height: 1.15;
        }
        .cp-kpi-delta {
            font-size: 0.82rem;
            font-weight: 600;
            margin-top: 0.45rem;
        }
        .cp-delta-cyan { color: #00E5FF; }
        .cp-delta-green { color: #34D399; }
        .cp-delta-amber { color: #FBBF24; }
        .cp-delta-red { color: #FB7185; }

        /* Section Container */
        .cp-section-title {
            font-size: 1.12rem;
            font-weight: 700;
            color: #E2E8F0;
            margin: 0.3rem 0 0.75rem 0;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }

        /* Zone Cards */
        .cp-zone-card {
            background: linear-gradient(155deg, rgba(14, 28, 56, 0.85), rgba(8, 17, 36, 0.95));
            border: 1px solid rgba(56, 189, 248, 0.18);
            border-radius: 16px;
            padding: 1.15rem 1.25rem;
            margin-bottom: 0.8rem;
            box-shadow: 0 8px 20px rgba(2, 6, 23, 0.4);
        }
        .cp-zone-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.55rem;
        }
        .cp-zone-name {
            font-size: 1.05rem;
            font-weight: 700;
            color: #F8FAFC;
        }
        .cp-status-pill {
            font-size: 0.72rem;
            font-weight: 700;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .cp-pill-ok { background: rgba(16, 185, 129, 0.15); color: #34D399; border: 1px solid rgba(52, 211, 153, 0.35); }
        .cp-pill-warn { background: rgba(245, 158, 11, 0.15); color: #FBBF24; border: 1px solid rgba(251, 191, 36, 0.35); }
        .cp-pill-crit { background: rgba(244, 63, 94, 0.18); color: #FB7185; border: 1px solid rgba(251, 113, 133, 0.4); }
        .cp-pill-info { background: rgba(0, 229, 255, 0.14); color: #00E5FF; border: 1px solid rgba(0, 229, 255, 0.35); }

        .cp-progress-track {
            width: 100%;
            height: 7px;
            border-radius: 999px;
            background: rgba(148, 163, 184, 0.16);
            overflow: hidden;
            margin: 0.45rem 0 0.7rem 0;
        }
        .cp-progress-fill {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #2563EB, #00E5FF);
        }

        /* Alert Cards */
        .cp-alert-card {
            background: linear-gradient(145deg, rgba(16, 28, 54, 0.92), rgba(10, 18, 38, 0.96));
            border-radius: 14px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.85rem;
            border: 1px solid rgba(56, 189, 248, 0.18);
            border-left-width: 4px;
        }
        .cp-alert-critical { border-left-color: #FB7185; }
        .cp-alert-high { border-left-color: #FBBF24; }
        .cp-alert-medium { border-left-color: #38BDF8; }
        .cp-alert-action {
            margin-top: 0.55rem;
            padding: 0.55rem 0.75rem;
            border-radius: 10px;
            background: rgba(0, 229, 255, 0.07);
            border: 1px solid rgba(0, 229, 255, 0.16);
            color: #BAE6FD;
            font-size: 0.84rem;
        }

        /* Tabs styling */
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            background: rgba(11, 22, 46, 0.75);
            padding: 6px;
            border-radius: 14px;
            border: 1px solid rgba(56, 189, 248, 0.16);
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 10px;
            padding: 8px 16px;
            color: #94A3B8;
            font-weight: 600;
        }
        .stTabs [aria-selected="true"] {
            background: linear-gradient(90deg, rgba(37, 99, 235, 0.35), rgba(0, 229, 255, 0.22)) !important;
            color: #FFFFFF !important;
            border: 1px solid rgba(0, 229, 255, 0.35) !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero_header(data_source_label: str, last_timestamp: str) -> None:
    """Render top brand banner with explicit data source transparency."""
    safe_src = html.escape(data_source_label)
    safe_ts = html.escape(last_timestamp)
    st.markdown(
        f"""
        <div class="cp-hero">
            <div>
                <h1 class="cp-hero-title">CampusPulse — Smart Campus Operations</h1>
                <div class="cp-hero-sub">
                    AI-Driven Campus Energy Forecasting, Anomaly Intelligence &amp; HVAC Optimization
                    &nbsp;|&nbsp; Dataset Horizon: <strong>{safe_ts}</strong>
                </div>
            </div>
            <div style="display:flex; gap:0.55rem; flex-wrap:wrap; align-items:center;">
                <span class="cp-badge">{safe_src}</span>
                <span class="cp-badge cp-badge-warn">Tariff ₹8.00 / kWh</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, delta: str, tone: str = "cyan") -> None:
    """Render a styled dark-navy KPI card."""
    tone_class = {
        "cyan": "cp-delta-cyan",
        "green": "cp-delta-green",
        "amber": "cp-delta-amber",
        "red": "cp-delta-red",
    }.get(tone, "cp-delta-cyan")

    st.markdown(
        f"""
        <div class="cp-kpi-card">
            <div class="cp-kpi-label">{html.escape(label)}</div>
            <div class="cp-kpi-value">{html.escape(value)}</div>
            <div class="cp-kpi-delta {tone_class}">{html.escape(delta)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_alert_card(alert: dict) -> None:
    """Render an Isolation Forest anomaly alert card."""
    sev = str(alert.get("severity", "Medium"))
    sev_lower = sev.lower()
    border_cls = {
        "critical": "cp-alert-critical",
        "high": "cp-alert-high",
        "medium": "cp-alert-medium",
    }.get(sev_lower, "cp-alert-medium")

    pill_cls = {
        "critical": "cp-pill-crit",
        "high": "cp-pill-warn",
        "medium": "cp-pill-info",
    }.get(sev_lower, "cp-pill-info")

    st.markdown(
        f"""
        <div class="cp-alert-card {border_cls}">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                <div style="display:flex; align-items:center; gap:0.6rem; flex-wrap:wrap;">
                    <span class="cp-status-pill {pill_cls}">{html.escape(sev)}</span>
                    <strong style="color:#F8FAFC; font-size:1.0rem;">{html.escape(str(alert['location']))}</strong>
                    <span style="color:#7DD3FC; font-size:0.84rem;">• {html.escape(str(alert['issue_type']))}</span>
                </div>
                <div style="font-size:0.82rem; color:#94A3B8;">
                    Risk Score: <strong style="color:#00E5FF;">{alert['anomaly_score']:.1f}/100</strong>
                    &nbsp;|&nbsp; Est. Waste: <strong style="color:#FBBF24;">{alert['est_recoverable_kwh_day']:.1f} kWh/day</strong>
                </div>
            </div>
            <div style="margin-top:0.5rem; color:#CBD5E1; font-size:0.9rem;">
                {html.escape(str(alert['finding']))}
            </div>
            <div class="cp-alert-action">
                <strong>Recommended Action:</strong> {html.escape(str(alert['recommended_action']))}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
