"""What-If HVAC setpoint savings simulation engine."""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd

from src.data_generator import BASELINE_SETPOINT_C, TARIFF_INR_PER_KWH, ZONES


def simulate_hvac_setpoint(
    df: pd.DataFrame,
    delta_temp_c: float,
    selected_zones: Optional[List[str]] = None,
    tariff_inr: float = TARIFF_INR_PER_KWH,
) -> dict:
    """
    Simulate impact of adjusting HVAC setpoint by delta_temp_c (-4.0°C to +4.0°C).

    Positive delta_temp_c (raising cooling setpoint from 22°C toward 26°C) reduces
    compressor duty (~6.5% HVAC kWh reduction per +1°C). Negative delta_temp_c
    increases cooling demand (~7.2% HVAC penalty per -1°C).
    All values returned are clearly marked as simulation outputs.
    """
    delta = float(np.clip(delta_temp_c, -4.0, 4.0))
    zones_scope = selected_zones if selected_zones else list(ZONES)

    # Use most recent 24h (96 intervals per zone) as daily baseline
    max_ts = df["timestamp"].max()
    window_start = max_ts - pd.Timedelta(hours=24) + pd.Timedelta(minutes=15)
    daily_df = df[(df["timestamp"] >= window_start) & (df["zone"].isin(zones_scope))].copy()

    if daily_df.empty:
        daily_df = df[df["zone"].isin(zones_scope)].tail(96 * len(zones_scope)).copy()

    if delta >= 0:
        hvac_multiplier = (1.0 - 0.065) ** delta
    else:
        hvac_multiplier = 1.0 + 0.072 * abs(delta)

    daily_df["before_kwh"] = daily_df["energy_kwh"]
    daily_df["hvac_kwh"] = daily_df["hvac_kw"] * 0.25
    daily_df["non_hvac_kwh"] = (daily_df["energy_kwh"] - daily_df["hvac_kwh"]).clip(lower=0.0)
    daily_df["after_hvac_kwh"] = daily_df["hvac_kwh"] * hvac_multiplier
    daily_df["after_kwh"] = (daily_df["non_hvac_kwh"] + daily_df["after_hvac_kwh"]).round(3)
    daily_df["saved_kwh"] = (daily_df["before_kwh"] - daily_df["after_kwh"]).round(3)

    # Hourly comparison curve across selected zones
    hourly_df = (
        daily_df.assign(hour_ts=daily_df["timestamp"].dt.floor("h"))
        .groupby("hour_ts", as_index=False)[["before_kwh", "after_kwh", "saved_kwh"]]
        .sum()
        .rename(columns={"hour_ts": "timestamp"})
    )

    zone_summary = (
        daily_df.groupby("zone", as_index=False)[["before_kwh", "after_kwh", "saved_kwh", "hvac_kwh"]]
        .sum()
    )
    zone_summary["savings_inr_day"] = (zone_summary["saved_kwh"] * tariff_inr).round(2)
    zone_summary["savings_pct"] = np.where(
        zone_summary["before_kwh"] > 0,
        (zone_summary["saved_kwh"] / zone_summary["before_kwh"] * 100.0).round(2),
        0.0,
    )

    total_before_kwh = float(daily_df["before_kwh"].sum())
    total_after_kwh = float(daily_df["after_kwh"].sum())
    total_saved_kwh = total_before_kwh - total_after_kwh
    savings_pct = (total_saved_kwh / total_before_kwh * 100.0) if total_before_kwh > 0 else 0.0
    daily_cost_before = total_before_kwh * tariff_inr
    daily_cost_after = total_after_kwh * tariff_inr
    daily_cost_saved = total_saved_kwh * tariff_inr

    # India grid average emission factor ~0.716 kg CO2/kWh
    co2_saved_kg_day = total_saved_kwh * 0.716

    return {
        "is_simulation": True,
        "baseline_setpoint_c": BASELINE_SETPOINT_C,
        "new_setpoint_c": round(BASELINE_SETPOINT_C + delta, 1),
        "delta_temp_c": round(delta, 1),
        "tariff_inr_per_kwh": tariff_inr,
        "before_daily_kwh": round(total_before_kwh, 1),
        "after_daily_kwh": round(total_after_kwh, 1),
        "saved_daily_kwh": round(total_saved_kwh, 1),
        "savings_pct": round(savings_pct, 2),
        "before_daily_cost_inr": round(daily_cost_before, 0),
        "after_daily_cost_inr": round(daily_cost_after, 0),
        "saved_daily_cost_inr": round(daily_cost_saved, 0),
        "saved_monthly_kwh": round(total_saved_kwh * 30.0, 0),
        "saved_monthly_cost_inr": round(daily_cost_saved * 30.0, 0),
        "saved_annual_cost_inr": round(daily_cost_saved * 365.0, 0),
        "co2_saved_kg_day": round(co2_saved_kg_day, 1),
        "hourly_df": hourly_df,
        "zone_summary_df": zone_summary,
    }
