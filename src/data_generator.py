"""Deterministic simulated campus energy data and CSV ingestion utilities."""

from __future__ import annotations

import io
from typing import Tuple

import numpy as np
import pandas as pd

ZONES = [
    "Classrooms",
    "Laboratories",
    "Hostels",
    "Administration Blocks",
]

ZONE_METADATA = {
    "Classrooms": {
        "capacity": 1800,
        "base_kw": 26.0,
        "hvac_weight": 0.56,
        "lighting_weight": 0.24,
        "equip_weight": 0.20,
        "baseline_overhead": 1.14,
        "description": "Lecture halls, smart classrooms & seminar rooms",
    },
    "Laboratories": {
        "capacity": 650,
        "base_kw": 42.0,
        "hvac_weight": 0.44,
        "lighting_weight": 0.16,
        "equip_weight": 0.40,
        "baseline_overhead": 1.16,
        "description": "Computing, electronics, robotics & wet research labs",
    },
    "Hostels": {
        "capacity": 2400,
        "base_kw": 34.0,
        "hvac_weight": 0.50,
        "lighting_weight": 0.22,
        "equip_weight": 0.28,
        "baseline_overhead": 1.11,
        "description": "Student residential blocks A, B & C, dining & common areas",
    },
    "Administration Blocks": {
        "capacity": 450,
        "base_kw": 18.0,
        "hvac_weight": 0.58,
        "lighting_weight": 0.20,
        "equip_weight": 0.22,
        "baseline_overhead": 1.15,
        "description": "Central admin offices, library, server room & chiller plant",
    },
}

TARIFF_INR_PER_KWH = 8.0
BASELINE_SETPOINT_C = 22.0
REFERENCE_END_TIME = pd.Timestamp("2026-12-12 12:00:00")


def _zone_occupancy_ratio(zone: str, hour: float, is_weekend: bool, rng: np.random.Generator) -> float:
    """Return realistic occupancy fraction [0, 1] for a zone at a given hour."""
    jitter = float(rng.normal(0.0, 0.025))

    if zone == "Classrooms":
        if is_weekend:
            base = 0.12 * np.exp(-0.5 * ((hour - 13.0) / 3.5) ** 2)
        else:
            morning = 0.86 * np.exp(-0.5 * ((hour - 11.0) / 2.3) ** 2)
            afternoon = 0.78 * np.exp(-0.5 * ((hour - 15.2) / 2.0) ** 2)
            lunch_dip = 0.20 * np.exp(-0.5 * ((hour - 13.2) / 0.55) ** 2)
            base = max(morning, afternoon) - lunch_dip
            if hour < 7.5 or hour > 18.5:
                base *= 0.08
    elif zone == "Laboratories":
        if is_weekend:
            base = 0.26 * np.exp(-0.5 * ((hour - 14.0) / 3.2) ** 2)
        else:
            core = 0.82 * np.exp(-0.5 * ((hour - 13.5) / 3.4) ** 2)
            evening = 0.34 * np.exp(-0.5 * ((hour - 19.5) / 1.8) ** 2)
            base = max(core, evening)
            if hour < 8.0 or hour > 22.0:
                base *= 0.06
    elif zone == "Hostels":
        night_morning = 0.90 if (hour >= 20.5 or hour <= 7.5) else 0.30
        if is_weekend:
            night_morning = 0.88 if (hour >= 19.5 or hour <= 9.5) else 0.62
        transition = 0.25 * np.exp(-0.5 * ((hour - 18.5) / 1.5) ** 2)
        base = min(0.96, night_morning + transition)
    else:  # Administration Blocks
        if is_weekend:
            base = 0.05
        else:
            base = 0.85 * np.exp(-0.5 * ((hour - 13.2) / 2.8) ** 2)
            if hour < 8.5 or hour > 18.0:
                base = 0.03

    return float(np.clip(base + jitter, 0.0, 0.98))


def generate_campus_timeseries(days: int = 14, seed: int = 42) -> pd.DataFrame:
    """Generate deterministic 15-minute simulated energy telemetry across 4 campus zones."""
    rng = np.random.default_rng(seed)
    periods = int(days) * 96
    timestamps = pd.date_range(end=REFERENCE_END_TIME, periods=periods, freq="15min")

    rows = []
    for ts in timestamps:
        hour = ts.hour + ts.minute / 60.0
        dow = ts.dayofweek
        is_weekend = dow >= 5
        day_offset = (ts - timestamps[0]).total_seconds() / 86400.0

        # Realistic Indian campus ambient temperature profile (21°C to 34°C)
        seasonal_wave = 1.1 * np.sin(2 * np.pi * day_offset / 7.0)
        diurnal_temp = 26.8 + 5.8 * np.sin(2 * np.pi * (hour - 8.5) / 24.0) + seasonal_wave
        ambient_temp_c = round(float(diurnal_temp + rng.normal(0.0, 0.35)), 2)

        for zone in ZONES:
            meta = ZONE_METADATA[zone]
            occ_ratio = _zone_occupancy_ratio(zone, hour, is_weekend, rng)
            occ_count = int(round(occ_ratio * meta["capacity"]))

            # Cooling demand drives HVAC power
            cooling_delta = max(0.0, ambient_temp_c - 19.5)
            hvac_occ_factor = 0.22 + 0.78 * occ_ratio
            hvac_kw = (
                meta["base_kw"] * meta["hvac_weight"] * 2.2
                + cooling_delta * (2.6 if zone != "Hostels" else 3.2) * hvac_occ_factor
                + rng.normal(0.0, 1.4)
            )
            hvac_kw = max(3.5, hvac_kw)

            # Lighting drops slightly during bright midday if occupancy is moderate
            daylight_savings = 0.82 if (9.0 <= hour <= 16.5) else 1.08
            lighting_kw = (
                meta["base_kw"] * meta["lighting_weight"] * (0.25 + 0.95 * occ_ratio) * daylight_savings
                + rng.normal(0.0, 0.5)
            )
            lighting_kw = max(1.2, lighting_kw)

            # Equipment / plug / utility load
            equip_kw = (
                meta["base_kw"] * meta["equip_weight"] * (0.35 + 1.05 * occ_ratio)
                + rng.normal(0.0, 0.9)
            )
            equip_kw = max(2.0, equip_kw)

            # Inject deterministic realistic anomaly episodes (26h–46h prior) for Isolation Forest
            # Keeping them inside the 48h trend window while leaving the final 24h clean for forecast validation
            is_recent_lab_waste = (
                zone == "Laboratories"
                and ts >= REFERENCE_END_TIME - pd.Timedelta(hours=44)
                and ts <= REFERENCE_END_TIME - pd.Timedelta(hours=40)
            )
            is_recent_hostel_surge = (
                zone == "Hostels"
                and ts >= REFERENCE_END_TIME - pd.Timedelta(hours=36)
                and ts <= REFERENCE_END_TIME - pd.Timedelta(hours=33)
            )
            is_recent_admin_chiller = (
                zone == "Administration Blocks"
                and ts >= REFERENCE_END_TIME - pd.Timedelta(hours=30)
                and ts <= REFERENCE_END_TIME - pd.Timedelta(hours=27)
            )

            equip_temp_c = 28.0 + 0.45 * (ambient_temp_c - 22.0) + 0.14 * hvac_kw + rng.normal(0.0, 0.7)

            if is_recent_lab_waste:
                occ_count = 0
                occ_ratio = 0.0
                hvac_kw += 34.0
                equip_temp_c += 4.5
            elif is_recent_hostel_surge:
                occ_count = int(0.04 * meta["capacity"])
                occ_ratio = 0.04
                hvac_kw += 42.0
                equip_kw += 16.0
                equip_temp_c += 14.2
            elif is_recent_admin_chiller:
                hvac_kw += 48.0
                equip_temp_c += 21.5

            total_kw = round(float(hvac_kw + lighting_kw + equip_kw), 2)
            energy_kwh = round(total_kw * 0.25, 3)
            baseline_kwh = round(energy_kwh * meta["baseline_overhead"], 3)
            # 3-phase 415V equivalent current (PF ~ 0.88)
            current_a = round(float((total_kw * 1000.0) / (1.732 * 415.0 * 0.88)), 2)

            rows.append(
                {
                    "timestamp": ts,
                    "zone": zone,
                    "occupancy_count": occ_count,
                    "occupancy_capacity": meta["capacity"],
                    "occupancy_pct": round(occ_ratio * 100.0, 1),
                    "ambient_temp_c": ambient_temp_c,
                    "hvac_kw": round(float(hvac_kw), 2),
                    "lighting_kw": round(float(lighting_kw), 2),
                    "equipment_kw": round(float(equip_kw), 2),
                    "power_kw": total_kw,
                    "energy_kwh": energy_kwh,
                    "baseline_kwh": baseline_kwh,
                    "equipment_temp_c": round(float(equip_temp_c), 2),
                    "current_a": current_a,
                    "cost_inr": round(energy_kwh * TARIFF_INR_PER_KWH, 2),
                }
            )

    df = pd.DataFrame(rows)
    return df.sort_values(["timestamp", "zone"]).reset_index(drop=True)


def generate_equipment_telemetry(seed: int = 42) -> pd.DataFrame:
    """Generate deterministic simulated asset-level telemetry for AC, Pumps, Chillers & Lifts."""
    rng = np.random.default_rng(seed + 101)

    assets = [
        # Classrooms
        ("CR-AC-101", "Lecture Hall AC-101", "AC", "Classrooms", "Lecture Block A - Room 101", 34.0, 26.0, 14.2, 68, "Running"),
        ("CR-AC-204", "Smart Room AC-204", "AC", "Classrooms", "Lecture Block B - Room 204", 34.0, 26.0, 13.5, 54, "Running"),
        ("CR-AC-302", "Seminar Hall AC-302", "AC", "Classrooms", "Lecture Block C - Room 302", 34.0, 24.0, 4.1, 0, "Standby"),
        ("CR-PUMP-1", "Academic Booster Pump 1", "Pump", "Classrooms", "Lecture Block Utility Shaft", 42.0, 18.0, 8.6, 12, "Running"),
        ("CR-LIFT-1", "Academic Passenger Lift 1", "Lift", "Classrooms", "Lecture Block A Core", 39.0, 28.0, 11.4, 18, "Running"),
        # Laboratories (includes Lab 3 zero-occupancy HVAC anomaly)
        ("LAB3-HVAC-01", "Lab 3 Precision HVAC", "AC", "Laboratories", "Lab 3 (Embedded Systems)", 33.0, 30.0, 28.4, 0, "Running (Unoccupied)"),
        ("LAB-AC-102", "Robotics Lab AC-102", "AC", "Laboratories", "Lab 1 (Robotics Wing)", 34.0, 28.0, 15.8, 36, "Running"),
        ("LAB-CHILLER-1", "Lab Process Chiller 1", "Chiller", "Laboratories", "Research Annexe Plant", 40.0, 85.0, 48.2, 22, "Running"),
        ("LAB-PUMP-2", "Lab Chilled Water Pump 2", "Pump", "Laboratories", "Research Annexe Plant", 42.0, 22.0, 10.9, 10, "Running"),
        ("LAB-LIFT-1", "Research Block Service Lift", "Lift", "Laboratories", "Lab Complex East", 38.0, 26.0, 9.2, 8, "Running"),
        # Hostels (includes Hostel B thermal & current anomaly)
        ("HOSTEL-B-HVAC", "Hostel B Wing-2 HVAC", "AC", "Hostels", "Hostel B (Wing 2 Common)", 34.0, 34.0, 37.1, 2, "Running (High Draw)"),
        ("HOSTEL-A-AC", "Hostel A Dining Hall AC", "AC", "Hostels", "Hostel A Mess Hall", 34.0, 30.0, 16.4, 95, "Running"),
        ("HOSTEL-B-PUMP", "Hostel B Hot Water Pump", "Pump", "Hostels", "Hostel B Pump Room", 43.0, 20.0, 10.2, 4, "Running"),
        ("HOSTEL-PUMP-1", "Hostel Overhead Supply Pump", "Pump", "Hostels", "Hostel Central Sump", 43.0, 24.0, 12.1, 6, "Running"),
        ("HOSTEL-LIFT-2", "Hostel C Passenger Lift 2", "Lift", "Hostels", "Hostel C Lobby", 39.0, 26.0, 10.5, 14, "Running"),
        # Administration Blocks (includes Chiller 2 severe thermal & overcurrent anomaly)
        ("CHILLER-2", "Central HVAC Chiller 2", "Chiller", "Administration Blocks", "Chiller 2 (Central Plant)", 41.0, 95.0, 90.2, 16, "Running (Overload)"),
        ("ADMIN-AC-01", "Admin Main Wing AC-01", "AC", "Administration Blocks", "Admin Block Ground Floor", 34.0, 28.0, 14.8, 42, "Running"),
        ("ADMIN-AC-02", "Server Room Precision AC", "AC", "Administration Blocks", "Admin Block Data Closet", 32.0, 24.0, 12.6, 2, "Running"),
        ("ADMIN-PUMP-1", "Condenser Circulation Pump 1", "Pump", "Administration Blocks", "Central Plant Room", 42.0, 22.0, 11.2, 6, "Running"),
        ("ADMIN-LIFT-1", "Admin Block Lift 1", "Lift", "Administration Blocks", "Admin Atrium", 38.0, 24.0, 8.9, 10, "Running"),
    ]

    records = []
    for eq_id, name, eq_type, zone, loc, rated_temp, rated_curr, kw, occ, state in assets:
        if eq_id == "LAB3-HVAC-01":
            temp_c = 25.4
            current_a = 45.8  # High draw vs 30 A rated while room occupancy = 0
        elif eq_id == "CHILLER-2":
            temp_c = 61.4  # Severe condenser/bearing temperature spike vs 41°C rated
            current_a = 142.5  # Overcurrent vs 95 A rated
        elif eq_id == "HOSTEL-B-HVAC":
            temp_c = 50.6  # Abnormal compressor overheat vs 34°C rated
            current_a = 58.9  # Abnormal current draw vs 34 A rated
        elif state == "Standby":
            temp_c = round(float(24.5 + rng.normal(0.0, 0.4)), 1)
            current_a = round(float(1.8 + rng.normal(0.0, 0.2)), 1)
        else:
            temp_c = round(float(rated_temp - 5.2 + rng.normal(0.0, 1.3)), 1)
            load_factor = 0.62 if eq_type != "Chiller" else 0.74
            current_a = round(float(rated_curr * load_factor + rng.normal(0.0, 1.4)), 1)

        records.append(
            {
                "equipment_id": eq_id,
                "equipment_name": name,
                "equipment_type": eq_type,
                "zone": zone,
                "location": loc,
                "operating_state": state,
                "room_occupancy": occ,
                "temperature_c": temp_c,
                "rated_temp_c": rated_temp,
                "current_a": current_a,
                "rated_current_a": rated_curr,
                "power_kw": kw,
                "temp_ratio": round(temp_c / rated_temp, 3),
                "current_ratio": round(current_a / rated_curr, 3),
            }
        )

    return pd.DataFrame(records)


def validate_and_load_csv(uploaded_file) -> Tuple[pd.DataFrame | None, str | None]:
    """Parse and validate a user-uploaded CSV into the CampusPulse schema."""
    try:
        raw_bytes = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else uploaded_file.read()
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        return None, f"Could not read CSV file: {exc}"

    if df.empty:
        return None, "Uploaded CSV is empty."

    df.columns = [str(c).strip().lower() for c in df.columns]

    if "timestamp" not in df.columns:
        return None, "CSV must include a 'timestamp' column (e.g., 2026-12-12 09:00:00)."

    if "energy_kwh" not in df.columns and "power_kw" not in df.columns:
        return None, "CSV must include either 'energy_kwh' or 'power_kw'."

    try:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="raise")
    except Exception:
        return None, "Invalid 'timestamp' format. Use ISO format such as YYYY-MM-DD HH:MM:SS."

    if "zone" not in df.columns:
        df["zone"] = "Classrooms"
    else:
        df["zone"] = df["zone"].astype(str).str.strip()

    if "power_kw" not in df.columns:
        df["energy_kwh"] = pd.to_numeric(df["energy_kwh"], errors="coerce")
        df["power_kw"] = df["energy_kwh"] * 4.0
    elif "energy_kwh" not in df.columns:
        df["power_kw"] = pd.to_numeric(df["power_kw"], errors="coerce")
        df["energy_kwh"] = df["power_kw"] * 0.25
    else:
        df["power_kw"] = pd.to_numeric(df["power_kw"], errors="coerce")
        df["energy_kwh"] = pd.to_numeric(df["energy_kwh"], errors="coerce")

    if df["energy_kwh"].isna().any() or df["power_kw"].isna().any():
        return None, "Numeric parsing failed in 'energy_kwh' or 'power_kw'. Check for non-numeric values."

    if (df["energy_kwh"] < 0).any() or (df["power_kw"] < 0).any():
        return None, "Negative energy or power values are not permitted."

    # Fill optional telemetry columns cleanly
    defaults = {
        "occupancy_count": 120,
        "occupancy_capacity": 600,
        "ambient_temp_c": 28.0,
        "hvac_kw": df["power_kw"] * 0.52,
        "lighting_kw": df["power_kw"] * 0.22,
        "equipment_kw": df["power_kw"] * 0.26,
        "equipment_temp_c": 31.0,
        "current_a": (df["power_kw"] * 1000.0) / (1.732 * 415.0 * 0.88),
        "baseline_kwh": df["energy_kwh"] * 1.13,
    }
    for col, fallback in defaults.items():
        if col not in df.columns:
            df[col] = fallback
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(fallback)

    if "occupancy_pct" not in df.columns:
        cap = df["occupancy_capacity"].replace(0, 1)
        df["occupancy_pct"] = (df["occupancy_count"] / cap * 100.0).clip(0.0, 100.0).round(1)

    if "cost_inr" not in df.columns:
        df["cost_inr"] = (df["energy_kwh"] * TARIFF_INR_PER_KWH).round(2)

    if len(df) < 96:
        return None, "Please upload at least 96 rows (24 hours of 15-minute intervals) for reliable forecasting."

    return df.sort_values(["timestamp", "zone"]).reset_index(drop=True), None
