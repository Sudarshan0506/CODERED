"""Isolation Forest anomaly detection for equipment telemetry & 15-min campus data."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


def _normalize_risk_scores(raw_decision_scores: np.ndarray) -> np.ndarray:
    """Convert IsolationForest decision_function scores into a 0-100 risk score."""
    # Lower decision_function means more anomalous. Invert and scale cleanly.
    inverted = -raw_decision_scores
    min_v = float(inverted.min())
    max_v = float(inverted.max())
    if max_v - min_v < 1e-6:
        return np.full_like(inverted, 20.0, dtype=float)
    scaled = (inverted - min_v) / (max_v - min_v)
    return np.round(np.clip(scaled * 92.0 + 6.0, 5.0, 99.0), 1)


def detect_equipment_anomalies(
    equip_df: pd.DataFrame,
    contamination: float = 0.16,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run Isolation Forest on equipment telemetry and generate prioritized alerts."""
    df = equip_df.copy()
    df["is_unoccupied_running"] = (
        (df["room_occupancy"] <= 2) & (df["operating_state"].str.contains("Running", case=False, na=False))
    ).astype(float)
    df["kw_per_occupant"] = df["power_kw"] / (df["room_occupancy"].clip(lower=0) + 1.0)
    df["temp_excess_c"] = (df["temperature_c"] - df["rated_temp_c"]).clip(lower=0.0)
    df["current_excess_a"] = (df["current_a"] - df["rated_current_a"]).clip(lower=0.0)

    feature_cols = [
        "temp_ratio",
        "current_ratio",
        "power_kw",
        "is_unoccupied_running",
        "kw_per_occupant",
        "temp_excess_c",
        "current_excess_a",
    ]

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(df[feature_cols].to_numpy(dtype=float))

    iso = IsolationForest(
        n_estimators=160,
        contamination=contamination,
        random_state=42,
    )
    preds = iso.fit_predict(x_scaled)
    raw_scores = iso.decision_function(x_scaled)

    df["anomaly_risk_score"] = _normalize_risk_scores(raw_scores)
    df["iso_flag"] = preds == -1
    df["is_anomaly"] = (
        df["iso_flag"]
        | (df["temp_ratio"] >= 1.25)
        | (df["current_ratio"] >= 1.25)
        | ((df["room_occupancy"] == 0) & (df["operating_state"].str.contains("Running", case=False, na=False)) & (df["power_kw"] >= 15.0))
    )

    health_labels = []
    for _, row in df.iterrows():
        if row["is_anomaly"] and (row["anomaly_risk_score"] >= 75 or row["temp_ratio"] >= 1.35 or row["current_ratio"] >= 1.35):
            health_labels.append("Critical")
        elif row["is_anomaly"] or row["anomaly_risk_score"] >= 62:
            health_labels.append("Warning")
        else:
            health_labels.append("Healthy")
    df["health_status"] = health_labels

    # Build actionable alerts for flagged anomalies
    alerts = []
    anomalous_rows = df[df["is_anomaly"]].sort_values("anomaly_risk_score", ascending=False)
    for idx, (_, row) in enumerate(anomalous_rows.iterrows(), start=1):
        occ = int(row["room_occupancy"])
        t_ratio = float(row["temp_ratio"])
        c_ratio = float(row["current_ratio"])

        if occ == 0 and "Running" in str(row["operating_state"]):
            issue_type = "Zero-Occupancy HVAC Operation"
            severity = "High" if row["power_kw"] >= 20 else "Medium"
            finding = (
                f"{row['equipment_name']} drawing {row['power_kw']:.1f} kW "
                f"({row['current_a']:.1f} A vs {row['rated_current_a']:.0f} A rated) with 0 occupants detected."
            )
            action = (
                f"Trigger BMS auto-standby or occupancy-interlock relay in {row['location']}; "
                "verify PIR/CO2 occupancy sensor calibration."
            )
            waste_kwh_day = round(float(row["power_kw"]) * 8.0, 1)
        elif t_ratio >= 1.30 and c_ratio >= 1.30:
            issue_type = "Thermal & Overcurrent Anomaly"
            severity = "Critical"
            finding = (
                f"Equipment temperature at {row['temperature_c']:.1f}°C (rated {row['rated_temp_c']:.0f}°C) "
                f"and current at {row['current_a']:.1f} A (rated {row['rated_current_a']:.0f} A)."
            )
            action = (
                f"Inspect {row['equipment_name']} condenser coils, refrigerant pressure, and motor bearings immediately; "
                "shift cooling load to backup unit."
            )
            waste_kwh_day = round(float(row["power_kw"]) * 0.28 * 14.0, 1)
        elif occ <= 3 and (t_ratio >= 1.15 or c_ratio >= 1.15):
            issue_type = "Low-Occupancy Thermal/Current Surge"
            severity = "High"
            finding = (
                f"Unusual {row['temperature_c']:.1f}°C temp & {row['current_a']:.1f} A draw "
                f"with minimal occupancy ({occ} occupants)."
            )
            action = (
                f"Audit compressor/fan belt drag in {row['location']} and enforce scheduled setback mode "
                "during low-occupancy periods."
            )
            waste_kwh_day = round(float(row["power_kw"]) * 0.35 * 10.0, 1)
        else:
            issue_type = "Statistical Telemetry Deviation"
            severity = "Medium"
            finding = (
                f"Isolation Forest flagged abnormal operating signature "
                f"(Temp {row['temperature_c']:.1f}°C, Current {row['current_a']:.1f} A)."
            )
            action = f"Schedule preventive inspection for {row['equipment_name']} during next maintenance window."
            waste_kwh_day = round(float(row["power_kw"]) * 0.15 * 8.0, 1)

        alerts.append(
            {
                "alert_id": f"ALT-{100 + idx}",
                "severity": severity,
                "issue_type": issue_type,
                "location": row["location"],
                "zone": row["zone"],
                "equipment_id": row["equipment_id"],
                "equipment_name": row["equipment_name"],
                "anomaly_score": float(row["anomaly_risk_score"]),
                "finding": finding,
                "recommended_action": action,
                "est_recoverable_kwh_day": waste_kwh_day,
            }
        )

    alerts_df = pd.DataFrame(alerts)
    return df, alerts_df


def detect_timeseries_anomalies(
    df: pd.DataFrame,
    contamination: float = 0.025,
) -> pd.DataFrame:
    """Run Isolation Forest per zone on 15-minute operational intervals."""
    results = []
    feature_cols = [
        "hvac_kw",
        "power_kw",
        "occupancy_pct",
        "equipment_temp_c",
        "current_a",
        "hvac_per_occ",
        "hour_of_day",
    ]

    for _, zone_df in df.groupby("zone"):
        z = zone_df.copy()
        z["hvac_per_occ"] = z["hvac_kw"] / (z["occupancy_pct"] + 2.0)
        z["hour_of_day"] = z["timestamp"].dt.hour + z["timestamp"].dt.minute / 60.0

        scaler = StandardScaler()
        x_scaled = scaler.fit_transform(z[feature_cols].to_numpy(dtype=float))

        iso = IsolationForest(
            n_estimators=120,
            contamination=contamination,
            random_state=42,
        )
        preds = iso.fit_predict(x_scaled)
        scores = iso.decision_function(x_scaled)

        z["ts_risk_score"] = _normalize_risk_scores(scores)
        z["is_ts_anomaly"] = (preds == -1) | ((z["occupancy_pct"] <= 1.0) & (z["hvac_kw"] >= 35.0))

        reasons = []
        for _, r in z.iterrows():
            if not r["is_ts_anomaly"]:
                reasons.append("Normal")
            elif r["occupancy_pct"] <= 2.0 and r["hvac_kw"] >= 30.0:
                reasons.append("HVAC active during zero/near-zero occupancy")
            elif r["equipment_temp_c"] >= 42.0:
                reasons.append("Elevated equipment thermal & current draw")
            else:
                reasons.append("Off-pattern load spike detected")
        z["anomaly_reason"] = reasons
        results.append(z)

    return pd.concat(results, ignore_index=True).sort_values(["timestamp", "zone"]).reset_index(drop=True)
