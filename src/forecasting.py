"""Random Forest 24-hour energy forecasting module."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


@dataclass
class ForecastResult:
    """Container for Random Forest validation results and 24h ahead predictions."""

    target_zone: str
    validation_df: pd.DataFrame
    future_df: pd.DataFrame
    metrics: Dict[str, float]
    feature_importance_df: pd.DataFrame


def _aggregate_series(df: pd.DataFrame, target_zone: str) -> pd.DataFrame:
    """Aggregate campus 15-minute data for All Campus or a specific zone."""
    if target_zone != "All Campus":
        filtered = df[df["zone"] == target_zone].copy()
        if filtered.empty:
            raise ValueError(f"No records found for zone '{target_zone}'.")
        agg = (
            filtered.groupby("timestamp", as_index=False)
            .agg(
                energy_kwh=("energy_kwh", "sum"),
                power_kw=("power_kw", "sum"),
                hvac_kw=("hvac_kw", "sum"),
                ambient_temp_c=("ambient_temp_c", "mean"),
                occupancy_pct=("occupancy_pct", "mean"),
            )
            .sort_values("timestamp")
            .reset_index(drop=True)
        )
    else:
        agg = (
            df.groupby("timestamp", as_index=False)
            .agg(
                energy_kwh=("energy_kwh", "sum"),
                power_kw=("power_kw", "sum"),
                hvac_kw=("hvac_kw", "sum"),
                ambient_temp_c=("ambient_temp_c", "mean"),
                occupancy_pct=("occupancy_pct", "mean"),
            )
            .sort_values("timestamp")
            .reset_index(drop=True)
        )
    return agg


FEATURE_COLS = [
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
    "ambient_temp_c",
    "occupancy_pct",
    "lag_96",
    "rolling_mean_24h",
    "rolling_std_24h",
]


def _engineer_features(series_df: pd.DataFrame) -> pd.DataFrame:
    """Create calendar, weather, occupancy, and lag features for 15-min series."""
    feat = series_df.copy()
    ts = feat["timestamp"]
    hour_frac = ts.dt.hour + ts.dt.minute / 60.0
    dow = ts.dt.dayofweek

    feat["hour_sin"] = np.sin(2 * np.pi * hour_frac / 24.0)
    feat["hour_cos"] = np.cos(2 * np.pi * hour_frac / 24.0)
    feat["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    feat["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    feat["is_weekend"] = (dow >= 5).astype(float)

    feat["lag_96"] = feat["energy_kwh"].shift(96)
    feat["rolling_mean_24h"] = feat["energy_kwh"].shift(1).rolling(96, min_periods=12).mean()
    feat["rolling_std_24h"] = feat["energy_kwh"].shift(1).rolling(96, min_periods=12).std().fillna(0.0)

    # Backfill initial window cleanly for smaller uploaded datasets
    feat["lag_96"] = feat["lag_96"].bfill().fillna(feat["energy_kwh"].mean())
    feat["rolling_mean_24h"] = feat["rolling_mean_24h"].bfill().fillna(feat["energy_kwh"].mean())
    return feat


def train_and_forecast(
    df: pd.DataFrame,
    target_zone: str = "All Campus",
    horizon_steps: int = 96,
    n_estimators: int = 120,
) -> ForecastResult:
    """Train a Random Forest regressor, evaluate last 24h, and forecast next 24h."""
    agg = _aggregate_series(df, target_zone)
    if len(agg) < 96:
        raise ValueError("Need at least 96 intervals (24 hours) to train and validate the forecast model.")

    feat_df = _engineer_features(agg)

    # Skip initial warm-up rows where lag_96 isn't genuine if dataset is >= 3 days
    start_idx = 96 if len(feat_df) >= 288 else 0
    model_df = feat_df.iloc[start_idx:].reset_index(drop=True)

    val_size = min(96, max(24, len(model_df) // 5))
    train_df = model_df.iloc[:-val_size]
    val_df = model_df.iloc[-val_size:].copy()

    rf = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=16,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=1,
    )
    rf.fit(train_df[FEATURE_COLS], train_df["energy_kwh"])

    # Validation predictions + tree uncertainty
    val_preds = rf.predict(val_df[FEATURE_COLS])
    tree_preds_val = np.array([tree.predict(val_df[FEATURE_COLS].to_numpy()) for tree in rf.estimators_])
    val_std = tree_preds_val.std(axis=0)

    val_df["predicted_kwh"] = np.clip(val_preds, 0.0, None)
    val_df["lower_kwh"] = np.clip(val_preds - 1.645 * val_std, 0.0, None)
    val_df["upper_kwh"] = np.clip(val_preds + 1.645 * val_std, 0.0, None)

    actual = val_df["energy_kwh"].to_numpy()
    pred = val_df["predicted_kwh"].to_numpy()
    mae = float(mean_absolute_error(actual, pred))
    rmse = float(np.sqrt(mean_squared_error(actual, pred)))
    safe_actual = np.where(actual > 1e-3, actual, 1e-3)
    mape = float(np.mean(np.abs((actual - pred) / safe_actual)) * 100.0)
    r2 = float(r2_score(actual, pred))

    # Refit on full available history for the sharpest next-24h forecast
    rf_full = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=16,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=1,
    )
    rf_full.fit(model_df[FEATURE_COLS], model_df["energy_kwh"])

    # Build lookup profile by (is_weekend, time_of_day_slot) for realistic future ambient & occupancy
    hist_profile = agg.copy()
    hist_profile["slot"] = hist_profile["timestamp"].dt.hour * 4 + hist_profile["timestamp"].dt.minute // 15
    hist_profile["is_weekend"] = (hist_profile["timestamp"].dt.dayofweek >= 5).astype(int)
    slot_means = hist_profile.groupby(["is_weekend", "slot"], as_index=False)[
        ["ambient_temp_c", "occupancy_pct"]
    ].mean()
    slot_lookup = {
        (int(row["is_weekend"]), int(row["slot"])): (float(row["ambient_temp_c"]), float(row["occupancy_pct"]))
        for _, row in slot_means.iterrows()
    }
    fallback_temp = float(agg["ambient_temp_c"].mean())
    fallback_occ = float(agg["occupancy_pct"].mean())

    last_ts = agg["timestamp"].iloc[-1]
    history_energy = list(agg["energy_kwh"].to_numpy())

    future_rows = []
    for step in range(1, horizon_steps + 1):
        next_ts = last_ts + pd.Timedelta(minutes=15 * step)
        hour_frac = next_ts.hour + next_ts.minute / 60.0
        dow = next_ts.dayofweek
        is_wknd = 1 if dow >= 5 else 0
        slot = next_ts.hour * 4 + next_ts.minute // 15

        amb_temp, occ_pct = slot_lookup.get((is_wknd, slot), (fallback_temp, fallback_occ))
        lag_96_val = history_energy[-96] if len(history_energy) >= 96 else float(np.mean(history_energy))
        recent_window = history_energy[-96:] if len(history_energy) >= 96 else history_energy
        roll_mean = float(np.mean(recent_window))
        roll_std = float(np.std(recent_window))

        x_row = np.array(
            [
                [
                    np.sin(2 * np.pi * hour_frac / 24.0),
                    np.cos(2 * np.pi * hour_frac / 24.0),
                    np.sin(2 * np.pi * dow / 7.0),
                    np.cos(2 * np.pi * dow / 7.0),
                    float(is_wknd),
                    amb_temp,
                    occ_pct,
                    lag_96_val,
                    roll_mean,
                    roll_std,
                ]
            ]
        )

        tree_preds = np.array([tree.predict(x_row)[0] for tree in rf_full.estimators_])
        mean_pred = float(np.clip(tree_preds.mean(), 0.0, None))
        std_pred = float(tree_preds.std())

        history_energy.append(mean_pred)
        future_rows.append(
            {
                "timestamp": next_ts,
                "predicted_kwh": round(mean_pred, 3),
                "predicted_kw": round(mean_pred * 4.0, 2),
                "lower_kwh": round(max(0.0, mean_pred - 1.645 * std_pred), 3),
                "upper_kwh": round(mean_pred + 1.645 * std_pred, 3),
                "projected_ambient_temp_c": round(amb_temp, 2),
                "projected_occupancy_pct": round(occ_pct, 1),
            }
        )

    future_df = pd.DataFrame(future_rows)

    importance_labels = {
        "hour_sin": "Time of Day (sin)",
        "hour_cos": "Time of Day (cos)",
        "dow_sin": "Day of Week (sin)",
        "dow_cos": "Day of Week (cos)",
        "is_weekend": "Weekend Flag",
        "ambient_temp_c": "Ambient Temp (°C)",
        "occupancy_pct": "Zone Occupancy (%)",
        "lag_96": "Same Time Yesterday (24h Lag)",
        "rolling_mean_24h": "24h Rolling Mean",
        "rolling_std_24h": "24h Rolling Volatility",
    }
    feature_importance_df = (
        pd.DataFrame(
            {
                "feature": [importance_labels.get(c, c) for c in FEATURE_COLS],
                "importance": rf_full.feature_importances_,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    metrics = {
        "mae_kwh": round(mae, 2),
        "rmse_kwh": round(rmse, 2),
        "mape_pct": round(mape, 2),
        "r2_score": round(r2, 4),
        "next_24h_total_kwh": round(float(future_df["predicted_kwh"].sum()), 1),
        "next_24h_peak_kw": round(float(future_df["predicted_kw"].max()), 1),
    }

    return ForecastResult(
        target_zone=target_zone,
        validation_df=val_df[["timestamp", "energy_kwh", "predicted_kwh", "lower_kwh", "upper_kwh"]],
        future_df=future_df,
        metrics=metrics,
        feature_importance_df=feature_importance_df,
    )
