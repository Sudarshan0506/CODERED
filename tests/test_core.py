"""Automated unit and integration tests for CampusPulse core modules."""

from __future__ import annotations

import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.anomaly_detection import detect_equipment_anomalies, detect_timeseries_anomalies
from src.auth import (
    add_user_account,
    authenticate_user,
    hash_password,
    remove_user_account,
    update_user_credentials,
    verify_password,
)
from src.data_generator import (
    ZONES,
    generate_campus_timeseries,
    generate_equipment_telemetry,
    validate_and_load_csv,
)
from src.forecasting import train_and_forecast
from src.simulator import simulate_hvac_setpoint


def test_deterministic_data_generation() -> None:
    df1 = generate_campus_timeseries(days=7, seed=42)
    df2 = generate_campus_timeseries(days=7, seed=42)
    assert df1.equals(df2), "Simulated time series must be deterministic across calls."
    assert set(df1["zone"].unique()) == set(ZONES)
    assert len(df1) == 7 * 96 * len(ZONES)
    assert (df1["energy_kwh"] > 0).all()


def test_random_forest_forecasting() -> None:
    df = generate_campus_timeseries(days=10, seed=42)
    res = train_and_forecast(df, target_zone="All Campus", horizon_steps=96, n_estimators=60)
    assert len(res.future_df) == 96
    assert res.metrics["r2_score"] > 0.70, f"Expected strong R² score, got {res.metrics['r2_score']}"
    assert res.metrics["mae_kwh"] >= 0
    assert (res.future_df["predicted_kwh"] > 0).all()


def test_isolation_forest_anomalies() -> None:
    equip_df = generate_equipment_telemetry(seed=42)
    scored_df, alerts_df = detect_equipment_anomalies(equip_df, contamination=0.16)
    assert "anomaly_risk_score" in scored_df.columns
    assert not alerts_df.empty

    locations = " | ".join(alerts_df["location"].tolist())
    assert "Lab 3" in locations, f"Expected Lab 3 alert, got: {locations}"
    assert "Chiller 2" in locations, f"Expected Chiller 2 alert, got: {locations}"
    assert "Hostel B" in locations, f"Expected Hostel B alert, got: {locations}"

    ts_df = generate_campus_timeseries(days=7, seed=42)
    ts_scored = detect_timeseries_anomalies(ts_df)
    assert ts_scored["is_ts_anomaly"].sum() > 0


def test_whatif_simulator() -> None:
    df = generate_campus_timeseries(days=7, seed=42)
    sim_plus = simulate_hvac_setpoint(df, delta_temp_c=2.0)
    sim_minus = simulate_hvac_setpoint(df, delta_temp_c=-2.0)
    assert sim_plus["is_simulation"] is True
    assert sim_plus["saved_daily_kwh"] > 0
    assert abs(sim_plus["saved_daily_cost_inr"] - round(sim_plus["saved_daily_kwh"] * 8.0)) <= 5
    assert sim_minus["saved_daily_kwh"] < 0


def test_csv_validation() -> None:
    df = generate_campus_timeseries(days=3, seed=42)
    buf = io.BytesIO(df.to_csv(index=False).encode("utf-8"))
    parsed, err = validate_and_load_csv(buf)
    assert err is None
    assert parsed is not None
    assert len(parsed) == len(df)

    bad_buf = io.BytesIO(b"foo,bar\n1,2\n")
    parsed_bad, err_bad = validate_and_load_csv(bad_buf)
    assert parsed_bad is None
    assert err_bad is not None


def test_authentication() -> None:
    import json
    import os
    import tempfile

    digest = hash_password("SecretTest#99")
    assert verify_password("SecretTest#99", digest)
    assert not verify_password("wrong", digest)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_store = Path(tmpdir) / "users.json"

        # Old 'admin' credentials must be rejected
        ok_old, _, _ = authenticate_user("admin", "admin", store_path=tmp_store)
        assert not ok_old

        ok_admin, prof_admin, _ = authenticate_user(
            "facilities@campuspulse.edu", "SmartGrid#9426", store_path=tmp_store
        )
        assert ok_admin and prof_admin is not None
        assert prof_admin["role"] == "Campus Energy Admin"
        assert prof_admin["email"] == "facilities@campuspulse.edu"

        ok_op, prof_op, _ = authenticate_user(
            "operations@campuspulse.edu", "CampusOps#7315", store_path=tmp_store
        )
        assert ok_op and prof_op is not None

        # Update email and password persistently
        ok_upd, prof_upd, _ = update_user_credentials(
            current_email="operations@campuspulse.edu",
            current_password="CampusOps#7315",
            new_email="ops.lead@campuspulse.edu",
            new_password="NewStrongPassword#99",
            store_path=tmp_store,
        )
        assert ok_upd and prof_upd is not None and prof_upd["email"] == "ops.lead@campuspulse.edu"

        ok_new, _, _ = authenticate_user(
            "ops.lead@campuspulse.edu", "NewStrongPassword#99", store_path=tmp_store
        )
        assert ok_new

        # Add & remove account
        ok_add, _ = add_user_account(
            "analyst@campuspulse.edu", "AnalystPass#2026", "Viewer", "Analyst", store_path=tmp_store
        )
        assert ok_add
        ok_rem, _ = remove_user_account(
            "analyst@campuspulse.edu", acting_email="facilities@campuspulse.edu", store_path=tmp_store
        )
        assert ok_rem

        os.environ["CAMPUSPULSE_AUTH_JSON"] = json.dumps(
            {
                "judge@campuspulse.edu": {
                    "password": "JudgePass!2026",
                    "role": "Hackathon Judge",
                    "display_name": "Panel Judge",
                }
            }
        )
        try:
            ok_env, prof_env, _ = authenticate_user(
                "judge@campuspulse.edu", "JudgePass!2026", store_path=tmp_store
            )
            assert ok_env and prof_env is not None
            assert prof_env["role"] == "Hackathon Judge"
        finally:
            os.environ.pop("CAMPUSPULSE_AUTH_JSON", None)


if __name__ == "__main__":
    test_deterministic_data_generation()
    test_random_forest_forecasting()
    test_isolation_forest_anomalies()
    test_whatif_simulator()
    test_csv_validation()
    test_authentication()
    print("ALL CORE TESTS PASSED SUCCESSFULLY")
