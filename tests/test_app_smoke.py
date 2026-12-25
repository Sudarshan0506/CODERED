"""Streamlit AppTest smoke and interaction verification for CampusPulse."""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.anomaly_detection import detect_equipment_anomalies
from src.data_generator import generate_campus_timeseries, generate_equipment_telemetry
from src.forecasting import train_and_forecast
from src.simulator import simulate_hvac_setpoint


def run_smoke() -> None:
    t0 = time.perf_counter()
    df = generate_campus_timeseries(days=14, seed=42)
    fc = train_and_forecast(df, target_zone="All Campus", horizon_steps=96, n_estimators=120)
    equip_df = generate_equipment_telemetry(seed=42)
    _, alerts_df = detect_equipment_anomalies(equip_df, contamination=0.16)
    sim = simulate_hvac_setpoint(df, delta_temp_c=2.0)

    print(f"MODULE_PIPELINE_SECONDS: {time.perf_counter() - t0:.2f}s", flush=True)
    print("FORECAST_METRICS:", fc.metrics, flush=True)
    print("ALERT_LOCATIONS:", alerts_df["location"].tolist(), flush=True)
    print("ALERT_SEVERITIES:", alerts_df["severity"].tolist(), flush=True)
    print("SIM_PLUS_2C:", {k: sim[k] for k in ["new_setpoint_c", "saved_daily_kwh", "saved_daily_cost_inr", "savings_pct"]}, flush=True)

    from streamlit.testing.v1 import AppTest

    t1 = time.perf_counter()
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45)
    at.run()
    print(f"APPTEST_SECONDS: {time.perf_counter() - t1:.2f}s", flush=True)
    assert not at.exception, f"Streamlit raised exception(s): {at.exception}"
    assert not at.error, f"Streamlit rendered error(s): {at.error}"

    # Verify Login Gate blocks dashboard access until authenticated
    assert len(at.slider) == 0, "Dashboard widgets should not render before authentication"
    assert len(at.text_input) == 2, "Expected username and password inputs on login page"

    # Verify invalid / legacy 'admin' credentials fail cleanly
    at.text_input[0].set_value("admin")
    at.text_input[1].set_value("admin")
    at.button[0].click().run()
    assert len(at.error) == 1, "Expected invalid login error message"
    assert len(at.slider) == 0, "Dashboard must remain locked after failed login"

    # Verify valid email login unlocks the full CampusPulse dashboard
    at.text_input[0].set_value("facilities@campuspulse.edu")
    at.text_input[1].set_value("SmartGrid#9426")
    at.button[0].click().run()
    assert not at.exception, f"Streamlit raised exception(s) after login: {at.exception}"
    assert not at.error, f"Streamlit rendered error(s) after login: {at.error}"

    # Verify interactive slider & selectbox widgets actually work inside AppTest
    assert len(at.slider) >= 3, "Expected anomaly sensitivity, forecasting & What-If sliders"
    # Adjust the What-If setpoint slider (index 2: sidebar contamination=0, forecasting trees=1, what-if=2)
    at.slider[2].set_value(3.0).run()
    assert not at.exception, f"Exception after changing What-If slider: {at.exception}"

    # Verify Sign Out returns cleanly to Login Gate
    signout_btns = [b for b in at.button if "Sign Out" in b.label]
    assert len(signout_btns) == 1, "Expected Sign Out button in sidebar"
    signout_btns[0].click().run()
    assert len(at.slider) == 0, "Expected return to Login Gate after Sign Out"
    assert len(at.text_input) == 2, "Expected login inputs after Sign Out"
    print("APPTEST_AUTH_AND_INTERACTION_OK", flush=True)


if __name__ == "__main__":
    run_smoke()
