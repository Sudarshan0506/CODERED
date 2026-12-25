# CampusPulse – Smart Campus Operations

Hackathon prototype for predicting and reducing electricity consumption across a college campus using machine learning and interactive energy simulations.

## Features
- **Operations Dashboard**: 24-hour energy consumption (kWh), estimated daily cost (₹8/kWh), savings vs baseline, active anomaly alerts, and zone-wise consumption charts.
- **24-Hour Energy Forecasting**: Trains a `RandomForestRegressor` on deterministic 15-minute campus telemetry and predicts the next 96 intervals (24 hours) with validation error metrics (MAE, RMSE, MAPE, R²).
- **Anomaly Detection**: Uses `IsolationForest` to detect zero-occupancy HVAC usage and abnormal equipment temperature/current readings, surfacing actionable alerts (including **Lab 3**, **Chiller 2**, and **Hostel B**).
- **Campus Zones**: Tracks occupancy, electricity consumption, and asset health across **Classrooms**, **Laboratories**, **Hostels**, and **Administration Blocks**.
- **What-If Savings Simulator**: Interactive HVAC setpoint slider (±4.0°C) calculating projected kWh and ₹ cost savings at ₹8/kWh with clear simulation labels.
- **Equipment Monitoring**: Simulated telemetry and Isolation Forest risk scores for AC units, Pumps, Chillers, and Lifts.
- **Data Management**: Sample CSV export and validated CSV upload for real-world meter data integration.

## Login Access
Access to the CampusPulse dashboard link is gated behind email-based PBKDF2-HMAC-SHA256 authentication (`src/auth.py`).

Default accounts:
- **Admin**: `facilities@campuspulse.edu` / `SmartGrid#9426`
- **Operations Engineer**: `operations@campuspulse.edu` / `CampusOps#7315`

Once signed in, open the **🔐 Access Settings** tab to change your login email, update your password, or manage authorized accounts (persisted in `.campuspulse_users.json`).

You can also override or add accounts at runtime using the `CAMPUSPULSE_AUTH_JSON` environment variable:
```powershell
$env:CAMPUSPULSE_AUTH_JSON = '{"lead@campuspulse.edu": {"password": "StrongPassword!1", "role": "Campus Energy Lead", "display_name": "Demo Lead"}}'
```

## Setup & Run

```powershell
cd CampusPulse
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

> **Note**: Built-in telemetry and what-if projections are clearly labeled as simulated data; no fake live sensor connections are used.
