"""
OLA/Uber Fare Estimator - Streamlit Web App
=============================================
Uses OpenStreetMap + Leaflet.js (no API key) for the map, and OSRM's free
public routing server for real road distance (falls back to straight-line
"haversine" distance automatically if OSRM is unreachable, e.g. no internet).

Run:
    streamlit run app.py

Requires the trained models in /models (run train_model.py first, or open
Ola_Fare_Estimator_Colab.ipynb in Colab, which does the same thing).
"""

import json
import math
import sqlite3
from datetime import datetime, date, time as dtime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components
import plotly.express as px
import plotly.graph_objects as go

from fare_formula import (
    fare_breakdown, traffic_level, TRAFFIC_MULTIPLIER, VEHICLE_PRICING,
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
DB_PATH = BASE_DIR / "trip_history.db"

st.set_page_config(page_title="OLA Fare Estimator", page_icon="🚕", layout="wide")

# ---------------------------------------------------------------- resources
@st.cache_resource
def load_models():
    lr = joblib.load(MODEL_DIR / "linear_regression.joblib")
    rf = joblib.load(MODEL_DIR / "random_forest.joblib")
    with open(MODEL_DIR / "stats.json") as f:
        stats = json.load(f)
    return lr, rf, stats


@st.cache_data
def load_locations():
    with open(BASE_DIR / "locations.json") as f:
        return json.load(f)


def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS trip_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            pickup TEXT,
            drop_loc TEXT,
            distance_km REAL,
            vehicle_type TEXT,
            traffic_level TEXT,
            predicted_fare REAL,
            confidence REAL
        )
    """)
    conn.commit()
    return conn


lr_model, rf_model, DATA_STATS = load_models()
LOCATIONS = load_locations()
db_conn = init_db()

# ---------------------------------------------------------------- helpers
def haversine_km(p1, p2):
    lat1, lon1 = p1
    lat2, lon2 = p2
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def get_route(p1, p2, timeout=4):
    """Real road route + distance via OSRM's free public demo server.
    Falls back to a straight line + haversine distance if unreachable."""
    lat1, lon1 = p1
    lat2, lon2 = p2
    url = (f"https://router.project-osrm.org/route/v1/driving/"
           f"{lon1},{lat1};{lon2},{lat2}?overview=full&geometries=geojson")
    try:
        r = requests.get(url, timeout=timeout)
        r.raise_for_status()
        data = r.json()
        route = data["routes"][0]
        coords = [[c[1], c[0]] for c in route["geometry"]["coordinates"]]  # -> [lat, lon]
        distance_km = route["distance"] / 1000.0
        return coords, round(distance_km, 2), "OSRM road route"
    except Exception:
        distance_km = haversine_km(p1, p2)
        return [list(p1), list(p2)], round(distance_km, 2), "straight-line estimate (offline)"


def predict_fare(distance_km, hour, day_of_week, vehicle_type):
    is_weekend = int(day_of_week in (5, 6))
    traffic = traffic_level(hour)
    X = pd.DataFrame([{
        "Ride_Distance": distance_km, "Hour": hour, "DayOfWeek": day_of_week,
        "IsWeekend": is_weekend, "Traffic_Level": traffic, "Vehicle_Type": vehicle_type,
    }])

    floor = VEHICLE_PRICING[vehicle_type]["base"]

    lr_pred = max(floor, float(lr_model.predict(X)[0]))

    # Confidence from variance ACROSS THE RANDOM FOREST'S INDIVIDUAL TREES
    pre = rf_model.named_steps["pre"]
    X_t = pre.transform(X)
    tree_preds = np.array([t.predict(X_t)[0] for t in rf_model.named_steps["model"].estimators_])
    tree_preds = np.clip(tree_preds, floor, None)
    rf_pred = float(tree_preds.mean())
    rf_std = float(tree_preds.std())

    # Random Forest (R2 ~0.99) is far more reliable than Linear Regression (R2 ~0.86)
    # here, especially at the extremes (LR extrapolates badly for cheap/short/off-peak
    # trips), so it gets more weight in the blended estimate.
    final_pred = max(floor, 0.25 * lr_pred + 0.75 * rf_pred)
    spread = abs(lr_pred - rf_pred) + rf_std
    cov = spread / max(final_pred, 1) * 100  # coefficient-of-variation-ish
    confidence = max(55, min(99, 100 - cov * 2.2))

    low = max(floor, round(final_pred - spread * 1.3, 2))
    high = round(final_pred + spread * 1.3, 2)

    return {
        "fare": round(final_pred, 2),
        "low": low,
        "high": high,
        "confidence": round(confidence, 1),
        "lr_pred": round(lr_pred, 2),
        "rf_pred": round(rf_pred, 2),
        "traffic": traffic,
    }


def leaflet_map_html(pickup_name, pickup_ll, drop_name, drop_ll, route_coords, height=430):
    route_js = json.dumps(route_coords)
    center_lat = (pickup_ll[0] + drop_ll[0]) / 2
    center_lon = (pickup_ll[1] + drop_ll[1]) / 2
    html = f"""
    <div id="map" style="width:100%;height:{height}px;border-radius:12px;"></div>
    <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
    <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
    <script>
        var map = L.map('map').setView([{center_lat}, {center_lon}], 12);
        L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{
            attribution: '&copy; OpenStreetMap contributors'
        }}).addTo(map);

        var pickupIcon = L.divIcon({{className: '', html: '<div style="background:#22c55e;width:16px;height:16px;border-radius:50%;border:3px solid white;box-shadow:0 0 4px rgba(0,0,0,.5)"></div>'}});
        var dropIcon = L.divIcon({{className: '', html: '<div style="background:#ef4444;width:16px;height:16px;border-radius:50%;border:3px solid white;box-shadow:0 0 4px rgba(0,0,0,.5)"></div>'}});

        L.marker([{pickup_ll[0]}, {pickup_ll[1]}], {{icon: pickupIcon}}).addTo(map).bindPopup("Pickup: {pickup_name}");
        L.marker([{drop_ll[0]}, {drop_ll[1]}], {{icon: dropIcon}}).addTo(map).bindPopup("Drop: {drop_name}");

        var route = {route_js};
        var line = L.polyline(route, {{color: '#3b82f6', weight: 5, opacity: 0.8}}).addTo(map);
        map.fitBounds(line.getBounds(), {{padding: [30, 30]}});
    </script>
    """
    return html


def log_trip(pickup, drop, distance_km, vehicle_type, traffic, fare, confidence):
    db_conn.execute(
        "INSERT INTO trip_history (timestamp, pickup, drop_loc, distance_km, vehicle_type, "
        "traffic_level, predicted_fare, confidence) VALUES (?,?,?,?,?,?,?,?)",
        (datetime.now().isoformat(timespec="seconds"), pickup, drop, distance_km,
         vehicle_type, traffic, fare, confidence)
    )
    db_conn.commit()


def carbon_estimate(distance_km, vehicle_type):
    # approx gCO2/km (India avg): bikes lowest, SUVs highest, vs a private-car baseline
    factors = {
        "Bike": 30, "eBike": 5, "Auto": 65, "Mini": 120,
        "Prime Sedan": 145, "Prime Plus": 155, "Prime SUV": 190,
    }
    private_car_factor = 180
    ride_emission = factors.get(vehicle_type, 120) * distance_km
    car_emission = private_car_factor * distance_km
    saved = max(0, car_emission - ride_emission)
    return round(ride_emission, 1), round(saved, 1)


# ================================================================== UI
st.title("🚕 OLA Fare Estimator")
st.caption("Distance • Time • Traffic based fare prediction — OpenStreetMap + Leaflet, scikit-learn")

with st.sidebar:
    st.header("Trip Details")
    loc_names = sorted(LOCATIONS.keys())
    pickup_name = st.selectbox("Pickup location", loc_names, index=loc_names.index("Koramangala"))
    drop_name = st.selectbox("Drop location", loc_names, index=loc_names.index("Whitefield"))

    vehicle_type = st.selectbox("Vehicle type", list(VEHICLE_PRICING.keys()))

    trip_date = st.date_input("Date", value=date.today())
    trip_time = st.time_input("Time", value=dtime(18, 30))

    weather = st.selectbox("Weather (optional)", ["Normal", "Rain", "Sunny"])

    go_btn = st.button("🔍 Estimate Fare", use_container_width=True, type="primary")

if pickup_name == drop_name:
    st.warning("Pickup and drop location are the same — pick two different areas.")
    st.stop()

pickup_ll = tuple(LOCATIONS[pickup_name])
drop_ll = tuple(LOCATIONS[drop_name])
hour = trip_time.hour
day_of_week = trip_date.weekday()
is_weekend = day_of_week in (5, 6)

route_coords, distance_km, route_source = get_route(pickup_ll, drop_ll)

col_map, col_result = st.columns([1.3, 1])

with col_map:
    st.subheader("📍 Route")
    components.html(
        leaflet_map_html(pickup_name, pickup_ll, drop_name, drop_ll, route_coords),
        height=440,
    )
    st.caption(f"Distance: **{distance_km} km**  ·  Source: {route_source}")

with col_result:
    st.subheader("💰 Fare Estimate")
    result = predict_fare(distance_km, hour, day_of_week, vehicle_type)
    bd = fare_breakdown(distance_km, hour, is_weekend, vehicle_type, weather)

    st.metric("Estimated Fare", f"₹{result['fare']}")
    st.progress(result["confidence"] / 100)
    st.write(f"**Confidence level:** {result['confidence']}%")
    st.write(f"**Expected range:** ₹{result['low']} – ₹{result['high']}")

    traffic_emoji = {"Low": "🟢", "Medium": "🟡", "High": "🔴"}
    st.write(f"**Traffic:** {traffic_emoji[result['traffic']]} {result['traffic']}  "
             f"·  **Est. duration:** {bd['duration_min']} min")

    with st.expander("Model breakdown (Linear Regression vs Random Forest)"):
        st.write(f"Linear Regression: ₹{result['lr_pred']}")
        st.write(f"Random Forest (avg of {len(rf_model.named_steps['model'].estimators_)} trees): ₹{result['rf_pred']}")
        st.caption("Confidence is derived from how much the models (and the "
                   "Random Forest's individual trees) agree with each other.")

    if go_btn:
        log_trip(pickup_name, drop_name, distance_km, vehicle_type,
                  result["traffic"], result["fare"], result["confidence"])
        st.success("Trip logged to history ✔️")

st.divider()

# ------------------------------------------------------------ fare breakdown
st.subheader("🧾 Fare Breakdown")
b1, b2, b3, b4, b5, b6 = st.columns(6)
b1.metric("Base Fare", f"₹{bd['base_fare']}")
b2.metric("Distance", f"₹{bd['distance_charge']}")
b3.metric("Time", f"₹{bd['time_charge']}")
b4.metric("Traffic Surge", f"₹{bd['traffic_charge']}")
b5.metric("Service Fee", f"₹{bd['service_fee']}")
b6.metric("Tax", f"₹{bd['tax']}")
if bd["weekend_night_surge"] > 0:
    st.info(f"🌙 Weekend night surge applied: +₹{bd['weekend_night_surge']}")
if bd["weather_charge"] > 0:
    st.info(f"🌧️ Weather surcharge applied: +₹{bd['weather_charge']}")

st.divider()

# ------------------------------------------------------------ best time to travel
st.subheader("⏱️ Best Time to Travel")
hours = list(range(24))
hour_fares = [fare_breakdown(distance_km, h, is_weekend, vehicle_type, weather)["total_fare"] for h in hours]
cheapest_hour = hours[int(np.argmin(hour_fares))]
current_fare = hour_fares[hour]
cheapest_fare = hour_fares[cheapest_hour]

c1, c2 = st.columns([1, 1.4])
with c1:
    st.write(f"**Current time ({hour:02d}:00):** {traffic_emoji[traffic_level(hour)]} "
              f"{traffic_level(hour)} traffic → ₹{round(current_fare)}")
    st.write(f"**Cheapest window:** {cheapest_hour:02d}:00 → ₹{round(cheapest_fare)}")
    if current_fare - cheapest_fare > 15:
        st.success(f"💡 Suggestion: travel around {cheapest_hour:02d}:00 to save "
                   f"~₹{round(current_fare - cheapest_fare)}")
    else:
        st.success("💡 You're already near the best price window for today.")
with c2:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hours, y=hour_fares, mode="lines+markers",
                              line=dict(color="#3b82f6")))
    fig.add_vline(x=hour, line_dash="dash", line_color="green", annotation_text="now")
    fig.update_layout(title="Fare Trend by Hour of Day", xaxis_title="Hour",
                       yaxis_title="Fare (₹)", height=280, margin=dict(t=40, b=10, l=10, r=10))
    st.plotly_chart(fig, use_container_width=True)

st.divider()

# ------------------------------------------------------------ platform comparison
st.subheader("⚖️ Platform Comparison (demo)")
st.caption("Simulated for demo purposes — dataset only contains one platform's bookings, "
           "so a small pricing-rule offset models a rival platform's rates.")
ola_fare = result["fare"]
uber_fare = round(ola_fare * np.random.default_rng(hash((pickup_name, drop_name, hour)) % 2**32)
                   .uniform(0.92, 1.10), 0)
cheaper = "Ola" if ola_fare <= uber_fare else "Uber"
savings = abs(ola_fare - uber_fare)
pc1, pc2, pc3 = st.columns(3)
pc1.metric("Ola (model)", f"₹{ola_fare}")
pc2.metric("Uber (simulated)", f"₹{uber_fare}")
pc3.metric("Recommendation", f"Choose {cheaper}", f"save ₹{round(savings)}")

st.divider()

# ------------------------------------------------------------ carbon footprint
st.subheader("🌱 Carbon Footprint")
ride_co2, saved_co2 = carbon_estimate(distance_km, vehicle_type)
cc1, cc2 = st.columns(2)
cc1.metric("Estimated CO₂ for this ride", f"{ride_co2} g")
cc2.metric("CO₂ saved vs private car", f"{saved_co2} g")

st.divider()

# ------------------------------------------------------------ trip history dashboard
st.subheader("📊 Trip History Dashboard")
hist = pd.read_sql_query("SELECT * FROM trip_history ORDER BY id DESC", db_conn)

if hist.empty:
    st.info("No trips logged yet — click **Estimate Fare** above to start building history.")
else:
    h1, h2, h3, h4 = st.columns(4)
    h1.metric("Total Trips", len(hist))
    h2.metric("Avg Fare", f"₹{round(hist['predicted_fare'].mean())}")
    h3.metric("Highest Fare", f"₹{round(hist['predicted_fare'].max())}")
    h4.metric("Lowest Fare", f"₹{round(hist['predicted_fare'].min())}")

    g1, g2 = st.columns(2)
    with g1:
        fig1 = px.histogram(hist, x="vehicle_type", y="predicted_fare", histfunc="avg",
                             title="Avg Fare by Vehicle Type", color="vehicle_type")
        fig1.update_layout(height=320, showlegend=False)
        st.plotly_chart(fig1, use_container_width=True)
    with g2:
        fig2 = px.pie(hist, names="traffic_level", title="Trips by Traffic Level")
        fig2.update_layout(height=320)
        st.plotly_chart(fig2, use_container_width=True)

    st.dataframe(hist.drop(columns=["id"]), use_container_width=True, hide_index=True)

    if st.button("🗑️ Clear history"):
        db_conn.execute("DELETE FROM trip_history")
        db_conn.commit()
        st.rerun()

st.divider()
with st.expander("ℹ️ About this project / data notes"):
    st.markdown(f"""
- Trained on **{DATA_STATS.get('avg_distance', '—')} km** avg trip distance from your
  `Bookings-100000-Rows.xlsx` dataset (successful rides only).
- **Important:** the dataset's own `Booking_Value` column was found to have ~0 correlation
  with distance/time/vehicle type — it isn't a learnable signal. So the fare target used to
  train the ML models is generated from a realistic Ola/Uber-style pricing formula
  (base fare + per-km + per-min + traffic surge) applied to the dataset's real trip
  distance/time/vehicle mix. See `fare_formula.py` for the full formula.
- Traffic level is **derived from hour-of-day** (rush-hour heuristic), not live traffic data.
- Road distance/route comes from OSRM's free public routing server; if unreachable
  (e.g. offline), the app falls back to a straight-line distance estimate automatically.
""")
