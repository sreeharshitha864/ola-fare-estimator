# 🚕 OLA Fare Estimator

A fare-prediction web app for Bangalore rides, built from `Bookings-100000-Rows.xlsx`.
Uses **OpenStreetMap + Leaflet.js** for the map (no API key), **scikit-learn**
(Linear Regression + Random Forest) for prediction, and **Streamlit** for the UI.

## ⚠️ Important data finding — read this first

Your `Booking_Value` column has **~0 correlation** with `Ride_Distance`, time, or
vehicle type (checked: `corr ≈ 0.002`, and every model I trained on it directly
gave **R² ≈ 0**). It looks randomly generated — the dataset is built for
cancellation/ops analytics, not fare modelling, and no model can learn a real fare
relationship from it.

**Fix used here:** the real trip mix (distance, hour, day-of-week, vehicle type)
from your dataset is kept, but the *fare* used to train the ML models is generated
with a realistic Ola/Uber-style pricing formula — base fare + per-km + per-min +
traffic surge, per vehicle type (see `fare_formula.py`). This is disclosed in the
app itself ("About this project" panel) so nothing is misrepresented. With this
target, Random Forest reaches **R² = 0.99** (MAE ≈ ₹32) and Linear Regression
reaches **R² = 0.86** (MAE ≈ ₹142) — those are the two models the confidence score
is built from.

## What's in this package

| File | Purpose |
|---|---|
| `Ola_Fare_Estimator_Colab.ipynb` | Run in Google Colab: EDA, the correlation finding, feature engineering, trains + evaluates both models, downloads the trained model files |
| `app.py` | The Streamlit website |
| `fare_formula.py` | Shared pricing formula (used by both training and the app, so the breakdown always matches the prediction) |
| `train_model.py` | Same training pipeline as the notebook, for running locally instead of Colab |
| `locations.json` | Lat/lon for all 50 Bangalore areas in your dataset (used for the map + distance) |
| `models/` | Pre-trained model files (already trained on your data — you can run the app immediately) |
| `requirements.txt` | Python dependencies |

## Features built

- ✅ Predict fare from pickup/drop location, time, vehicle type
- ✅ Interactive **OpenStreetMap + Leaflet** map with real road route (via OSRM's free
  routing API — auto-falls back to a straight-line distance if you're offline)
- ✅ Linear Regression + Random Forest, trained and compared
- ✅ **Fare confidence score** — computed from (a) agreement between the two models
  and (b) variance across the Random Forest's individual trees, e.g. "93% confidence,
  range ₹230–₹260"
- ✅ **Traffic level detection** — derived from hour-of-day (rush-hour rules); disclosed
  in-app as a derived signal, not live traffic
- ✅ **Best time to travel** recommendation, with an hour-by-hour fare trend chart
- ✅ **Fare breakdown**: base + distance + time + traffic surge + weekend-night surge
  + weather surcharge + service fee + tax
- ✅ **Weather impact** toggle (Rain/Sunny/Normal) — rule-based, no API key needed;
  swap in a real OpenWeather call later if you want live weather
- ✅ **Trip history dashboard** (SQLite) — total trips, avg/highest/lowest fare, Plotly charts
- ✅ **Platform comparison** (Ola vs "Uber") — clearly labeled as simulated, since your
  dataset only contains one platform's bookings
- ✅ **Carbon footprint estimator** per vehicle type vs a private car baseline

## How to run

### 1. (Optional) Retrain the models in Colab
Open `Ola_Fare_Estimator_Colab.ipynb` in Google Colab, run all cells, upload
`Bookings-100000-Rows.xlsx` when prompted, and download the 3 files it produces
into this project's `models/` folder. **You can skip this step** — pre-trained
models are already included.

### 2. Run the website locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Open the local URL it prints (usually `http://localhost:8501`).

### 3. Deploy it as a real website (free)
Push this folder to a GitHub repo, then deploy free on
[Streamlit Community Cloud](https://streamlit.io/cloud) — point it at `app.py`.
No API keys required (OSM/Leaflet tiles and OSRM routing are both free/keyless).

## Roadmap: turning this into an offline app

You mentioned wanting an offline app next. Suggested path once the website is solid:

1. **Same models, new front end.** The `.joblib` models + `fare_formula.py` are pure
   Python/scikit-learn — no web dependency — so they drop straight into:
   - **Kivy** or **BeeWare** (Python → Android/iOS), reusing this exact code, or
   - **Flutter/React Native app + FastAPI backend** if you want a native feel, with
     the model served from a small local FastAPI server (`pip install fastapi uvicorn`).
2. **Offline maps.** Swap the live OSM tile server for downloaded `.mbtiles` map
   tiles of Bangalore (e.g. via [MapTiler](https://www.maptiler.com/) or
   `osmium`/`mbutil`), rendered with `flutter_map` or `maplibre-gl-native` —
   no internet needed at runtime.
3. **Offline routing.** Run a local **OSRM** instance (Docker: `osrm-backend`) with a
   downloaded Bangalore OSM extract, replacing the public OSRM demo server — same
   API, works fully offline.
4. **Bundle the SQLite trip history** as the local on-device database (already what
   `trip_history.db` is doing here).

## Scaling the dataset (per your notes)

Your dataset (~100K rows, ~10MB) is solidly in the **"good for a solid portfolio
demo"** range. If you want to push it toward the "resume-level" tier you sketched
(500K–5M rows, 200MB–2GB), the cleanest way *without* fabricating fake trips is to
enrich each real row with **derived** columns that a real fare-estimator dataset
would have: estimated duration (already added), a synthetic GPS-ping trail per
trip (interpolate points along the OSRM route polyline at ~5–10 second intervals),
and simulated driver-acceptance/wait-time logs. That multiplies row count honestly
(each trip → many GPS-ping rows) rather than duplicating fake bookings.

## Evaluation metrics achieved

| Model | MAE | RMSE | R² | 5-fold CV R² |
|---|---|---|---|---|
| Linear Regression | ₹141.73 | ₹187.54 | 0.858 | 0.858 |
| Random Forest | ₹31.64 | ₹50.74 | 0.990 | 0.990 |
