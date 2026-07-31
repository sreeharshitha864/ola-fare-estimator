{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# \ud83d\ude95 OLA/Uber Fare Estimator \u2014 Model Training (Google Colab)\n",
    "\n",
    "This notebook trains the ML models used by the Streamlit fare-estimator app.\n",
    "\n",
    "**Pipeline:**\n",
    "1. Load `Bookings-100000-Rows.xlsx`\n",
    "2. Explore it (EDA) \u2014 cancellations, ratings, distance/fare distributions\n",
    "3. \u26a0\ufe0f **Key finding:** the dataset's `Booking_Value` column has ~0 correlation with distance/time/vehicle type \u2014 it can't be learned as a fare model. We keep the *real* trip mix (distance, time, vehicle type) but train on a **realistic fare formula** (base + per-km + per-min + traffic surge) instead \u2014 the same approach real fare-estimator tutorials use when the raw price field is noisy/synthetic.\n",
    "4. Feature engineering (hour, day-of-week, weekend flag, derived traffic level)\n",
    "5. Train **Linear Regression** + **Random Forest**, evaluate (MAE, RMSE, R\u00b2, cross-validation)\n",
    "6. Save the trained models (`.joblib`) for the Streamlit app\n"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 1. Setup"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "!pip install -q scikit-learn pandas numpy joblib openpyxl\n"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 2. Upload the dataset\n",
    "Run this cell, then choose `Bookings-100000-Rows.xlsx` from your computer.\n",
    "(If you'd rather use Google Drive, mount it instead and set `DATA_PATH` to the file's Drive path.)\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "from google.colab import files\n",
    "uploaded = files.upload()  # select Bookings-100000-Rows.xlsx\n",
    "DATA_PATH = list(uploaded.keys())[0]\n"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 3. Load & explore the data (EDA)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "import pandas as pd\n",
    "import numpy as np\n",
    "\n",
    "df_raw = pd.read_excel(DATA_PATH)\n",
    "print(df_raw.shape)\n",
    "df_raw.head()\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "df_raw['Booking_Status'].value_counts().plot(kind='bar', title='Booking Status Counts', figsize=(6,4))\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "succ = df_raw[df_raw['Booking_Status'] == 'Success']\n",
    "succ[['Ride_Distance', 'Booking_Value']].describe()\n"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### \u26a0\ufe0f Correlation check \u2014 why we can't train directly on `Booking_Value`\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "print('Correlation between Ride_Distance and Booking_Value:')\n",
    "print(succ[['Ride_Distance', 'Booking_Value']].corr())\n",
    "# -> ~0.002. The raw fare column doesn't depend on distance (or time/vehicle type\n",
    "# either -- try it). It looks randomly generated, which makes sense: this dataset\n",
    "# is built for cancellation / operations analytics, not fare modelling.\n",
    "# So below we generate a REALISTIC fare target using industry-style pricing rules,\n",
    "# applied to the dataset's real distance/time/vehicle-type combinations.\n"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 4. Realistic fare pricing formula\n",
    "Modeled on typical Ola/Uber Bangalore pricing: base fare + per-km + per-min + traffic surge, per vehicle type."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "\"\"\"\n",
    "fare_formula.py\n",
    "================\n",
    "Realistic Indian ride-hailing pricing rules, modeled on typical Ola/Uber\n",
    "Bangalore pricing (base fare + per-km + per-min + traffic surge).\n",
    "\n",
    "WHY THIS EXISTS:\n",
    "The raw Bookings-100000-Rows.xlsx has a `Booking_Value` column that is NOT\n",
    "correlated with distance, time, or vehicle type (checked: corr ~ 0.002).\n",
    "It looks randomly generated -- great for cancellation/ops analytics, useless\n",
    "for training a fare-vs-distance model. So we use the REAL distance/time/\n",
    "vehicle-type distribution from the dataset, but generate a REALISTIC fare\n",
    "target using this formula, and train the ML models on that. This is\n",
    "disclosed to the user in the README and in the app UI.\n",
    "\"\"\"\n",
    "\n",
    "import numpy as np\n",
    "\n",
    "# Per-vehicle-type pricing (\u20b9) - base fare, per-km rate, per-min rate\n",
    "VEHICLE_PRICING = {\n",
    "    \"Bike\":        {\"base\": 15, \"per_km\": 5.0,  \"per_min\": 0.5},\n",
    "    \"eBike\":       {\"base\": 12, \"per_km\": 4.5,  \"per_min\": 0.4},\n",
    "    \"Auto\":        {\"base\": 25, \"per_km\": 11.0, \"per_min\": 1.0},\n",
    "    \"Mini\":        {\"base\": 40, \"per_km\": 12.0, \"per_min\": 1.5},\n",
    "    \"Prime Sedan\": {\"base\": 60, \"per_km\": 15.0, \"per_min\": 2.0},\n",
    "    \"Prime Plus\":  {\"base\": 70, \"per_km\": 16.5, \"per_min\": 2.2},\n",
    "    \"Prime SUV\":   {\"base\": 80, \"per_km\": 18.0, \"per_min\": 2.5},\n",
    "}\n",
    "\n",
    "TRAFFIC_MULTIPLIER = {\"Low\": 1.00, \"Medium\": 1.15, \"High\": 1.35}\n",
    "TRAFFIC_SPEED_KMPH = {\"Low\": 32, \"Medium\": 20, \"High\": 12}  # avg speed assumption\n",
    "\n",
    "SERVICE_FEE_RATE = 0.08   # platform/service fee\n",
    "TAX_RATE = 0.05           # GST-style tax\n",
    "\n",
    "\n",
    "def traffic_level(hour: int) -> str:\n",
    "    if 7 <= hour <= 10 or 17 <= hour <= 21:\n",
    "        return \"High\"\n",
    "    elif 11 <= hour <= 16 or 22 <= hour <= 23:\n",
    "        return \"Medium\"\n",
    "    else:\n",
    "        return \"Low\"\n",
    "\n",
    "\n",
    "def estimate_duration_min(distance_km: float, traffic: str) -> float:\n",
    "    speed = TRAFFIC_SPEED_KMPH[traffic]\n",
    "    return (distance_km / speed) * 60.0\n",
    "\n",
    "\n",
    "def fare_breakdown(distance_km: float, hour: int, is_weekend: bool,\n",
    "                    vehicle_type: str, weather: str = \"Normal\"):\n",
    "    \"\"\"Returns a dict with each fare component, for the given trip inputs.\"\"\"\n",
    "    pricing = VEHICLE_PRICING.get(vehicle_type, VEHICLE_PRICING[\"Mini\"])\n",
    "    traffic = traffic_level(hour)\n",
    "    duration = estimate_duration_min(distance_km, traffic)\n",
    "\n",
    "    base_fare = pricing[\"base\"]\n",
    "    distance_charge = pricing[\"per_km\"] * distance_km\n",
    "    time_charge = pricing[\"per_min\"] * duration\n",
    "\n",
    "    subtotal = base_fare + distance_charge + time_charge\n",
    "    traffic_charge = subtotal * (TRAFFIC_MULTIPLIER[traffic] - 1.0)\n",
    "\n",
    "    weekend_night_surge = 0.0\n",
    "    if is_weekend and hour >= 20:\n",
    "        weekend_night_surge = subtotal * 0.10  # Friday/Saturday night demand\n",
    "\n",
    "    weather_charge = 0.0\n",
    "    if weather == \"Rain\":\n",
    "        weather_charge = (subtotal + traffic_charge) * 0.12\n",
    "    elif weather == \"Sunny\":\n",
    "        weather_charge = 0.0\n",
    "\n",
    "    pre_fee_total = subtotal + traffic_charge + weekend_night_surge + weather_charge\n",
    "    service_fee = pre_fee_total * SERVICE_FEE_RATE\n",
    "    tax = (pre_fee_total + service_fee) * TAX_RATE\n",
    "\n",
    "    total = pre_fee_total + service_fee + tax\n",
    "\n",
    "    return {\n",
    "        \"base_fare\": round(base_fare, 2),\n",
    "        \"distance_charge\": round(distance_charge, 2),\n",
    "        \"time_charge\": round(time_charge, 2),\n",
    "        \"traffic_charge\": round(traffic_charge, 2),\n",
    "        \"weekend_night_surge\": round(weekend_night_surge, 2),\n",
    "        \"weather_charge\": round(weather_charge, 2),\n",
    "        \"service_fee\": round(service_fee, 2),\n",
    "        \"tax\": round(tax, 2),\n",
    "        \"total_fare\": round(total, 2),\n",
    "        \"traffic_level\": traffic,\n",
    "        \"duration_min\": round(duration, 1),\n",
    "    }\n",
    "\n",
    "\n",
    "def synthetic_fare(distance_km, hour, day_of_week, vehicle_type, rng=None):\n",
    "    \"\"\"Generate a realistic fare with small random noise, used as the ML\n",
    "    training target (see module docstring).\"\"\"\n",
    "    if rng is None:\n",
    "        rng = np.random.default_rng()\n",
    "    is_weekend = day_of_week in (5, 6)\n",
    "    bd = fare_breakdown(distance_km, hour, is_weekend, vehicle_type)\n",
    "    noise = rng.normal(loc=1.0, scale=0.06)  # +-6% realistic noise\n",
    "    return max(bd[\"base_fare\"], round(bd[\"total_fare\"] * noise, 2))\n"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 5. Feature engineering + realistic fare target"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "def load_and_clean(path):\n",
    "    df = pd.read_excel(path)\n",
    "    df = df[df['Booking_Status'] == 'Success'].copy()\n",
    "    df = df.dropna(subset=['Ride_Distance', 'Booking_Value', 'Vehicle_Type',\n",
    "                            'Pickup_Location', 'Drop_Location', 'Date', 'Time'])\n",
    "\n",
    "    df['Time'] = df['Time'].astype(str)\n",
    "    df['Hour'] = pd.to_datetime(df['Time'], format='%H:%M:%S', errors='coerce').dt.hour\n",
    "    df['DayOfWeek'] = pd.to_datetime(df['Date']).dt.dayofweek\n",
    "    df['IsWeekend'] = df['DayOfWeek'].isin([5, 6]).astype(int)\n",
    "    df['Traffic_Level'] = df['Hour'].apply(traffic_level)\n",
    "\n",
    "    df = df[df['Pickup_Location'] != df['Drop_Location']]\n",
    "    df = df[(df['Ride_Distance'] > 0) & (df['Booking_Value'] > 0)]\n",
    "\n",
    "    keep = ['Ride_Distance', 'Hour', 'DayOfWeek', 'IsWeekend', 'Traffic_Level', 'Vehicle_Type']\n",
    "    df = df[keep].reset_index(drop=True)\n",
    "\n",
    "    rng = np.random.default_rng(42)\n",
    "    df['Fare'] = [\n",
    "        synthetic_fare(row.Ride_Distance, int(row.Hour), int(row.DayOfWeek), row.Vehicle_Type, rng=rng)\n",
    "        for row in df.itertuples()\n",
    "    ]\n",
    "    return df\n",
    "\n",
    "df = load_and_clean(DATA_PATH)\n",
    "print('Rows after cleaning:', len(df))\n",
    "df.head()\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "import plotly.express as px\n",
    "fig = px.scatter(df.sample(3000, random_state=1), x='Ride_Distance', y='Fare',\n",
    "                  color='Vehicle_Type', opacity=0.5,\n",
    "                  title='Realistic Fare vs Distance (training target)')\n",
    "fig.show()\n"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 6. Train / test split + model pipelines"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "from sklearn.model_selection import train_test_split, cross_val_score\n",
    "from sklearn.linear_model import LinearRegression\n",
    "from sklearn.ensemble import RandomForestRegressor\n",
    "from sklearn.preprocessing import OneHotEncoder\n",
    "from sklearn.compose import ColumnTransformer\n",
    "from sklearn.pipeline import Pipeline\n",
    "from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score\n",
    "\n",
    "feature_cols = ['Ride_Distance', 'Hour', 'DayOfWeek', 'IsWeekend', 'Traffic_Level', 'Vehicle_Type']\n",
    "X = df[feature_cols]\n",
    "y = df['Fare']\n",
    "\n",
    "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)\n",
    "\n",
    "def build_pipeline(model):\n",
    "    categorical = ['Traffic_Level', 'Vehicle_Type']\n",
    "    pre = ColumnTransformer([('cat', OneHotEncoder(handle_unknown='ignore'), categorical)],\n",
    "                             remainder='passthrough')\n",
    "    return Pipeline([('pre', pre), ('model', model)])\n",
    "\n",
    "def evaluate(name, pipe, X_test, y_test):\n",
    "    pred = pipe.predict(X_test)\n",
    "    mae = mean_absolute_error(y_test, pred)\n",
    "    rmse = np.sqrt(mean_squared_error(y_test, pred))\n",
    "    r2 = r2_score(y_test, pred)\n",
    "    print(f'{name:>15} | MAE: {mae:7.2f}  RMSE: {rmse:7.2f}  R2: {r2:5.3f}')\n",
    "    return mae, rmse, r2\n"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 7. Train Linear Regression"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "lr_pipe = build_pipeline(LinearRegression())\n",
    "lr_pipe.fit(X_train, y_train)\n",
    "evaluate('LinearReg', lr_pipe, X_test, y_test)\n",
    "cv_lr = cross_val_score(lr_pipe, X, y, cv=5, scoring='r2')\n",
    "print('CV R2 (5-fold):', cv_lr.mean().round(4))\n"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 8. Train Random Forest"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "rf_pipe = build_pipeline(RandomForestRegressor(n_estimators=80, max_depth=10, min_samples_leaf=3, random_state=42, n_jobs=-1))\n",
    "rf_pipe.fit(X_train, y_train)\n",
    "evaluate('RandomForest', rf_pipe, X_test, y_test)\n",
    "cv_rf = cross_val_score(rf_pipe, X, y, cv=5, scoring='r2')\n",
    "print('CV R2 (5-fold):', cv_rf.mean().round(4))\n"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 9. Feature importance (Random Forest)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "ohe = rf_pipe.named_steps['pre'].named_transformers_['cat']\n",
    "cat_names = list(ohe.get_feature_names_out(['Traffic_Level', 'Vehicle_Type']))\n",
    "all_names = cat_names + ['Ride_Distance', 'Hour', 'DayOfWeek', 'IsWeekend']\n",
    "importances = rf_pipe.named_steps['model'].feature_importances_\n",
    "\n",
    "imp_df = pd.DataFrame({'feature': all_names, 'importance': importances}).sort_values('importance', ascending=False)\n",
    "px.bar(imp_df.head(12), x='importance', y='feature', orientation='h', title='Top Feature Importances').show()\n"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 10. Sample predictions (with confidence from tree variance)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "def predict_with_confidence(distance_km, hour, day_of_week, vehicle_type):\n",
    "    is_weekend = int(day_of_week in (5, 6))\n",
    "    traffic = traffic_level(hour)\n",
    "    Xq = pd.DataFrame([{'Ride_Distance': distance_km, 'Hour': hour, 'DayOfWeek': day_of_week,\n",
    "                         'IsWeekend': is_weekend, 'Traffic_Level': traffic, 'Vehicle_Type': vehicle_type}])\n",
    "    floor = VEHICLE_PRICING[vehicle_type]['base']\n",
    "    lr_pred = max(floor, float(lr_pipe.predict(Xq)[0]))\n",
    "    Xt = rf_pipe.named_steps['pre'].transform(Xq)\n",
    "    tree_preds = np.clip([t.predict(Xt)[0] for t in rf_pipe.named_steps['model'].estimators_], floor, None)\n",
    "    rf_pred = float(np.mean(tree_preds))\n",
    "    final = max(floor, 0.25*lr_pred + 0.75*rf_pred)\n",
    "    spread = abs(lr_pred - rf_pred) + float(np.std(tree_preds))\n",
    "    conf = max(55, min(99, 100 - (spread/max(final,1)*100)*2.2))\n",
    "    print(f'{vehicle_type} | {distance_km}km @ {hour}:00 -> Fare: Rs.{final:.0f}  '\n",
    "          f'Confidence: {conf:.0f}%  Range: [{final-spread*1.3:.0f}, {final+spread*1.3:.0f}]  Traffic: {traffic}')\n",
    "\n",
    "predict_with_confidence(18.4, 18, 4, 'Prime Sedan')\n",
    "predict_with_confidence(5, 22, 5, 'Bike')\n",
    "predict_with_confidence(40, 8, 1, 'Prime SUV')\n"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 11. Save models for the Streamlit app"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "import joblib, json, os\n",
    "\n",
    "os.makedirs('models', exist_ok=True)\n",
    "joblib.dump(lr_pipe, 'models/linear_regression.joblib')\n",
    "joblib.dump(rf_pipe, 'models/random_forest.joblib')\n",
    "\n",
    "stats = {\n",
    "    'avg_fare_per_km': round((df['Fare'] / df['Ride_Distance']).median(), 2),\n",
    "    'min_fare': int(df['Fare'].min()),\n",
    "    'max_fare': int(df['Fare'].max()),\n",
    "    'avg_distance': round(df['Ride_Distance'].mean(), 2),\n",
    "    'vehicle_types': sorted(df['Vehicle_Type'].unique().tolist()),\n",
    "}\n",
    "with open('models/stats.json', 'w') as f:\n",
    "    json.dump(stats, f, indent=2)\n",
    "\n",
    "print('Saved to /models. Download these 3 files and put them in your app\\'s models/ folder:')\n",
    "print(' - models/linear_regression.joblib')\n",
    "print(' - models/random_forest.joblib')\n",
    "print(' - models/stats.json')\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "from google.colab import files\n",
    "files.download('models/linear_regression.joblib')\n",
    "files.download('models/random_forest.joblib')\n",
    "files.download('models/stats.json')\n"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Next steps\n",
    "- Copy the 3 downloaded files into your local project's `models/` folder (alongside `app.py`, `fare_formula.py`, `locations.json`).\n",
    "- Run the website locally: `pip install -r requirements.txt` then `streamlit run app.py`.\n",
    "- See `README.md` for the roadmap to turn this into an offline mobile app.\n"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "name": "python",
   "version": "3.10"
  },
  "colab": {
   "provenance": []
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}