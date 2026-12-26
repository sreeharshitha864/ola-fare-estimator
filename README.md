# 🚕 OLA/Uber Fare Estimator

## 📌 Project Overview

OLA/Uber Fare Estimator is a machine learning-based
application designed to estimate ride fares using
trip distance, vehicle type, travel time, and
traffic conditions.

The project combines machine learning algorithms,
dynamic pricing logic, and an interactive
Streamlit interface.

## 🎯 Objectives

- Develop a machine learning-based fare estimator.
- Analyze ride-booking data.
- Estimate fares based on trip characteristics.
- Implement dynamic pricing based on traffic.
- Compare regression models.
- Provide an interactive user interface.

## 🛠️ Technologies Used

### Programming Language
- Python

### Machine Learning
- Scikit-learn
- Linear Regression
- Random Forest Regression

### Data Analysis
- Pandas
- NumPy

### Web Application
- Streamlit

### Mapping
- OpenStreetMap
- Leaflet

### Model Storage
- Joblib

## 📊 Dataset

Dataset: Bookings-100000-Rows.xlsx

The dataset contains ride-booking information,
including:

- Booking status
- Ride distance
- Vehicle type
- Pickup location
- Drop location
- Booking date and time
- Booking value

### Important Note

The original booking values are not used directly
as the machine learning training target.

Instead, the project generates synthetic fare
targets using an illustrative pricing formula
based on distance, vehicle category, estimated
travel duration, and traffic conditions.

Therefore, the model estimates simulated fares,
not actual Ola or Uber prices.

## 🤖 Machine Learning Models

### 1. Linear Regression

Linear Regression is used as a baseline model
to estimate fares from trip-related features.

### 2. Random Forest Regression

Random Forest combines multiple decision trees
to learn nonlinear relationships between
trip characteristics and estimated fares.

## ⚙️ Fare Estimation

The pricing formula considers:

1. Base fare
2. Distance charge
3. Estimated travel duration
4. Traffic-based surcharge
5. Weekend-night surcharge
6. Weather adjustment
7. Service fee
8. Tax

The rates and multipliers are illustrative
project assumptions, not official Ola/Uber rates.

## 🔄 Project Workflow

1. Load the booking dataset.
2. Perform exploratory data analysis.
3. Clean and preprocess the data.
4. Engineer trip-related features.
5. Generate synthetic fare targets.
6. Split data into training and testing sets.
7. Train regression models.
8. Evaluate model performance.
9. Save trained models.
10. Use the models in the Streamlit application.

## 📈 Model Evaluation

The training notebook evaluates models using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)
- Cross-validation

These metrics measure performance against
synthetic fare targets.

## 📂 Project Structure

```text
ola-fare-estimator/
│
├── app.py
├── train_model.py
├── fare_formula.py
├── README.md
├── requirements.txt
├── Bookings-100000-Rows.xlsx
├── feature_cols.json
├── locations.json
├── metrics.json
├── random_forest.joblib
└── stats.json
```

## 🚀 How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/sreeharshitha864/ola-fare-estimator.git
```

### 2. Open the project directory

```bash
cd ola-fare-estimator
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

## 🌟 Key Features

- Machine learning-based fare estimation
- Multiple vehicle categories
- Distance-based pricing
- Traffic-aware fare calculation
- Dynamic pricing adjustments
- Interactive web interface
- Location-based trip inputs

## 🔮 Future Enhancements

- Integration with real-world fare datasets
- Live traffic information
- Real-time weather integration
- Improved model accuracy
- Mobile application development
- Route optimization

## 👩‍💻 Author

**Sree Harshitha**

GitHub: https://github.com/sreeharshitha864

## 📌 Disclaimer

This project is developed for educational
and demonstration purposes.

It is not affiliated with Ola or Uber.

The fare estimates are based on illustrative
pricing rules and machine learning models
trained on synthetic fare targets.
