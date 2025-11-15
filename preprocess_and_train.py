# preprocess_and_train.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import json

# load dataset
df = pd.read_csv("synthetic_activity_dataset.csv", parse_dates=["date"])

# feature engineering
# one-hot encode transport mode
modes = pd.get_dummies(df['mode'], prefix='mode')
X = pd.concat([
    df[['distance_km','electricity_kwh','meat_meal','streaming_hours']],
    modes
], axis=1)

y = df['total_kgCO2']

# train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# model
model = RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# eval
preds = model.predict(X_test)
print("MAE:", mean_absolute_error(y_test, preds))
print("R2:", r2_score(y_test, preds))

# save model and feature columns
joblib.dump(model, "rf_carbon_model.joblib")
joblib.dump(X.columns.tolist(), "model_features.joblib")
print("Model and feature list saved.")
