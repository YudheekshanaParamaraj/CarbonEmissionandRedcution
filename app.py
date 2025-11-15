# app.py
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import json
import os
from datetime import datetime
from sklearn.ensemble import RandomForestRegressor

app = Flask(__name__)

# ✅ Enable CORS
CORS(app,
     resources={r"/*": {"origins": "*"}},
     supports_credentials=True,
     allow_headers=["Content-Type", "Authorization", "X-Requested-With"],
     expose_headers=["Content-Type"],
     methods=["GET", "POST", "OPTIONS"])

# ✅ Paths
MODEL_PATH = "rf_carbon_model.joblib"
FEAT_PATH = "model_features.joblib"
EF_PATH = "emission_factors.json"
LOG_CSV = "activity_log.csv"

# ✅ Load model + features
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
    features = joblib.load(FEAT_PATH)
else:
    model = None
    features = None

# ✅ Load emission factors
with open(EF_PATH) as f:
    EF = json.load(f)


# ✅ Feature preparation
def prepare_features(payload):
    df = pd.DataFrame([payload])

    modes = ['mode_car', 'mode_bus', 'mode_train', 'mode_motorbike', 'mode_flight']
    for m in modes:
        df[m] = 0

    mode_col = f"mode_{payload.get('mode')}"
    if mode_col in modes:
        df[mode_col] = 1

    X = df[['distance_km', 'electricity_kwh', 'meat_meal', 'streaming_hours'] + modes]

    # Ensure correct ordering
    for col in features:
        if col not in X.columns:
            X[col] = 0

    X = X[features]
    return X


# ✅ Reduction Tips Function
def generate_reduction_tips(payload, predicted):
    tips = []

    # Transport
    if payload['mode'] in ['car', 'motorbike']:
        if payload['distance_km'] <= 3:
            tips.append("Try walking or using a bicycle for short distances to reduce emissions completely.")
        tips.append("Use public transport once or twice a week to reduce travel emissions by up to 40%.")

    if payload['mode'] == 'flight':
        tips.append("Choose direct flights instead of connections to reduce CO₂ emissions.")
        tips.append("Use certified carbon offset programs for flight emissions.")

    # Electricity
    if payload['electricity_kwh'] > 3:
        tips.append("Switch to energy-efficient appliances or LED lighting.")
        tips.append("Unplug unused devices to reduce standby power emissions.")

    # Food
    if payload['meat_meal'] == 1:
        tips.append("Try a plant-based meal once or twice a week to reduce food-related emissions.")

    # Streaming
    if payload['streaming_hours'] > 2:
        tips.append("Download videos you watch often instead of streaming repeatedly.")

    # High-emission general suggestion
    if predicted > 10:
        tips.append("Your CO₂ output is high — try combining multiple tasks into a single trip.")

    if not tips:
        tips.append("Great job! Your carbon footprint for this activity is already low.")

    return tips


# ✅ Prediction route (WITH TIPS)
@app.route("/predict", methods=["POST"])
def predict():
    global model, features

    if model is None:
        return jsonify({"error": "Model not found. Train model first."}), 400

    payload = request.json
    X = prepare_features(payload)
    pred = model.predict(X)[0]

    # ✅ Generate reduction suggestions
    tips = generate_reduction_tips(payload, pred)

    # ✅ Log to CSV
    log_row = payload.copy()
    log_row['predicted_kgCO2'] = float(pred)
    log_row['timestamp'] = datetime.utcnow().isoformat()

    df_log = pd.DataFrame([log_row])

    if os.path.exists(LOG_CSV):
        df_log.to_csv(LOG_CSV, mode='a', header=False, index=False)
    else:
        df_log.to_csv(LOG_CSV, index=False)

    # ✅ Return prediction + tips
    return jsonify({
        "predicted_kgCO2": float(pred),
        "reduction_tips": tips
    })


# ✅ Simple rule-based estimator
@app.route("/estimate_by_rules", methods=["POST"])
def estimate_by_rules():
    payload = request.json
    mode = payload.get('mode')
    dist = float(payload.get('distance_km', 0))
    elec = float(payload.get('electricity_kwh', 0))
    meat = int(payload.get('meat_meal', 0))
    streaming = float(payload.get('streaming_hours', 0))

    travel_em = dist * EF.get(f"{mode}_kgCO2_per_km", 0)
    elec_em = elec * EF.get("electricity_kgCO2_per_kwh", 0)
    food_em = EF.get("meat_meal_kgCO2", 0) if meat else EF.get("vegetarian_meal_kgCO2", 0)
    stream_em = streaming * EF.get("streaming_hour_kgCO2", 0)

    total = travel_em + elec_em + food_em + stream_em
    return jsonify({"rule_estimate_kgCO2": total})


# ✅ Retrain endpoint
@app.route("/retrain", methods=["POST"])
def retrain():
    global model, features

    if not os.path.exists(LOG_CSV):
        return jsonify({"error": "No log CSV found. Use /predict to create logs."}), 400

    df = pd.read_csv(LOG_CSV)

    required = ['distance_km', 'electricity_kwh', 'meat_meal', 'streaming_hours', 'predicted_kgCO2']
    for c in required:
        if c not in df.columns:
            return jsonify({"error": f"Missing column {c} in log"}), 400

    modes = ['mode_car', 'mode_bus', 'mode_train', 'mode_motorbike', 'mode_flight']
    for m in modes:
        if m not in df.columns:
            df[m] = 0

    X = df[['distance_km', 'electricity_kwh', 'meat_meal', 'streaming_hours'] + modes]
    y = df['predicted_kgCO2']

    model = RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)
    model.fit(X, y)

    features = X.columns.tolist()
    joblib.dump(model, MODEL_PATH)
    joblib.dump(features, FEAT_PATH)

    return jsonify({"status": "retrained", "n_samples": len(df)})


# ✅ Run server
if __name__ == "__main__":
    app.run(debug=True, port=5000)
