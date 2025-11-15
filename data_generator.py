# data_generator.py
import pandas as pd
import numpy as np
import json
from datetime import datetime, timedelta

with open("emission_factors.json") as f:
    ef = json.load(f)

np.random.seed(42)
rows = []
start = datetime.now() - timedelta(days=365)

modes = ["car","bus","train","motorbike","flight"]
for i in range(5000):
    date = start + timedelta(minutes=30*i)
    mode = np.random.choice(modes, p=[0.5,0.2,0.15,0.1,0.05])
    dist = np.round(np.random.exponential(5)+1,2)  # km
    electricity_kwh = np.round(max(0, np.random.normal(2,1)),2)
    meals_meat = np.random.binomial(1,0.3)  # 1 if meat meal that day
    streaming_hours = np.round(np.random.exponential(0.5),2)
    # compute emission via rules + noise
    travel_em = dist * ef[f"{mode}_kgCO2_per_km"]
    elec_em = electricity_kwh * ef["electricity_kgCO2_per_kwh"]
    food_em = ef["meat_meal_kgCO2"] if meals_meat else ef["vegetarian_meal_kgCO2"]
    stream_em = streaming_hours * ef["streaming_hour_kgCO2"]
    total = travel_em + elec_em + food_em + stream_em
    # add some noise
    total += np.random.normal(0, 0.1*total)
    rows.append({
        "date": date,
        "mode": mode,
        "distance_km": dist,
        "electricity_kwh": electricity_kwh,
        "meat_meal": meals_meat,
        "streaming_hours": streaming_hours,
        "total_kgCO2": round(total,3)
    })

df = pd.DataFrame(rows)
df.to_csv("synthetic_activity_dataset.csv", index=False)
print("Saved synthetic_activity_dataset.csv with", len(df), "rows")
