# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# 3 saved examples for the demo, all from the test part. run after train.py

import json
import os

import joblib
import pandas as pd

from src.service import FIELDS, analyze

models = {k: joblib.load(f"models/{k}.joblib") for k in ["mileage", "price", "risk"]}
with open("models/model_info.json") as f:
    known = json.load(f)["models"]

scored = pd.read_csv("data/scored_ads.csv")
raw = pd.read_csv("data/listings.csv").drop_duplicates("ad_id").set_index("ad_id")
test = scored[(scored["split"] == "test") & (2026 - scored["year"]).between(6, 14) & (scored["ad_id"] > 0)]


def get_car(ad_id):
    row = raw.loc[ad_id]
    car = {f: (None if pd.isna(row[f]) else row[f]) for f in FIELDS if f != "ad_id"}
    for f in ["year", "price", "mileage"]:
        car[f] = int(car[f])
    return car


# normal car: mileage near the middle, price near fair
normal = test[(test["model"] == "Toyota Camry") & (test["gap_z"].abs() < 0.1) & (test["price_resid"].abs() < 0.05)]
low = get_car(normal.sort_values("risk_score").iloc[0]["ad_id"])

# real ad with the highest risk
high = get_car(test.sort_values("risk_score", ascending=False).iloc[0]["ad_id"])

# honest ad with big mileage, and we cut it by 55% like a cheater
big = test[test["gap_z"].between(0, 0.4) & (test["price_resid"].abs() < 0.1) & (test["risk_level"] == "LOW")
           & (test["model"] != "Toyota Camry")]
cut = get_car(big.sort_values("ad_id").iloc[0]["ad_id"])
true_km = cut["mileage"]
cut["mileage"] = int(round(true_km * 0.45, -3))

examples = [
    {"name": "1. Normal car", "note": "real ad, typical mileage", "car": low},
    {"name": "2. Suspicious real ad", "note": "real ad with the highest risk in the test part (not proven fraud)", "car": high},
    {"name": "3. Our rollback", "note": f"real ad with {true_km} km, we cut the mileage by 55%", "car": cut, "true_mileage": true_km},
]
os.makedirs("data/demo", exist_ok=True)
with open("data/demo/examples.json", "w", encoding="utf-8") as f:
    json.dump(examples, f, ensure_ascii=False, indent=2)
for e in examples:
    r = analyze(e["car"], models, known)
    print(e["name"], "|", r["title"], r["declared"], r["mileage_range"], r["risk"], r["reasons"])
if "true_mileage" in examples[2]:
    r = analyze({**cut, "mileage": true_km}, models, known)
    print("   the same car with true mileage:", r["risk"])
