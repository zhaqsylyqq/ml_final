# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# full analysis of one ad: features -> models A, B, C -> decision. used by the api

import io
import json
import os

import joblib
import numpy as np
import pandas as pd
import requests
from PIL import Image

from src.features import make_features
from src.photos import choose_photos
from src.risk import MIN_AGE, risk_features
from src.scraper import BASE, HEADERS, MODELS, parse_ad

ADVICE = {
    "LOW": "Mileage looks normal. You can call the seller, do a usual check.",
    "MEDIUM": "Some signs dont match. Ask for service history and check the car on diagnostics before paying.",
    "HIGH": "Strong signs of odometer rollback. Dont pay in advance, ask for papers and a full diagnostics, or skip this car.",
}
# title on the site -> our model name
TITLE_WORDS = [("camry", "Toyota Camry"), ("corolla", "Toyota Corolla"), ("rav4", "Toyota RAV4"),
               ("prado", "Toyota Land Cruiser Prado"), ("sonata", "Hyundai Sonata"), ("elantra", "Hyundai Elantra"),
               ("tucson", "Hyundai Tucson"), ("rio", "Kia Rio"), ("k5", "Kia K5"), ("sportage", "Kia Sportage"),
               ("granta", "Lada Granta"), ("vesta", "Lada Vesta"), ("nexia", "Ravon Nexia R3"),
               ("cobalt", "Chevrolet Cobalt"), ("polo", "Volkswagen Polo")]


def load_models():
    # first try mlflow registry (alias champion), then local joblib files
    names = {"mileage": "kolesa-mileage", "price": "kolesa-price", "risk": "kolesa-risk"}
    models = {}
    source = "joblib"
    uri = os.getenv("MLFLOW_TRACKING_URI")
    if uri:
        try:
            import mlflow
            mlflow.set_tracking_uri(uri)
            for key, name in names.items():
                loaded = mlflow.pyfunc.load_model(f"models:/{name}@champion")
                models[key] = loaded.unwrap_python_model().model
            source = "mlflow registry"
        except Exception as e:
            print("mlflow is not available, use joblib files:", str(e)[:200])
            models = {}
    if not models:
        for key in names:
            models[key] = joblib.load(f"models/{key}.joblib")
    models["photo"] = joblib.load("models/photo.joblib")
    return models, source


def find_model(title):
    for word, name in TITLE_WORDS:
        if word in title.lower():
            return name
    return None


def fetch_ad(ad_id):
    r = requests.get(f"{BASE}/a/show/{ad_id}", headers=HEADERS, timeout=15)
    if r.status_code != 200:
        raise ValueError(f"kolesa.kz answered {r.status_code}")
    r.encoding = "utf-8"
    ad = parse_ad(r.text)
    if ad is None:
        raise ValueError("cant read this ad")
    ad["model"] = find_model(ad["title"])
    return ad


def fetch_photos(urls):
    images = []
    for url in choose_photos(urls):
        try:
            r = requests.get(url, headers=HEADERS, timeout=10)
            images.append(Image.open(io.BytesIO(r.content)).convert("RGB"))
        except Exception:
            continue
    return images


def analyze(ad, models, photo_row=None, emb=None):
    # ad = raw fields like in listings.csv, photo_row and emb = clip features (can be None)
    if ad.get("model") not in MODELS.values():
        raise ValueError("this car model is not supported yet")
    if not ad.get("mileage"):
        raise ValueError("seller didnt write mileage, so we cant check it")
    fields = ["ad_id", "model", "year", "price", "mileage", "engine_l", "body", "fuel", "gearbox", "drive", "wheel",
              "color", "customs", "city", "generation", "description"]
    raw = pd.DataFrame([{f: ad.get(f) for f in fields}])
    df = make_features(raw)

    for col in ["wear_mean", "wear_max", "wear_interior", "n_interior"]:
        df[col] = float(photo_row[col]) if photo_row and photo_row.get(col) is not None else np.nan
    emb = np.full((1, 512), np.nan) if emb is None else np.asarray(emb, dtype=float).reshape(1, -1)

    q = models["mileage"].predict(df)
    low, fair, high = models["price"].predict_range(df)
    photo_log = models["photo"].predict_log(df, emb)
    df = risk_features(df, q[:, 0], q[:, 1], q[:, 2], fair, photo_log)
    df["q10"], df["q50"], df["q90"] = q[:, 0], q[:, 1], q[:, 2]

    score = float(models["risk"].predict_proba(df)[0])
    level = models["risk"].level(score)
    reasons = models["risk"].explain(df, level)
    if df["age"].iloc[0] < MIN_AGE:
        level = "LOW"
        reasons = ["car is younger than 3 years, rollback makes little sense"]

    photo_km = None if np.isnan(photo_log[0]) else int(round(np.exp(photo_log[0]), -3))
    return {
        "ad_id": ad.get("ad_id"),
        "title": f"{ad['model']} {int(ad['year'])}",
        "declared": {"mileage": int(ad["mileage"]), "price": int(ad["price"])},
        "mileage_range": {"q10": int(round(q[0, 0], -3)), "q50": int(round(q[0, 1], -3)), "q90": int(round(q[0, 2], -3))},
        "price_range": {"low": int(round(low[0], -4)), "fair": int(round(fair[0], -4)), "high": int(round(high[0], -4))},
        "photo_mileage": photo_km,
        "risk": {"score": round(score, 3), "level": level},
        "reasons": reasons,
        "advice": ADVICE[level],
    }


def load_examples():
    path = "data/demo/examples.json"
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return json.load(f)
