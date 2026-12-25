# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# full analysis of one car: features -> models A, B, C -> decision. used by the api

import json
import os

import joblib
import pandas as pd

from src.features import add_mileage_features, make_features
from src.risk import MIN_AGE, risk_features
from src.tracing import tracer

ADVICE = {
    "LOW": "Mileage looks normal. You can call the seller, do a usual check.",
    "MEDIUM": "Some signs dont match. Ask for service history and check the car on diagnostics before paying.",
    "HIGH": "Strong signs of odometer rollback. Dont pay in advance, ask for papers and full diagnostics, or skip this car.",
}
FIELDS = ["ad_id", "model", "year", "price", "mileage", "engine_l", "body", "fuel", "gearbox", "drive", "wheel",
          "color", "customs", "city"]
REGISTRY = {"mileage": "kolesa-mileage", "price": "kolesa-price", "risk": "kolesa-risk"}


def load_models():
    # first try mlflow registry (alias champion), then local joblib files
    uri = os.getenv("MLFLOW_TRACKING_URI")
    if uri:
        try:
            import mlflow
            mlflow.set_tracking_uri(uri)
            models = {}
            for key, name in REGISTRY.items():
                loaded = mlflow.pyfunc.load_model(f"models:/{name}@champion")
                models[key] = loaded.unwrap_python_model().model
            return models, "mlflow registry"
        except Exception as e:
            print("mlflow is not available, use joblib files:", str(e)[:200])
    return {key: joblib.load(f"models/{key}.joblib") for key in REGISTRY}, "joblib files"


def analyze(car, models, known_models):
    # car = raw fields like in listings.csv
    if car.get("model") not in known_models:
        raise ValueError("this car model is not supported yet")
    raw = pd.DataFrame([{f: car.get(f) for f in FIELDS}])
    df = make_features(raw)

    with tracer.start_as_current_span("model A mileage"):
        q = models["mileage"].predict(df)
    with tracer.start_as_current_span("model B price"):
        low, fair, high = models["price"].predict_range(df)
        # fair price of the same car if its real mileage is typical
        typical = models["price"].predict(add_mileage_features(df.assign(mileage=q[:, 1])))
    df = risk_features(df, q[:, 0], q[:, 1], q[:, 2], fair)
    df["q10"], df["q50"], df["q90"] = q[:, 0], q[:, 1], q[:, 2]

    with tracer.start_as_current_span("model C risk"):
        score = float(models["risk"].predict_proba(df)[0])
        level = models["risk"].level(score)
    with tracer.start_as_current_span("reasons (SHAP)"):
        reasons = models["risk"].explain(df, level)
    checked = bool(df["age"].iloc[0] >= MIN_AGE)
    if not checked:
        level = "LOW"
        reasons = ["car is younger than 3 years, model C is not trained on such cars"]

    return {
        "title": f"{car['model']} {int(car['year'])}",
        "declared": {"mileage": int(car["mileage"]), "price": int(car["price"])},
        "mileage_range": {"q10": int(round(q[0, 0], -3)), "q50": int(round(q[0, 1], -3)), "q90": int(round(q[0, 2], -3))},
        "price_range": {"low": int(round(low[0], -4)), "fair": int(round(fair[0], -4)), "high": int(round(high[0], -4))},
        "if_typical_mileage": {"mileage": int(round(q[0, 1], -3)), "fair": int(round(typical[0], -4)),
                               "overpay": max(0, int(round(float(car["price"]) - typical[0], -4)))},
        "risk": {"score": round(score, 3), "level": level, "checked": checked},
        "reasons": reasons,
        "advice": ADVICE[level],
    }


def load_examples():
    with open("data/demo/examples.json", encoding="utf-8") as f:
        return json.load(f)
