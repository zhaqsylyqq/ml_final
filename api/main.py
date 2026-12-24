# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# fastapi service. run from the project root: uvicorn api.main:app --port 8000

import io
import json

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from pydantic import BaseModel, Field

from src.db import log_prediction
from src.service import analyze, load_examples, load_models

app = FastAPI(title="Odometer Fraud Risk API")

models, model_source = load_models()
with open("models/model_info.json") as f:
    model_info = json.load(f)
clip = None  # clip is heavy, load it only when someone sends photos


class Car(BaseModel):
    model: str = "Toyota Camry"
    year: int = Field(2015, ge=1985, le=2026)
    price: int = Field(9500000, ge=300000, le=100000000)
    mileage: int = Field(120000, ge=1, le=900000)
    engine_l: float | None = Field(2.5, gt=0, lt=10)
    body: str | None = "седан"
    fuel: str | None = "бензин"
    gearbox: str | None = "автомат"
    drive: str | None = "передний привод"
    wheel: str | None = "слева"
    color: str | None = None
    customs: str | None = "Да"
    city: str | None = "Алматы"


@app.get("/")
def root():
    return {"message": "API is running"}


@app.get("/model-info")
def get_model_info():
    return {**model_info, "loaded_from": model_source}


@app.get("/examples")
def examples():
    return load_examples()


@app.post("/analyze")
def analyze_car(car: Car):
    car = car.model_dump()
    try:
        result = analyze(car, models, model_info["models"])
    except ValueError as e:
        raise HTTPException(422, str(e))
    save_to_db(car, result)
    return result


@app.post("/photo-check")
def photo_check(file: UploadFile = File(...)):
    # experimental: CLIP says what is on the photo and is it closer to "worn" or to "clean"
    # it doesnt change the risk score, we had no photos in the training data
    global clip
    try:
        image = Image.open(io.BytesIO(file.file.read())).convert("RGB")
    except Exception:
        raise HTTPException(400, "cant read this picture")
    if clip is None:
        from src.clip_features import ClipModel
        clip = ClipModel()
    return clip.check_photo(image)


def save_to_db(car, r):
    # every request is saved, later we can check drift on it (monitor.py)
    try:
        log_prediction({
            "model": car["model"], "year": car["year"], "price": car["price"], "mileage": car["mileage"],
            "q10": r["mileage_range"]["q10"], "q50": r["mileage_range"]["q50"], "q90": r["mileage_range"]["q90"],
            "fair_price": r["price_range"]["fair"], "risk_score": r["risk"]["score"], "risk_level": r["risk"]["level"],
            "model_version": str(model_info["versions"]["risk"]), "details": {"reasons": r["reasons"]},
        })
    except Exception as e:
        print("cant save prediction:", str(e)[:200])
