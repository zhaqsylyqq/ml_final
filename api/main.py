# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# fastapi service. run from the project root: uvicorn api.main:app --port 8000

import json

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.db import log_prediction
from src.photos import choose_photos
from src.scraper import ad_id_from_url
from src.service import analyze, fetch_ad, fetch_photos, load_examples, load_models

app = FastAPI(title="Odometer Fraud Risk API")

models, model_source = load_models()
with open("models/model_info.json") as f:
    model_info = json.load(f)
clip = None  # clip is heavy, load it only when we need photos


class Request(BaseModel):
    url: str | None = None          # link to kolesa.kz ad
    example: str | None = None      # or name of a saved example
    mileage: int | None = None      # change declared mileage to test "what if"


def photo_features(urls):
    global clip
    try:
        from src.clip_features import ClipModel, features_from_images
        images = fetch_photos(urls)
        if not images:
            return None, None
        if clip is None:
            clip = ClipModel()
        return features_from_images(clip, images)
    except Exception as e:
        print("photo features failed:", str(e)[:200])
        return None, None


@app.get("/")
def root():
    return {"message": "API is running"}


@app.get("/model-info")
def get_model_info():
    return {**model_info, "loaded_from": model_source}


@app.get("/examples")
def examples():
    return [{"name": e["name"], "note": e["note"]} for e in load_examples()]


@app.post("/analyze")
def analyze_ad(req: Request):
    if req.example:
        found = [e for e in load_examples() if e["name"] == req.example]
        if not found:
            raise HTTPException(404, "no such example")
        ad, photo_row, emb = found[0]["ad"], found[0]["photo_row"], found[0]["emb"]
    elif req.url:
        ad_id = ad_id_from_url(req.url)
        if ad_id is None:
            raise HTTPException(400, "this is not a link to kolesa.kz ad")
        try:
            ad = fetch_ad(ad_id)
        except Exception as e:
            raise HTTPException(502, f"cant load the ad: {str(e)[:150]}")
        photo_row, emb = photo_features(ad["photos"])
    else:
        raise HTTPException(400, "send url or example")

    ad = dict(ad)
    if req.mileage:
        ad["mileage"] = req.mileage
    try:
        result = analyze(ad, models, photo_row, emb)
    except ValueError as e:
        raise HTTPException(422, str(e))
    result["photos"] = choose_photos(ad.get("photos", []))[:8]
    result["photos_used"] = photo_row is not None
    save_to_db(ad, result)
    return result


def save_to_db(ad, r):
    # every request is saved, later we can check drift on it
    try:
        log_prediction({
            "ad_id": r["ad_id"], "model": ad["model"], "year": int(ad["year"]), "price": r["declared"]["price"],
            "mileage": r["declared"]["mileage"], "q10": r["mileage_range"]["q10"], "q50": r["mileage_range"]["q50"],
            "q90": r["mileage_range"]["q90"], "fair_price": r["price_range"]["fair"],
            "risk_score": r["risk"]["score"], "risk_level": r["risk"]["level"],
            "model_version": str(model_info["versions"]["risk"]), "details": {"reasons": r["reasons"]},
        })
    except Exception as e:
        print("cant save prediction:", str(e)[:200])
