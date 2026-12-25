# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# fastapi service. run from the project root: uvicorn api.main:app --port 8000

import io
import json
import os
import time

from fastapi import BackgroundTasks, Depends, FastAPI, File, Header, HTTPException, Request, Response, UploadFile
from PIL import Image
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from src import metrics
from src.db import db_is_ok, log_prediction
from src.service import analyze, load_examples, load_models
from src.tracing import trace_api, tracer

app = FastAPI(title="Odometer Fraud Risk API")
trace_api(app)

models, model_source = load_models()
with open("models/model_info.json") as f:
    model_info = json.load(f)
for name, number in model_info["versions"].items():
    metrics.MODEL.labels(name).set(number)
metrics.start_drift_thread(int(os.getenv("DRIFT_SECONDS", "60")))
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


def check_key(x_api_key: str | None = Header(None)):
    # protection for production. if API_KEY is not set (our laptop), everybody can use the api
    key = os.getenv("API_KEY")
    if key and x_api_key != key:
        raise HTTPException(401, "wrong api key")


@app.middleware("http")
async def count_requests(request: Request, call_next):
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route = request.scope.get("route")
        path = route.path if route else "other"
        if path != "/metrics":
            metrics.REQUESTS.labels(path, str(status)).inc()
            metrics.LATENCY.labels(path).observe(time.perf_counter() - start)


@app.get("/")
def root():
    return {"message": "API is running"}


@app.get("/health")
def health():
    # is the process alive
    return {"status": "ok"}


@app.get("/ready")
def ready():
    # can we answer: models are loaded. the database is only a journal, without it we still answer
    try:
        db_is_ok()
        database = "ok"
    except Exception:
        database = "down"
    return {"status": "ready", "database": database, "models": model_source, "versions": model_info["versions"]}


@app.get("/metrics")
def get_metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/model-info")
def get_model_info():
    return {**model_info, "loaded_from": model_source}


@app.get("/examples")
def examples():
    return load_examples()


@app.post("/analyze", dependencies=[Depends(check_key)])
def analyze_car(car: Car, tasks: BackgroundTasks):
    car = car.model_dump()
    try:
        result = analyze(car, models, model_info["models"])
    except ValueError as e:
        raise HTTPException(422, str(e))
    metrics.RISK.labels(result["risk"]["level"]).inc()
    if result["risk"]["checked"]:
        metrics.SCORE.observe(result["risk"]["score"])
    tasks.add_task(save_to_db, car, result)   # after the answer, the visitor doesnt wait for the database
    return result


@app.post("/photo-check", dependencies=[Depends(check_key)])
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
        with tracer.start_as_current_span("save to database"):
            log_prediction({
                "model": car["model"], "year": car["year"], "price": car["price"], "mileage": car["mileage"],
                "q10": r["mileage_range"]["q10"], "q50": r["mileage_range"]["q50"], "q90": r["mileage_range"]["q90"],
                "fair_price": r["price_range"]["fair"], "risk_score": r["risk"]["score"], "risk_level": r["risk"]["level"],
                "model_version": str(model_info["versions"]["risk"]), "details": {"reasons": r["reasons"]},
            })
    except Exception as e:
        metrics.DB_ERRORS.inc()
        print("cant save prediction:", str(e)[:200])
