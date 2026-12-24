# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# numbers for prometheus: requests, latency, risk levels, drift

import threading
import time

from prometheus_client import Counter, Gauge, Histogram

from src.db import read_last_predictions
from src.drift import MIN_REQUESTS, check_drift

REQUESTS = Counter("api_requests_total", "all requests", ["path", "status"])
LATENCY = Histogram("api_latency_seconds", "request time", ["path"],
                    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5])
RISK = Counter("risk_level_total", "answers of model C", ["level"])
SCORE = Histogram("risk_score", "score of model C", buckets=[i / 10 for i in range(1, 11)])
DRIFT = Gauge("drift_psi", "PSI of the last 1000 requests", ["feature"])
DRIFT_ROWS = Gauge("drift_rows", "requests used in the drift check")
MODEL = Gauge("model_version", "version in the registry", ["model"])
DB_ERRORS = Counter("db_errors_total", "requests that were not saved")


def update_drift():
    new = read_last_predictions(1000)
    DRIFT_ROWS.set(len(new))
    if len(new) >= MIN_REQUESTS:
        for col, value in check_drift(new).items():
            DRIFT.labels(col).set(value)


def drift_loop(seconds):
    while True:
        try:
            update_drift()
        except Exception as e:
            print("drift check failed:", str(e)[:200])
        time.sleep(seconds)


def start_drift_thread(seconds=60):
    threading.Thread(target=drift_loop, args=(seconds,), daemon=True).start()
