# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# load test: many users ask the api at the same time. run: python load_test.py --users 5 --requests 300
# usually it sends real ads. with --drift it sends only 3 demo cars again and again -> drift alert in grafana

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

parser = argparse.ArgumentParser()
parser.add_argument("--url", default=os.getenv("API_URL", "http://127.0.0.1:8000"))
parser.add_argument("--users", type=int, default=5)
parser.add_argument("--requests", type=int, default=300)
parser.add_argument("--drift", action="store_true")
args = parser.parse_args()


def real_ads(n):
    # random clean ads of 2025-2026
    ads = pd.read_csv("data/listings.csv", low_memory=False)
    known = requests.get(f"{args.url}/model-info", timeout=30).json()["models"]
    ads = ads[(ads["snap_year"] >= 2025) & ads["model"].isin(known) & ads["mileage"].between(1000, 900000)
              & ads["price"].between(300000, 100000000) & ads["year"].between(1985, 2026)].sample(n)
    fields = ["model", "year", "price", "mileage", "engine_l", "body", "fuel", "gearbox", "drive", "wheel", "customs", "city"]
    ads = ads[fields].astype(object).where(ads[fields].notna(), None)
    return ads.astype({"year": int, "price": int, "mileage": int}).to_dict("records")


with open("data/demo/examples.json", encoding="utf-8") as f:
    demo = [e["car"] for e in json.load(f)]
cars = demo if args.drift or not os.path.exists("data/listings.csv") else real_ads(args.requests)


def one_request(i):
    car = dict(cars[i % len(cars)])
    start = time.perf_counter()
    r = requests.post(f"{args.url}/analyze", json=car, timeout=60)
    return r.status_code, (time.perf_counter() - start) * 1000


start = time.perf_counter()
with ThreadPoolExecutor(args.users) as pool:
    answers = list(pool.map(one_request, range(args.requests)))
seconds = time.perf_counter() - start
ms = [a[1] for a in answers]
bad = sum(a[0] != 200 for a in answers)
print(f"{args.requests} requests, {args.users} users: {args.requests / seconds:.1f} requests per second, errors: {bad}")
print(f"latency: median {np.median(ms):.0f} ms, p95 {np.quantile(ms, 0.95):.0f} ms, max {max(ms):.0f} ms")
