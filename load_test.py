# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# load test: many users ask the api at the same time. run: python load_test.py --users 10 --requests 300

import argparse
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

parser = argparse.ArgumentParser()
parser.add_argument("--url", default=os.getenv("API_URL", "http://127.0.0.1:8000"))
parser.add_argument("--users", type=int, default=10)
parser.add_argument("--requests", type=int, default=300)
args = parser.parse_args()

with open("data/demo/examples.json", encoding="utf-8") as f:
    cars = [e["car"] for e in json.load(f)]


def one_request(i):
    # demo cars with a bit different mileage and price
    rng = random.Random(i)
    car = dict(rng.choice(cars))
    car["mileage"] = int(car["mileage"] * rng.uniform(0.6, 1.4))
    car["price"] = int(car["price"] * rng.uniform(0.8, 1.2))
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
