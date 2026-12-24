# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# drift: are new requests similar to the training data? PSI for numbers

import json

import numpy as np

DRIFT_COLS = ["mileage", "price", "year"]
MIN_REQUESTS = 100
PSI_LIMIT = 0.2


def make_reference(train, bins=10):
    # save only borders and shares, not the data
    ref = {}
    for col in DRIFT_COLS:
        edges = np.unique(np.quantile(train[col], np.linspace(0, 1, bins + 1)))[1:-1]
        ref[col] = {"edges": edges.tolist(), "share": shares(train[col], edges).tolist()}
    return ref


def shares(values, edges):
    # every value goes to one of the bins
    index = np.searchsorted(edges, np.asarray(values, dtype=float), side="right")
    return np.bincount(index, minlength=len(edges) + 1) / len(values)


def psi(values, ref):
    # 0 = same distribution, above 0.2 = strong shift
    a = np.clip(np.array(ref["share"]), 0.001, None)
    b = np.clip(shares(values, np.array(ref["edges"])), 0.001, None)
    return float(np.sum((b - a) * np.log(b / a)))


def check_drift(new, path="models/reference.json"):
    with open(path) as f:
        ref = json.load(f)
    return {col: round(psi(new[col], ref[col]), 4) for col in DRIFT_COLS}
