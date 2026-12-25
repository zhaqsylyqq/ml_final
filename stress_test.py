# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# harder questions for the ready models, no training here. run: python stress_test.py
# 1. what if a seller is smarter than in our simulation?  2. how exact are our metrics?  3. is the risk logical?

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import train as tr
from src.features import SEED, add_mileage_features
from src.risk import MIN_AGE, risk_features

a, b, c = [joblib.load(f"models/{name}.joblib") for name in ["mileage", "price", "risk"]]


def risk_score(cars):
    q = a.predict(cars)
    x = risk_features(cars, q[:, 0], q[:, 1], q[:, 2], b.predict(cars))
    return c.predict_proba(x)


def attack(cars, low, high, new_price=False, round_km=False):
    # 30% of cars get a smaller mileage. new_price: the seller also asks the price of a car with such mileage
    rng = np.random.default_rng(SEED + 1)
    cars = cars.copy()
    label = rng.random(len(cars)) < 0.3
    old = cars.copy()
    km = cars["mileage"] * (1 - rng.uniform(low, high, len(cars)))
    if round_km:
        km = (km / 10000).round().clip(lower=1) * 10000
    cars["mileage"] = np.where(label, km, cars["mileage"])
    cars = add_mileage_features(cars)
    if new_price:
        cars["price"] = np.where(label, cars["price"] * b.predict(cars) / b.predict(old), cars["price"])
    return cars, label


def interval(function, n, rounds=500):
    # bootstrap: take random test cars again and again and look how the metric moves
    rng = np.random.default_rng(SEED)
    values = [function(rng.integers(0, n, n)) for _ in range(rounds)]
    return [float(x) for x in np.quantile(values, [0.025, 0.975])]


def main():
    df, _, _ = tr.load_data()
    test = df.iloc[tr.split_data(df)[1]].reset_index(drop=True)
    cars = test[test["age"] >= MIN_AGE].reset_index(drop=True)
    out = {"attacks": {}}

    cases = {"cut 30-60% (as in training)": dict(low=0.3, high=0.6),
             "cut 30-60%, round number": dict(low=0.3, high=0.6, round_km=True),
             "cut 30-60%, price is raised too": dict(low=0.3, high=0.6, new_price=True),
             "small cut 10-30%": dict(low=0.1, high=0.3),
             "big cut 60-80%": dict(low=0.6, high=0.8)}
    for name, params in cases.items():
        x, y = attack(cars, **params)
        s = risk_score(x)
        out["attacks"][name] = {"PR_AUC": average_precision_score(y, s),
                                "found_medium": float((s[y] >= c.thresholds["medium"]).mean()),
                                "found_high": float((s[y] >= c.thresholds["high"]).mean())}
        if name.startswith("cut 30-60% (as"):
            out["PR_AUC_95"] = interval(lambda i, y=y, s=s: average_precision_score(y[i], s[i]), len(y))
    print(pd.DataFrame(out["attacks"]).T.round(3).to_string())

    err = (test["mileage"] - a.predict(test)[:, 1]).abs().to_numpy()
    pct = ((test["price"] - b.predict(test)).abs() / test["price"]).to_numpy() * 100
    out["mileage_MAE_95"] = interval(lambda i: err[i].mean(), len(err))
    out["price_MAPE_95"] = interval(lambda i: pct[i].mean(), len(pct))
    print({k: np.round(v, 3).tolist() for k, v in out.items() if k.endswith("_95")})

    # the same car with a bigger mileage must not get a bigger risk, and must not cost more
    few = cars.sample(300, random_state=SEED)
    steps = np.linspace(0.3, 1.3, 11)
    risk, price = [], []
    for k in steps:
        x = add_mileage_features(few.assign(mileage=few["mileage"] * k))
        risk.append(risk_score(x))
        price.append(b.predict(x))
    up = np.diff(np.array(risk), axis=0).max(axis=0)
    more = (np.diff(np.array(price), axis=0) / np.array(price)[:-1]).max(axis=0)
    out["logic"] = {"risk_grows_more_than_0.05": float((up > 0.05).mean()), "price_grows_more_than_2%": float((more > 0.02).mean()),
                    "max_risk_jump": float(up.max())}
    print(out["logic"])
    with open("models/stress.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
