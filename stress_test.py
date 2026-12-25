# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# harder questions for the ready models, no training here. run: python stress_test.py
# 1. what if a seller is smarter than in our simulation?  2. how exact are our metrics?  3. is the risk logical?
# 4. can we make model C always logical?

import json

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

import train as tr
from src.features import SEED, add_mileage_features
from src.models import lgb_params
from src.risk import MIN_AGE, RISK_FEATURES, risk_features

# bigger mileage and bigger price can only make the risk smaller. order is the same as in RISK_FEATURES
LOGICAL = dict(monotone_constraints=[-1, -1, 1, -1, -1, 0], monotone_constraints_method="advanced")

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


def cv_pr_auc(train, **extra):
    # 5 folds, 3 different splits
    y, scores = train["label"].to_numpy(), []
    for seed in [SEED, 1, 2]:
        oof = np.zeros(len(train))
        for fit, val in StratifiedKFold(5, shuffle=True, random_state=seed).split(train, y):
            m = lgb.LGBMClassifier(**lgb_params(**c.params, **extra)).fit(train[RISK_FEATURES].iloc[fit], y[fit])
            oof[val] = m.predict_proba(train[RISK_FEATURES].iloc[val])[:, 1]
        scores.append(average_precision_score(y, oof))
    return float(np.mean(scores))


def logic(cars):
    # we change only the mileage of a car. a bigger mileage must not give a bigger risk
    train = joblib.load("data/eval_cache.joblib")["c_train"]
    strict = lgb.LGBMClassifier(**lgb_params(**c.params, **LOGICAL)).fit(train[RISK_FEATURES], train["label"])
    few = cars.sample(300, random_state=SEED)
    now, new = [], []
    for k in np.linspace(0.3, 1.3, 11):
        x = add_mileage_features(few.assign(mileage=few["mileage"] * k))
        q = a.predict(x)
        x = risk_features(x, q[:, 0], q[:, 1], q[:, 2], b.predict(x))
        now.append(c.predict_proba(x))
        new.append(strict.predict_proba(x[RISK_FEATURES])[:, 1])
    result = {}
    for name, risk, extra in [("model C now", now, {}), ("with a logic rule", new, LOGICAL)]:
        up = np.diff(np.array(risk), axis=0).max(axis=0)
        result[name] = {"not_logical_cars": float((up > 0.05).mean()), "max_jump": float(up.max()), "PR_AUC_cv": cv_pr_auc(train, **extra)}
    return result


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

    out["logic"] = logic(cars)
    print(pd.DataFrame(out["logic"]).T.round(3).to_string())
    with open("models/stress.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
