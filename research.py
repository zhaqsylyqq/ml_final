# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# research questions about our data and model C. nothing here changes the models. run: python research.py
# 1. can we find real rollbacks in old and new ads?   2. how far is model C from the best possible model?
# 3. will more data help?   4. how much money does a rollback give?   5. what if rollbacks are rare?
# 6. models without labels   7. is the difference between models real?

import json
import warnings

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import KFold
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

import train as tr
from src.features import FEATURES_A, SEED, Preprocessor, add_mileage_features
from src.models import MileageModel, PriceModel, lgb_params
from src.risk import MIN_AGE, RISK_FEATURES

warnings.filterwarnings("ignore")
LEVELS = np.array([0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95])


def bootstrap(values, rounds=2000):
    rng = np.random.default_rng(SEED)
    means = [rng.choice(values, len(values)).mean() for _ in range(rounds)]
    return [float(x) for x in np.quantile(means, [0.025, 0.975])]


def same_cars(df, old):
    # the same car in two datasets: model, year, engine, gearbox, color and city are equal, and only one such car in each
    # control: the same, but color AND city are different, so it is surely another car
    ads = pd.concat([df, old])
    ads = ads[(ads["color"] != "unknown") & (ads["region"] != "other")]
    car = ["model", "year", "engine_l", "gearbox"]
    full = car + ["color", "region"]
    pairs, control = [], []
    for a, b in [("allcars_2024", "allcars_2025"), ("allcars_2024", "allcars_2026"), ("allcars_2025", "allcars_2026")]:
        one, two = ads[ads["source"] == a], ads[ads["source"] == b]
        one, two = one[~one.duplicated(full, keep=False)], two[~two.duplicated(full, keep=False)]
        pairs.append(one.merge(two, on=full, suffixes=("_a", "_b")))
        both = one.merge(two, on=car, suffixes=("_a", "_b"))
        both = both[(both["color_a"] != both["color_b"]) & (both["region_a"] != both["region_b"])]
        control.append(both.sample(frac=1, random_state=SEED).drop_duplicates("ad_id_a"))
    result = {}
    for name, table in [("pairs", pd.concat(pairs)), ("control", pd.concat(control))]:
        drop = (table["mileage_b"] < 0.7 * table["mileage_a"]).to_numpy()
        close = (table["mileage_b"] - table["mileage_a"]).between(0, 40000).to_numpy()
        result[name] = {"n": len(table), "drop30": float(drop.mean()), "drop30_95": bootstrap(drop),
                        "normal_growth": float(close.mean()), "normal_growth_95": bootstrap(close)}
    return result


def best_possible(train, old, test):
    # we take the full distribution of mileage from model A and create a world where it is 100% true
    # in this world bayes formula gives the best possible answer. no model can be better there
    full = pd.concat([train, old])
    prep = Preprocessor().fit(full)
    X = prep.transform(full)[FEATURES_A]
    cars = prep.transform(test[test["age"] >= MIN_AGE])[FEATURES_A]
    q = [lgb.LGBMRegressor(**lgb_params(objective="quantile", alpha=a)).fit(X, full["log_mileage"]).predict(cars) for a in LEVELS]
    q = np.sort(np.column_stack(q), axis=1)
    # add the ends of the distribution
    low, high = q[:, 0] - 1.2 * (q[:, 2] - q[:, 0]), q[:, -1] + 1.2 * (q[:, -1] - q[:, -3])
    q = np.column_stack([low, q, high]) + np.arange(11) * 1e-4
    p = np.concatenate([[0], LEVELS, [1]])
    density = np.diff(p) / np.diff(q, axis=1)
    rows, n = np.arange(len(q)), len(q)

    def chance(y):
        part = (y[:, None] >= q).sum(axis=1) - 1
        inside = (part >= 0) & (part < 10)
        return np.where(inside, density[rows, part.clip(0, 9)], 0) + 0.02

    rng = np.random.default_rng(SEED)
    result = {}
    for low, high in [(0.1, 0.3), (0.3, 0.6), (0.6, 0.8)]:
        scores = []
        for _ in range(10):
            u = rng.random(n)
            km = np.array([np.interp(u[i], p, q[i]) for i in range(n)])
            label = rng.random(n) < 0.3
            seen = np.where(label, km + np.log(1 - rng.uniform(low, high, n)), km)
            rolled = np.mean([chance(seen - np.log(1 - c)) for c in np.linspace(low, high, 25)], axis=0)
            scores.append(average_precision_score(label, rolled / chance(seen)))
        result[f"{int(low * 100)}-{int(high * 100)}%"] = float(np.mean(scores))
    return result


def learning_curve(train, old):
    result = {}
    for share in [0.1, 0.25, 0.5, 1.0]:
        km, price = [], []
        for a, b in KFold(3, shuffle=True, random_state=SEED).split(train):
            part = train.iloc[a].sample(frac=share, random_state=SEED)
            more = old.sample(frac=share, random_state=SEED)
            val = train.iloc[b]
            q = MileageModel(use_net=False).fit(pd.concat([part, more])).predict(val)
            km.append(tr.mileage_metrics(val["mileage"], q)["MAE"])
            p = PriceModel(use_net=False).fit(tr.price_train(part, more)).predict(val)
            price.append(tr.price_metrics(val["price"], p)["MAPE"])
        result[str(share)] = {"n": int(share * (len(train) * 2 / 3 + len(old))), "mileage_MAE": float(np.mean(km)),
                              "price_MAPE": float(np.mean(price))}
    return result


def money(test):
    # the fair price of the same car with the real mileage and with a smaller one
    model = joblib.load("models/price.joblib")
    cars = test[test["age"] >= MIN_AGE]
    before = model.predict(cars)
    result = {}
    for cut in [0.3, 0.5]:
        gain = model.predict(add_mileage_features(cars.assign(mileage=cars["mileage"] * (1 - cut)))) - before
        result[f"cut {int(cut * 100)}%"] = {"median": float(np.median(gain)), "percent": float(np.median(gain / before) * 100),
                                            "q25": float(np.quantile(gain, 0.25)), "q75": float(np.quantile(gain, 0.75))}
        by_model = pd.Series(gain, index=cars["model"]).groupby(level=0).agg(["size", "median"])
        top = by_model[by_model["size"] >= 40].sort_values("median", ascending=False).head(6)
        result[f"cut {int(cut * 100)}%"]["top"] = {k: float(v) for k, v in top["median"].items()}
    return result


def rare_rollbacks(y, s, high):
    # our test has 30% of rollbacks. recall and false alarms stay the same, so precision can be counted for any share
    recall, false = (s[y == 1] >= high).mean(), (s[y == 0] >= high).mean()
    return {str(p): float(p * recall / (p * recall + (1 - p) * false)) for p in [0.05, 0.1, 0.2, 0.3]}


def calibration(y, s):
    table = pd.DataFrame({"s": s, "y": y}).groupby(pd.qcut(s, 10, labels=False)).agg(score=("s", "mean"), real=("y", "mean"))
    return {"table": table.to_dict("list"), "error": float((table["score"] - table["real"]).abs().mean())}


def without_labels(c_train, c_test):
    # these models see only honest cars and look for strange ones
    honest = c_train.loc[c_train["label"] == 0, RISK_FEATURES]
    scaler = StandardScaler().fit(honest)
    a, b, y = scaler.transform(honest), scaler.transform(c_test[RISK_FEATURES]), c_test["label"]
    lof = LocalOutlierFactor(n_neighbors=50, novelty=True).fit(a)
    auto = []
    for seed in range(3):
        net = MLPRegressor(hidden_layer_sizes=(16, 2, 16), max_iter=60, random_state=seed).fit(a, a)
        auto.append(average_precision_score(y, ((net.predict(b) - b) ** 2).mean(axis=1)))
    return {"local outlier factor": float(average_precision_score(y, -lof.score_samples(b))), "autoencoder": float(np.mean(auto))}


def real_difference(y, scores, rounds=1000):
    # paired bootstrap: both models get the same random cars
    rng = np.random.default_rng(SEED)
    result = {}
    for name in scores:
        if name == "C lightgbm":
            continue
        diff = []
        for _ in range(rounds):
            i = rng.integers(0, len(y), len(y))
            diff.append(average_precision_score(y[i], scores["C lightgbm"][i]) - average_precision_score(y[i], scores[name][i]))
        low, high = np.quantile(diff, [0.025, 0.975])
        result[name] = {"diff": float(np.mean(diff)), "low": float(low), "high": float(high), "real": bool(low > 0 or high < 0)}
    return result


def main():
    df, old, _ = tr.load_data()
    i, j = tr.split_data(df)
    train, test = df.iloc[i].reset_index(drop=True), df.iloc[j].reset_index(drop=True)
    cache = joblib.load("data/eval_cache.joblib")
    c_train, c_test = cache["c_train"], cache["c_test"]
    y = c_test["label"].to_numpy()
    risk = joblib.load("models/risk.joblib")
    s = risk.predict_proba(c_test)
    # threshold from the price of mistakes: warn if probability > false_alarm / (false_alarm + missed)
    cost = {level: float((1 - t) / t) for level, t in risk.thresholds.items()}
    out = {"same_cars": same_cars(df, old), "best_possible": best_possible(train, old, test),
           "learning_curve": learning_curve(train, old), "money": money(test),
           "rare_rollbacks": rare_rollbacks(y, s, risk.thresholds["high"]), "calibration": calibration(y, s),
           "without_labels": without_labels(c_train, c_test),
           "real_difference": real_difference(y, cache["scores"]), "missed_vs_false_alarm": cost}
    with open("models/research.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
