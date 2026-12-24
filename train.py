# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# train models A (mileage), B (price), C (rollback risk) + baselines, log everything to mlflow
# run: python train.py

import json
import os
import warnings

import joblib
import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (average_precision_score, mean_absolute_error, precision_recall_curve, r2_score,
                             roc_auc_score)
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features import FEATURES_A, FEATURES_B, SEED, Preprocessor, clean_listings, make_features
from src.models import MileageModel, PriceModel, RiskModel, lgb_params, linear_matrix
from src.risk import RISK_FEATURES, risk_features, simulate_rollback

warnings.filterwarnings("ignore")
EXPERIMENT = "kolesa-odometer"
N_FOLDS = 5


# ---------- data ----------

def load_data():
    # df = ads of 2025-2026 (train and test). old = ads of 2020, only extra training data for model A
    raw = pd.read_csv("data/listings.csv")
    clean, log = clean_listings(raw[raw["snap_year"] >= 2025])
    df = make_features(clean)
    df["source"] = clean["source"]
    old_clean, _ = clean_listings(raw[raw["snap_year"] == 2020], min_ads=1)
    old = make_features(old_clean)
    old["kolesa_avg"] = old_clean["kolesa_avg"]
    old = old[old["model"].isin(df["model"].unique())].reset_index(drop=True)
    return df, old, log


def split_data(df):
    idx = np.arange(len(df))
    return train_test_split(idx, test_size=0.2, random_state=SEED, stratify=df["model"])


# ---------- metrics ----------

def mape(y, p):
    return float(np.mean(np.abs(y - p) / y) * 100)


def pinball(y, p, q):
    d = y - p
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))


def mileage_metrics(y, q):
    y = np.asarray(y)
    return {
        "MAE": float(mean_absolute_error(y, q[:, 1])),
        "MAPE": mape(y, q[:, 1]),
        "pinball": (pinball(y, q[:, 0], 0.1) + pinball(y, q[:, 1], 0.5) + pinball(y, q[:, 2], 0.9)) / 3,
        "coverage80": float(np.mean((y >= q[:, 0]) & (y <= q[:, 2])) * 100),
        "width": float(np.mean(q[:, 2] - q[:, 0])),
    }


def price_metrics(y, p):
    return {"MAE": float(mean_absolute_error(y, p)), "MAPE": mape(np.asarray(y), np.asarray(p)),
            "R2": float(r2_score(y, p))}


# ---------- baselines ----------

def median_baseline(train, test):
    # quantiles of mileage in the group model x year, if group is small then only model
    out = np.zeros((len(test), 3))
    groups = train.groupby(["model", "year"])["mileage"]
    small = train.groupby("model")["mileage"]
    for j, q in enumerate([0.1, 0.5, 0.9]):
        by_year = groups.quantile(q)[groups.size() >= 5]
        by_model = small.quantile(q)
        key = pd.MultiIndex.from_arrays([test["model"], test["year"]])
        val = pd.Series(by_year.reindex(key).to_numpy(), index=test.index)
        out[:, j] = val.fillna(test["model"].map(by_model))
    return out


def point_to_quantiles(model, X_train, y_train, X_test):
    # linear model and forest give one number, so range = number + quantiles of cv errors
    resid = np.zeros(len(y_train))
    for a, b in KFold(N_FOLDS, shuffle=True, random_state=SEED).split(X_train):
        model.fit(X_train.iloc[a], y_train.iloc[a])
        resid[b] = y_train.iloc[b] - model.predict(X_train.iloc[b])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    lo, hi = np.quantile(resid, [0.1, 0.9])
    return np.exp(np.column_stack([pred + lo, pred, pred + hi]))


def log_run(name, params, metrics, figure=None):
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params(params)
        mlflow.log_param("seed", SEED)
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
        if figure is not None:
            mlflow.log_artifact(figure)
        return run.info.run_id


# ---------- mlflow registry ----------

class Wrapper(mlflow.pyfunc.PythonModel):
    # simple wrapper so our own class can live in the registry
    def load_context(self, context):
        self.model = joblib.load(context.artifacts["model"])

    def predict(self, context, model_input, params=None):
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(model_input)
        return self.model.predict(model_input)


def register(run_id, model, file, reg_name, note):
    joblib.dump(model, f"models/{file}")
    with mlflow.start_run(run_id=run_id):
        info = mlflow.pyfunc.log_model(name="model", python_model=Wrapper(), artifacts={"model": f"models/{file}"},
                                       code_paths=["src"], pip_requirements=["lightgbm", "scikit-learn", "pandas"])
    version = mlflow.register_model(info.model_uri, reg_name).version
    client = MlflowClient()
    client.set_registered_model_alias(reg_name, "champion", version)
    client.update_model_version(reg_name, version, description=note)
    print("registered", reg_name, "version", version, "-> champion")
    return int(version)


# ---------- out-of-fold predictions ----------

def fit_folds(train, old):
    # fold models: every car gets predictions from models that never saw it
    folds = []
    fold_id = np.zeros(len(train), dtype=int)
    split = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(train, train["model"])
    for k, (a, b) in enumerate(split):
        part = train.iloc[a]
        folds.append((MileageModel().fit(pd.concat([part, old])), PriceModel().fit(part)))
        fold_id[b] = k
    return folds, fold_id


def predict_folds(folds, fold_id, df):
    q = np.zeros((len(df), 3))
    fair = np.zeros(len(df))
    for k, (a, b) in enumerate(folds):
        m = fold_id == k
        q[m] = a.predict(df[m])
        fair[m] = b.predict(df[m])
    return q, fair


def compare_with_kolesa(old):
    # kolesa.kz shows its own average price for a car, we have it only in the 2020 dataset
    # so here we train the same price model on 2020 ads (5 folds) and compare on the same cars
    part = old[old["kolesa_avg"].notna()].reset_index(drop=True)
    pred = np.zeros(len(part))
    for a, b in KFold(N_FOLDS, shuffle=True, random_state=SEED).split(part):
        pred[b] = PriceModel().fit(part.iloc[a]).predict(part.iloc[b])
    return {"kolesa average price": price_metrics(part["price"], part["kolesa_avg"]),
            "our lightgbm": price_metrics(part["price"], pred)}, len(part)


def choose_thresholds(y, score):
    # HIGH: precision at least 80%. MEDIUM: catch 75% of rollbacks
    prec, rec, thr = precision_recall_curve(y, score)
    prec, rec = prec[:-1], rec[:-1]
    ok = (prec >= 0.80) & (rec >= 0.05)
    high = thr[ok][0] if ok.any() else np.quantile(score, 0.95)
    medium = thr[rec >= 0.75][-1]
    return min(medium, high * 0.9), high


def risk_metrics(y, score, medium, high):
    y = np.asarray(y)
    is_high = score >= high
    is_med = score >= medium
    return {
        "PR_AUC": average_precision_score(y, score),
        "ROC_AUC": roc_auc_score(y, score),
        "recall_high": is_high[y == 1].mean(),
        "precision_high": y[is_high].mean() if is_high.any() else 0.0,
        "recall_medium": is_med[y == 1].mean(),
        "precision_medium": y[is_med].mean(),
        "false_alarm_high": is_high[y == 0].mean(),
    }


def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports/figures", exist_ok=True)
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(EXPERIMENT)

    df, old, clean_log = load_data()
    tr, te = split_data(df)
    train, test = df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)
    print("clean ads:", len(df), "train:", len(train), "test:", len(test), "extra 2020 ads for model A:", len(old))
    results = {"n_ads": len(df), "n_train": len(train), "n_test": len(test), "n_old": len(old), "clean_log": clean_log}

    prep = Preprocessor().fit(train)

    # ---------- model A ----------
    y = test["mileage"]
    XA_tr = linear_matrix(train, prep, FEATURES_A)
    XA_te = linear_matrix(test, prep, FEATURES_A, XA_tr.columns)
    table_a = {}
    preds_a = {"A median model x year": median_baseline(train, test)}
    preds_a["A linear regression"] = point_to_quantiles(LinearRegression(), XA_tr, train["log_mileage"], XA_te)
    rf = RandomForestRegressor(n_estimators=100, min_samples_leaf=5, max_features=0.4, n_jobs=10, random_state=SEED)
    preds_a["A random forest"] = point_to_quantiles(rf, XA_tr, train["log_mileage"], XA_te)
    model_a = MileageModel().fit(pd.concat([train, old]))
    preds_a["A lightgbm quantile (raw)"] = model_a.predict(test)

    # out-of-fold predictions for train, then make the 80% range honest
    folds, fold_id = fit_folds(train, old)
    q_oof, fair_oof = predict_folds(folds, fold_id, train)
    model_a.calibrate(q_oof, train["mileage"].to_numpy())
    for fold in folds:
        fold[0].shift = model_a.shift
    results["range_shift"] = model_a.shift
    preds_a["A lightgbm quantile"] = model_a.predict(test)

    run_a = None
    for name, q in preds_a.items():
        table_a[name] = mileage_metrics(y, q)
        run_id = log_run(name, {"model": "A mileage", "features": len(FEATURES_A)}, table_a[name])
        if name == "A lightgbm quantile":
            run_a = run_id
    results["A"] = table_a
    print(pd.DataFrame(table_a).T.round(1).to_string())

    # ---------- model B ----------
    yb = test["price"]
    XB_tr = linear_matrix(train, prep, FEATURES_B)
    XB_te = linear_matrix(test, prep, FEATURES_B, XB_tr.columns)
    ly = np.log(train["price"])
    ridge = Ridge(alpha=1.0).fit(XB_tr, ly)
    rf_b = RandomForestRegressor(n_estimators=150, min_samples_leaf=3, max_features=0.4, n_jobs=10,
                                 random_state=SEED).fit(XB_tr, ly)
    model_b = PriceModel().fit(train).set_range(ly - np.log(fair_oof))
    table_b = {}
    preds_b = {"B ridge": np.exp(ridge.predict(XB_te)), "B random forest": np.exp(rf_b.predict(XB_te)),
               "B lightgbm": model_b.predict(test)}
    run_b = None
    for name, p in preds_b.items():
        table_b[name] = price_metrics(yb, p)
        run_id = log_run(name, {"model": "B price", "features": len(FEATURES_B)}, table_b[name])
        if name == "B lightgbm":
            run_b = run_id
    low, _, high = model_b.predict_range(test)
    results["price_range_coverage"] = float(np.mean((yb >= low) & (yb <= high)) * 100)
    results["B"] = table_b
    results["B_2020"], results["n_2020"] = compare_with_kolesa(old)
    for name, m in results["B_2020"].items():
        log_run("B 2020 " + name, {"model": "B price", "data": "2020"}, m)
    print(results["B_2020"], results["n_2020"])
    print(pd.DataFrame(table_b).T.round(3).to_string())

    # ---------- model C ----------
    sim_tr = simulate_rollback(train.assign(row=np.arange(len(train))), seed=SEED)
    sim_te = simulate_rollback(test.assign(row=np.arange(len(test))), seed=SEED + 1)
    q, fair = predict_folds(folds, fold_id[sim_tr["row"]], sim_tr)
    c_tr = risk_features(sim_tr, q[:, 0], q[:, 1], q[:, 2], fair).reset_index(drop=True)
    q = model_a.predict(sim_te)
    c_te = risk_features(sim_te, q[:, 0], q[:, 1], q[:, 2], model_b.predict(sim_te)).reset_index(drop=True)

    c_params = dict(n_estimators=150, learning_rate=0.04, num_leaves=7, min_child_samples=40)
    y_tr, y_te = c_tr["label"], c_te["label"]
    oof_lgb = np.zeros(len(c_tr))
    oof_log = np.zeros(len(c_tr))
    logreg = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))
    for a, b in StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(c_tr, y_tr):
        oof_lgb[b] = RiskModel(**c_params).fit(c_tr.iloc[a]).predict_proba(c_tr.iloc[b])
        logreg.fit(c_tr.iloc[a][RISK_FEATURES], y_tr.iloc[a])
        oof_log[b] = logreg.predict_proba(c_tr.iloc[b][RISK_FEATURES])[:, 1]
    logreg.fit(c_tr[RISK_FEATURES], y_tr)
    model_c = RiskModel(**c_params).fit(c_tr).set_thresholds(*choose_thresholds(y_tr, oof_lgb))

    # unsupervised baseline: no labels at all
    iso = make_pipeline(SimpleImputer(strategy="median"), IsolationForest(n_estimators=300, random_state=SEED))
    iso.fit(c_tr[RISK_FEATURES])
    iso_tr, iso_te = -iso.score_samples(c_tr[RISK_FEATURES]), -iso.score_samples(c_te[RISK_FEATURES])
    # simple rule baseline: only the mileage gap
    scores = {
        "C rule: only mileage gap": (-c_tr["log_gap"].to_numpy(), -c_te["log_gap"].to_numpy()),
        "C isolation forest": (iso_tr, iso_te),
        "C logistic regression": (oof_log, logreg.predict_proba(c_te[RISK_FEATURES])[:, 1]),
        "C lightgbm": (oof_lgb, model_c.predict_proba(c_te)),
    }
    table_c = {}
    run_c = None
    for name, (s_tr, s_te) in scores.items():
        med, high_t = choose_thresholds(y_tr, s_tr) if name != "C lightgbm" else (
            model_c.thresholds["medium"], model_c.thresholds["high"])
        table_c[name] = risk_metrics(y_te, s_te, med, high_t)
        table_c[name]["cv_PR_AUC"] = average_precision_score(y_tr, s_tr)
        run_id = log_run(name, {"model": "C risk", "features": len(RISK_FEATURES), "rollback_share": 0.3}, table_c[name])
        if name == "C lightgbm":
            run_c = run_id
    results["C"] = table_c
    results["thresholds"] = model_c.thresholds
    print(pd.DataFrame(table_c).T.round(3).to_string())

    # what gives the signal: remove groups of features
    groups = {"without price": ["price_resid"],
              "without mileage gap": ["gap_z", "log_gap", "below_q10", "km_per_year_all"]}
    results["C_ablation"] = {}
    for name, drop in groups.items():
        keep = [f for f in RISK_FEATURES if f not in drop]
        m = lgb.LGBMClassifier(**lgb_params(**c_params)).fit(c_tr[keep], y_tr)
        pr = average_precision_score(y_te, m.predict_proba(c_te[keep])[:, 1])
        results["C_ablation"][name] = float(pr)
        log_run("C lightgbm " + name, {"model": "C risk", "features": len(keep)}, {"PR_AUC": pr})
    print("ablation:", results["C_ablation"])

    s_te = scores["C lightgbm"][1]
    results["recall_by_cut"] = {}
    for lo, hi in [(0.3, 0.4), (0.4, 0.5), (0.5, 0.6)]:
        m = (c_te["label"] == 1) & c_te["cut"].between(lo, hi)
        results["recall_by_cut"][f"{int(lo * 100)}-{int(hi * 100)}%"] = {
            "n": int(m.sum()), "high": float((s_te[m] >= model_c.thresholds["high"]).mean()),
            "medium": float((s_te[m] >= model_c.thresholds["medium"]).mean())}
    print("recall by cut:", results["recall_by_cut"])

    # ---------- score real ads (no simulation) ----------
    q, fair = predict_folds(folds, fold_id, train)
    real_tr = risk_features(train, q[:, 0], q[:, 1], q[:, 2], fair)
    real_tr[["q10", "q50", "q90"]], real_tr["fair_price"] = q, fair
    q, fair = model_a.predict(test), model_b.predict(test)
    real_te = risk_features(test, q[:, 0], q[:, 1], q[:, 2], fair)
    real_te[["q10", "q50", "q90"]], real_te["fair_price"] = q, fair
    real = pd.concat([real_tr.assign(split="train_oof"), real_te.assign(split="test")], ignore_index=True)
    real["risk_score"] = model_c.predict_proba(real)
    real["risk_level"] = [model_c.level(s) for s in real["risk_score"]]
    real.loc[real["age"] < 3, ["risk_level"]] = "LOW"
    cols = ["ad_id", "split", "model", "year", "price", "mileage", "q10", "q50", "q90", "fair_price",
            "gap_z", "price_resid", "risk_score", "risk_level"]
    real[cols].sort_values("risk_score", ascending=False).to_csv("data/scored_ads.csv", index=False)
    results["real_levels"] = real["risk_level"].value_counts(normalize=True).round(4).to_dict()
    print("real ads levels:", results["real_levels"])

    with open("models/metrics.json", "w") as f:
        json.dump(results, f, indent=2, default=float)
    joblib.dump({"c_test": c_te, "scores": {k: v[1] for k, v in scores.items()}, "preds_a": preds_a,
                 "preds_b": preds_b, "test": test}, "data/eval_cache.joblib")

    versions = {
        "mileage": register(run_a, model_a, "mileage.joblib", "kolesa-mileage", "model A, quantile lightgbm"),
        "price": register(run_b, model_b, "price.joblib", "kolesa-price", "model B, lightgbm on log price"),
        "risk": register(run_c, model_c, "risk.joblib", "kolesa-risk", "model C, lightgbm on synthetic rollbacks"),
    }
    with open("models/model_info.json", "w") as f:
        json.dump({"versions": versions, "thresholds": model_c.thresholds, "n_train": len(train),
                   "engine_by_model": prep.engine_by_model.to_dict(),
                   "models": sorted(df["model"].unique())}, f, indent=2)


if __name__ == "__main__":
    main()
