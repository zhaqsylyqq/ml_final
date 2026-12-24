# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# which algorithm is the best for models A and B? 5-fold cross-validation, only on train (test is not used here)
# run: python compare_models.py   (needs some minutes, faster with gpu)

import itertools
import json
import os
import sys

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBRegressor

import train as tr
from src.features import CAT_COLS, FEATURES_A, FEATURES_B, SEED, Preprocessor
from src.models import PRICE_PARAMS, QUANTILES, lgb_params
from src.net import TableNet


def fit_lightgbm(XA, ya, TA, XB, yb, TB):
    q = [lgb.LGBMRegressor(**lgb_params(objective="quantile", alpha=a)).fit(XA, ya).predict(TA) for a in QUANTILES]
    return np.column_stack(q), lgb.LGBMRegressor(**lgb_params(**PRICE_PARAMS)).fit(XB, yb).predict(TB)


def fit_xgboost(XA, ya, TA, XB, yb, TB):
    params = dict(tree_method="hist", enable_categorical=True, learning_rate=0.04, max_depth=6, min_child_weight=10,
                  subsample=0.8, colsample_bytree=0.7, reg_lambda=2, n_jobs=6, random_state=SEED)
    a = XGBRegressor(n_estimators=450, objective="reg:quantileerror", quantile_alpha=QUANTILES, **params).fit(XA, ya)
    return a.predict(TA), XGBRegressor(n_estimators=900, **params).fit(XB, yb).predict(TB)


def fit_catboost(XA, ya, TA, XB, yb, TB):
    import torch
    from catboost import CatBoostRegressor
    # catboost wants text without empty values
    XA, TA, XB, TB = [x.assign(**{c: x[c].astype(object).fillna("other").astype(str) for c in CAT_COLS}) for x in [XA, TA, XB, TB]]
    params = dict(verbose=0, random_seed=SEED, cat_features=CAT_COLS, learning_rate=0.08, depth=6, max_ctr_complexity=1,
                  allow_writing_files=False,
                  task_type="GPU" if torch.cuda.is_available() else "CPU")
    q = [CatBoostRegressor(iterations=600, loss_function=f"Quantile:alpha={a}", **params).fit(XA, ya).predict(TA)
         for a in QUANTILES]
    return np.column_stack(q), CatBoostRegressor(iterations=1500, loss_function="RMSE", **params).fit(XB, yb).predict(TB)


def fit_network(XA, ya, TA, XB, yb, TB):
    return TableNet(QUANTILES).fit(XA, ya).predict(TA), TableNet([0.5]).fit(XB, yb).predict(TB)[:, 0]


MODELS = {"lightgbm": fit_lightgbm, "xgboost": fit_xgboost, "catboost": fit_catboost, "neural network": fit_network}


def main():
    df, old, _ = tr.load_data()
    i_tr, _ = tr.split_data(df)
    train = df.iloc[i_tr].reset_index(drop=True)
    names = sys.argv[1:] or list(MODELS)
    pred_a = {n: np.zeros((len(train), 3)) for n in names}
    pred_b = {n: np.zeros(len(train)) for n in names}
    for k, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(train, train["model"])):
        part_a = pd.concat([train.iloc[a], old])
        part_b = tr.price_train(train.iloc[a], old)
        prep_a, prep_b = Preprocessor().fit(part_a), Preprocessor().fit(part_b)
        data = (prep_a.transform(part_a)[FEATURES_A], part_a["log_mileage"], prep_a.transform(train.iloc[b])[FEATURES_A],
                prep_b.transform(part_b)[FEATURES_B], np.log(part_b["price"]), prep_b.transform(train.iloc[b])[FEATURES_B])
        for n in names:
            pred_a[n][b], pred_b[n][b] = MODELS[n](*data)
            print("fold", k + 1, n, "is ready", flush=True)

    # one model or the average of several models (in log scale)
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(tr.EXPERIMENT)
    rows = {}
    for size in range(1, len(names) + 1):
        for group in itertools.combinations(names, size):
            q = np.exp(np.sort(sum(pred_a[n] for n in group) / size, axis=1))
            p = np.exp(sum(pred_b[n] for n in group) / size)
            m, pm = tr.mileage_metrics(train["mileage"], q), tr.price_metrics(train["price"], p)
            name = " + ".join(group)
            rows[name] = {"A_MAE": m["MAE"], "A_pinball": m["pinball"], "A_coverage80": m["coverage80"],
                          "B_MAE": pm["MAE"], "B_MAPE": pm["MAPE"], "B_R2": pm["R2"]}
            tr.log_run("CV " + name, {"stage": "cross-validation", "models": size}, rows[name])
    print(pd.DataFrame(rows).T.sort_values("A_pinball").round(3).to_string())
    with open("models/cv_models.json", "w") as f:
        json.dump(rows, f, indent=2, default=float)


if __name__ == "__main__":
    main()
