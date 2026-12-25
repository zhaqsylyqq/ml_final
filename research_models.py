# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# can a bigger model or better parameters help? only cross-validation on train, test is not used
# 1. FT-Transformer: every column is a token, attention looks how columns work together
# 2. Optuna: 20 tries of lightgbm parameters. we check the best ones on ANOTHER split, else it is self-deception
# run: python research_models.py transformer   and   python research_models.py optuna   (needs gpu, about 5 minutes)

import json
import os
import sys

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from torch import nn

import train as tr
from compare_models import fit_lightgbm, fit_network
from src.features import CAT_COLS, FEATURES_A, FEATURES_B, SEED, Preprocessor
from src.models import PRICE_PARAMS, QUANTILES, lgb_params
from src.net import TableNet

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FILE = "models/research_models.json"


def get_folds(seed):
    df, old, _ = tr.load_data()
    train = df.iloc[tr.split_data(df)[0]].reset_index(drop=True)
    folds = []
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(train, train["model"]):
        part_a, part_b = pd.concat([train.iloc[a], old]), tr.price_train(train.iloc[a], old)
        prep_a, prep_b = Preprocessor().fit(part_a), Preprocessor().fit(part_b)
        folds.append((b, (prep_a.transform(part_a)[FEATURES_A], part_a["log_mileage"], prep_a.transform(train.iloc[b])[FEATURES_A],
                          prep_b.transform(part_b)[FEATURES_B], np.log(part_b["price"]), prep_b.transform(train.iloc[b])[FEATURES_B])))
    return train, folds


class Transformer(nn.Module):
    def __init__(self, sizes, n_numbers, n_out, width=64):
        super().__init__()
        self.emb = nn.ModuleList([nn.Embedding(n, width) for n in sizes])
        self.weight = nn.Parameter(torch.randn(n_numbers, width) * 0.1)
        self.bias = nn.Parameter(torch.randn(n_numbers, width) * 0.1)
        self.answer = nn.Parameter(torch.randn(1, 1, width) * 0.1)  # extra token, it collects the answer
        layer = nn.TransformerEncoderLayer(width, 4, 128, 0.1, "gelu", batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, n_out))

    def forward(self, cats, nums):
        tokens = [self.answer.expand(len(cats), -1, -1)]
        tokens += [e(cats[:, i])[:, None] for i, e in enumerate(self.emb)]
        tokens.append(nums[:, :, None] * self.weight + self.bias)
        return self.head(self.body(torch.cat(tokens, dim=1))[:, 0])


def fit_transformer(X, y, T, quantiles, epochs=20):
    torch.manual_seed(SEED)
    table = TableNet(quantiles)  # only for the same preparation of columns
    table.num_cols = [c for c in X.columns if c not in CAT_COLS]
    table.median = X[table.num_cols].median()
    table.mean, table.std = X[table.num_cols].mean(), X[table.num_cols].std() + 1e-6
    cats, nums = [torch.tensor(v).to(DEVICE) for v in table.prepare(X)]
    target = torch.tensor(((y - y.mean()) / y.std()).to_numpy("float32")).to(DEVICE)[:, None]
    q = torch.tensor(quantiles).to(DEVICE)
    net = Transformer([len(X[c].cat.categories) + 1 for c in CAT_COLS], nums.shape[1], len(quantiles)).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=(len(target) // 512 + 1) * epochs)
    for _ in range(epochs):
        for i in torch.randperm(len(target)).to(DEVICE).split(512):
            err = target[i] - net(cats[i], nums[i])
            loss = torch.maximum(q * err, (q - 1) * err).mean()  # pinball loss
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            plan.step()
    net.eval()
    cats, nums = [torch.tensor(v).to(DEVICE) for v in table.prepare(T)]
    with torch.no_grad():
        out = [net(a, b) for a, b in zip(cats.split(2048), nums.split(2048))]
    return torch.cat(out).cpu().numpy() * y.std() + y.mean()


def run_transformer():
    train, folds = get_folds(SEED)
    names = ["lightgbm", "neural network", "transformer"]
    pred_a = {n: np.zeros((len(train), 3)) for n in names}
    pred_b = {n: np.zeros(len(train)) for n in names}
    for b, data in folds:
        XA, ya, TA, XB, yb, TB = data
        pred_a["lightgbm"][b], pred_b["lightgbm"][b] = fit_lightgbm(*data)
        pred_a["neural network"][b], pred_b["neural network"][b] = fit_network(*data)
        pred_a["transformer"][b] = fit_transformer(XA, ya, TA, QUANTILES)
        pred_b["transformer"][b] = fit_transformer(XB, yb, TB, [0.5])[:, 0]
        print("fold is ready", flush=True)
    result = {}
    for group in [names[:1], names[1:2], names[2:], names[:2], names]:
        q = np.exp(np.sort(sum(pred_a[n] for n in group) / len(group), axis=1))
        p = np.exp(sum(pred_b[n] for n in group) / len(group))
        m, pm = tr.mileage_metrics(train["mileage"], q), tr.price_metrics(train["price"], p)
        result[" + ".join(group)] = {"A_pinball": m["pinball"], "A_MAE": m["MAE"], "B_MAPE": pm["MAPE"], "B_R2": pm["R2"]}
    return result


def lgb_error(which, params, train, folds):
    errors = []
    for b, (XA, ya, TA, XB, yb, TB) in folds:
        if which == "A":
            y = train["mileage"].iloc[b].to_numpy()
            for q in QUANTILES:
                m = lgb.LGBMRegressor(**lgb_params(objective="quantile", alpha=q, **params)).fit(XA, ya)
                errors.append(tr.pinball(y, np.exp(m.predict(TA)), q))
        else:
            m = lgb.LGBMRegressor(**lgb_params(**{**PRICE_PARAMS, **params})).fit(XB, yb)
            errors.append(tr.mape(train["price"].iloc[b].to_numpy(), np.exp(m.predict(TB))))
    return float(np.mean(errors))


def run_optuna(tries=20):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    train, folds = get_folds(SEED)
    train, other = get_folds(SEED + 1)
    result = {}
    for which in ["A", "B"]:
        def error(trial, which=which):
            params = {"n_estimators": trial.suggest_int("n_estimators", 200, 1200 if which == "B" else 700),
                      "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.12, log=True),
                      "num_leaves": trial.suggest_int("num_leaves", 7, 95, log=True),
                      "min_child_samples": trial.suggest_int("min_child_samples", 5, 100, log=True),
                      "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1),
                      "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 30, log=True),
                      "subsample": trial.suggest_float("subsample", 0.6, 1)}
            return lgb_error(which, params, train, folds[:3])
        study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=SEED))
        study.optimize(error, n_trials=tries)
        result[which] = {"tries": tries, "ours": lgb_error(which, {}, train, other),
                         "tuned": lgb_error(which, study.best_params, train, other), "params": study.best_params}
        print(which, result[which], flush=True)
    return result


if __name__ == "__main__":
    part = sys.argv[1]
    answer = run_transformer() if part == "transformer" else run_optuna()
    print(json.dumps(answer, indent=1))
    old = {}
    if os.path.exists(FILE):
        with open(FILE) as f:
            old = json.load(f)
    with open(FILE, "w") as f:
        json.dump({**old, part: answer}, f, indent=2)
