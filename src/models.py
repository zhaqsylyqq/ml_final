# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# small classes for models A, B, C. saved with joblib / mlflow and loaded in the api

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.features import CAT_COLS, FEATURES_A, FEATURES_B, SEED, Preprocessor, one_hot
from src.net import TableNet
from src.risk import RISK_FEATURES, level, reason_text

QUANTILES = [0.1, 0.5, 0.9]


def lgb_params(**extra):
    params = dict(n_estimators=400, learning_rate=0.04, num_leaves=15, min_child_samples=20,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                  random_state=SEED, n_jobs=8, verbose=-1)
    params.update(extra)
    return params


# bigger trees for price: there is more signal there
PRICE_PARAMS = dict(objective="l1", n_estimators=1000, num_leaves=31, min_child_samples=30)


def as_numbers(X):
    # categories -> their codes, empty -> nan. lightgbm does the same inside, but again for every model
    cols = [X[c].cat.codes.replace(-1, np.nan) if c in CAT_COLS else X[c] for c in X.columns]
    return np.column_stack([c.to_numpy(dtype=float) for c in cols])


class MileageModel:
    # model A: quantiles of log(mileage). ensemble = average of lightgbm and neural network
    def __init__(self, use_net=True, **params):
        self.use_net = use_net
        self.params = params
        self.shift = 0.0

    def fit(self, df):
        self.prep = Preprocessor().fit(df)
        X = self.prep.transform(df)[FEATURES_A]
        self.models = {}
        for q in QUANTILES:
            m = lgb.LGBMRegressor(**lgb_params(objective="quantile", alpha=q, **self.params))
            m.fit(X, df["log_mileage"])
            self.models[q] = m
        if self.use_net:
            self.net = TableNet(QUANTILES).fit(X, df["log_mileage"])
        return self

    def predict(self, df):
        X = self.prep.transform(df)[FEATURES_A]
        numbers = as_numbers(X)
        preds = np.column_stack([self.models[q].booster_.predict(numbers) for q in QUANTILES])
        if self.use_net:
            preds = (preds + self.net.predict(X)) / 2
        # sometimes quantiles cross, sort fixes it
        preds = np.sort(preds, axis=1)
        preds[:, 0] -= self.shift
        preds[:, 2] += self.shift
        return np.exp(preds)

    def calibrate(self, q_oof, y):
        # raw 80% range is too narrow on new cars. make it wider by one number from out-of-fold errors
        # (conformal calibration), so 80% of cars are really inside
        lq, ly = np.log(q_oof), np.log(y)
        miss = np.maximum(lq[:, 0] - ly, ly - lq[:, 2])
        self.shift = float(np.quantile(miss, 0.8))
        return self


class PriceModel:
    # model B: fair price on log(price). ensemble = average of lightgbm and neural network
    def __init__(self, use_net=True, **params):
        self.use_net = use_net
        self.params = {**PRICE_PARAMS, **params}

    def fit(self, df):
        self.prep = Preprocessor().fit(df)
        X = self.prep.transform(df)[FEATURES_B]
        y = np.log(df["price"])
        self.model = lgb.LGBMRegressor(**lgb_params(**self.params))
        self.model.fit(X, y)
        if self.use_net:
            self.net = TableNet([0.5]).fit(X, y)
        return self

    def set_range(self, resid):
        # price range from out-of-fold errors
        self.low, self.high = np.quantile(resid, [0.1, 0.9])
        return self

    def predict(self, df):
        X = self.prep.transform(df)[FEATURES_B]
        pred = self.model.booster_.predict(as_numbers(X))
        if self.use_net:
            pred = (pred + self.net.predict(X)[:, 0]) / 2
        return np.exp(pred)

    def predict_range(self, df):
        fair = self.predict(df)
        return fair * np.exp(self.low), fair, fair * np.exp(self.high)


class RiskModel:
    # model C: probability of rollback + level + reasons
    def __init__(self, **params):
        self.params = params

    def fit(self, df):
        self.model = lgb.LGBMClassifier(**lgb_params(**self.params))
        self.model.fit(df[RISK_FEATURES], df["label"])
        return self

    def predict_proba(self, df):
        return self.model.predict_proba(df[RISK_FEATURES])[:, 1]

    def shap_values(self, df):
        # lightgbm can count shap values itself, last column is the base value
        return self.model.predict(df[RISK_FEATURES], pred_contrib=True)[:, :-1]

    def explain(self, df, risk_level, top=3):
        # top reasons that push the risk in the direction of the answer
        row = df.iloc[0]
        values = self.shap_values(df)[0]
        if risk_level == "LOW":
            values = -values
        reasons = []
        for i in np.argsort(-values):
            name = RISK_FEATURES[i]
            if name == "age" or values[i] <= 0 or pd.isna(row[name]):
                continue
            text = reason_text(name, row)
            if text not in reasons:
                reasons.append(text)
            if len(reasons) == top:
                break
        return reasons

    def set_thresholds(self, medium, high):
        self.thresholds = {"medium": float(medium), "high": float(high)}
        return self

    def level(self, score):
        return level(score, self.thresholds)


def linear_matrix(df, prep, features, columns=None):
    # one-hot matrix for ridge / linear / random forest, same columns in train and test
    X = prep.transform(df)
    X["log_age"] = np.log1p(X["age"])
    X = one_hot(X[features + ["log_age"]], features + ["log_age"])
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0.0)
    return X.fillna(0.0)
