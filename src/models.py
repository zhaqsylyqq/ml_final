# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# small classes for models A, B, C. saved with joblib / mlflow and loaded in the api

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.features import FEATURES_A, FEATURES_B, SEED, Preprocessor, one_hot
from src.risk import RISK_FEATURES, level, reason_text

QUANTILES = [0.1, 0.5, 0.9]


def lgb_params(**extra):
    params = dict(n_estimators=400, learning_rate=0.04, num_leaves=15, min_child_samples=20,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                  random_state=SEED, n_jobs=8, verbose=-1)
    params.update(extra)
    return params


class MileageModel:
    # model A: three quantile models on log(mileage)
    def __init__(self, **params):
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
        return self

    def predict(self, df):
        X = self.prep.transform(df)[FEATURES_A]
        preds = np.column_stack([self.models[q].predict(X) for q in QUANTILES])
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
    # model B: fair price, lightgbm on log(price)
    def __init__(self, **params):
        self.params = params

    def fit(self, df):
        self.prep = Preprocessor().fit(df)
        X = self.prep.transform(df)[FEATURES_B]
        y = np.log(df["price"])
        self.model = lgb.LGBMRegressor(**lgb_params(**self.params))
        self.model.fit(X, y)
        return self

    def set_range(self, resid):
        # price range from out-of-fold errors
        self.low, self.high = np.quantile(resid, [0.1, 0.9])
        return self

    def predict(self, df):
        X = self.prep.transform(df)[FEATURES_B]
        return np.exp(self.model.predict(X))

    def predict_range(self, df):
        fair = self.predict(df)
        return fair * np.exp(self.low), fair, fair * np.exp(self.high)


class PhotoModel:
    # what mileage does the car look like: ridge on clip embedding + age
    def __init__(self, alpha=3.0):
        self.alpha = alpha

    def matrix(self, df, emb):
        age = df["age"].to_numpy().reshape(-1, 1)
        return np.hstack([emb * 10, np.log1p(age), age / 10])

    def fit(self, df, emb):
        ok = ~np.isnan(emb).any(axis=1)
        self.model = Ridge(alpha=self.alpha)
        self.model.fit(self.matrix(df, emb)[ok], df["log_mileage"].to_numpy()[ok])
        return self

    def predict_log(self, df, emb):
        ok = ~np.isnan(emb).any(axis=1)
        out = np.full(len(df), np.nan)
        if ok.any():
            out[ok] = self.model.predict(self.matrix(df, emb)[ok])
        return out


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
            if values[i] <= 0 or pd.isna(row[name]):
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
