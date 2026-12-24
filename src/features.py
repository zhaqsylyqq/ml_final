# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# cleaning + features. the same code is used in training, notebook and api (no train/serving skew)

import numpy as np
import pandas as pd

SEED = 42
YEAR_NOW = 2026

CAT_COLS = ["model", "body", "fuel", "gearbox", "drive", "wheel", "color", "customs", "region"]
NUM_COLS_A = ["age", "engine_l"]
FEATURES_A = NUM_COLS_A + CAT_COLS
FEATURES_B = ["age", "engine_l", "log_mileage", "km_per_year", "market_year"] + CAT_COLS

BIG_CITIES = ["Алматы", "Астана", "Шымкент", "Караганда", "Актобе", "Атырау", "Актау", "Тараз", "Павлодар",
              "Усть-Каменогорск", "Семей", "Костанай", "Кызылорда", "Уральск", "Петропавловск", "Кокшетау",
              "Талдыкорган", "Туркестан"]

BODY_MAP = {"внедорожник": "suv", "кроссовер": "suv", "седан": "sedan", "лифтбек": "hatchback",
            "хэтчбек": "hatchback", "хетчбек": "hatchback", "универсал": "wagon"}
FUEL_MAP = [("газ-бензин", "gas-petrol"), ("petrol-gas", "gas-petrol"), ("hybrid", "hybrid"), ("diesel", "diesel"),
            ("petrol", "petrol"), ("gas", "gas-petrol"), ("гибрид", "hybrid"), ("дизель", "diesel"), ("бензин", "petrol"),
            ("электр", "electric"), ("газ", "gas-petrol")]
GEAR_MAP = [("механ", "manual"), ("автомат", "auto"), ("акпп", "auto"), ("типтроник", "auto"),
            ("вариатор", "cvt"), ("робот", "robot"),
            ("manual", "manual"), ("auto", "auto"), ("cvt", "cvt"), ("robot", "robot")]
WHEEL_MAP = [("справа", "right"), ("слева", "left")]
DRIVE_MAP = [("передн", "front"), ("задн", "rear"), ("полн", "full")]


def map_text(value, pairs):
    if not isinstance(value, str):
        return "unknown"
    for word, name in pairs:
        if word in value.lower():
            return name
    return "unknown"


def map_body(value):
    if not isinstance(value, str):
        return "unknown"
    for word, name in BODY_MAP.items():
        if word in value.lower():
            return name
    return "other"


def map_region(city):
    if not isinstance(city, str):
        return "unknown"
    for name in BIG_CITIES:
        if city.startswith(name):
            return name
    return "other"


def clean_listings(df, min_ads=1):
    # domain rules. returns clean df and the log of steps for the report
    log = [("all ads", len(df))]
    df = df[df["mileage"].notna()]
    log.append(("mileage is given", len(df)))

    df = df[df["price"].between(300_000, 100_000_000)]
    df = df[df["year"].between(1985, YEAR_NOW)]
    log.append(("normal price and year", len(df)))

    # reposts: the same car published again, sometimes with a new price or in another dataset
    df = df.sort_values(["snap_year", "price"], ascending=[False, True], kind="stable")
    not_round = df["mileage"] % 1000 != 0
    dup = not_round & df.duplicated(["model", "year", "mileage"], keep="first")
    df = df[~dup]
    # round mileage: we call it a repost only if the price is also close (15%)
    df = df.sort_values(["model", "year", "mileage", "engine_l", "price"], kind="stable")
    same = (df[["model", "year", "mileage"]] == df[["model", "year", "mileage"]].shift()).all(axis=1)
    close = df["price"] / df["price"].shift() < 1.15
    df = df[~(same & close)].sort_index()
    log.append(("without reposts", len(df)))

    # 111111, 123456 are not real numbers. "250" means 250 thousand, but we cant be sure
    km = df["mileage"].astype(int).astype(str)
    fake = (km.str.len() >= 5) & (km.map(lambda x: len(set(x))) == 1) | (km == "123456")
    old_car = df["snap_year"] - df["year"] >= 3
    df = df[~fake & df["mileage"].between(1000, 900_000) & ~(old_car & (df["mileage"] < 5000))]
    log.append(("normal mileage", len(df)))

    if min_ads > 1:
        count = df.groupby("model")["model"].transform("size")
        df = df[count >= min_ads]
    return df.reset_index(drop=True), log


def make_features(df):
    # raw columns -> model columns. works for the full table and for one car
    out = pd.DataFrame(index=df.index)
    out["ad_id"] = df["ad_id"]
    out["model"] = df["model"]
    out["year"] = df["year"].astype(float)
    out["price"] = df["price"].astype(float)
    out["mileage"] = df["mileage"].astype(float)
    # age on the day when the dataset was collected. for a new request its the current year
    now = df["snap_year"].astype(float) if "snap_year" in df.columns else YEAR_NOW
    out["market_year"] = now  # prices grow every year
    out["age"] = (now - out["year"]).clip(lower=0)
    out["engine_l"] = pd.to_numeric(df["engine_l"], errors="coerce").astype(float)
    out["body"] = df["body"].map(map_body)
    out["fuel"] = df["fuel"].map(lambda v: map_text(v, FUEL_MAP))
    out["gearbox"] = df["gearbox"].map(lambda v: map_text(v, GEAR_MAP))
    out["drive"] = df["drive"].map(lambda v: map_text(v, DRIVE_MAP))
    out["wheel"] = df["wheel"].astype(object).map(lambda v: map_text(v, WHEEL_MAP))
    color = df["color"].fillna("unknown").astype(str).str.lower().str.replace("ё", "е")
    out["color"] = color.str.replace("металлик", "").str.strip().replace("не указан", "unknown")
    out["customs"] = df["customs"].astype(object).map({"Да": "yes", "Нет": "no"}).fillna("unknown")
    out["region"] = df["city"].map(map_region)
    return add_mileage_features(out)


def add_mileage_features(df):
    # separate function because rollback simulation changes mileage
    df = df.copy()
    df["log_mileage"] = np.log(df["mileage"])
    df["km_per_year"] = df["mileage"] / df["age"].clip(lower=1)
    return df


class Preprocessor:
    # everything that is learned from train: medians, caps, category lists
    def fit(self, df):
        self.engine_by_model_year = df.groupby(["model", "year"])["engine_l"].median()
        self.engine_by_model = df.groupby("model")["engine_l"].median()
        self.caps = {}
        for col in ["engine_l", "km_per_year"]:
            self.caps[col] = (df[col].quantile(0.01), df[col].quantile(0.99))
        self.categories = {}
        for col in CAT_COLS:
            counts = df[col].value_counts()
            self.categories[col] = sorted(counts[counts >= 10].index)
        return self

    def transform(self, df):
        df = df.copy()
        key = pd.MultiIndex.from_arrays([df["model"], df["year"]])
        by_year = pd.Series(self.engine_by_model_year.reindex(key).to_numpy(), index=df.index)
        df["engine_l"] = df["engine_l"].fillna(by_year).fillna(df["model"].map(self.engine_by_model))
        for col, (low, high) in self.caps.items():
            df[col] = df[col].clip(low, high)
        for col in CAT_COLS:
            # rare or new category -> missing, lightgbm can work with it
            df[col] = pd.Categorical(df[col], categories=self.categories[col])
        return df


def one_hot(df, features):
    # for linear models and random forest
    return pd.get_dummies(df[features], columns=[c for c in features if c in CAT_COLS], dtype=float)
