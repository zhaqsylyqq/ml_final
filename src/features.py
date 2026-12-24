# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# cleaning + features. the same code is used in training, notebook and api (no train/serving skew)

import re

import numpy as np
import pandas as pd

SEED = 42
YEAR_NOW = 2026

CAT_COLS = ["model", "body", "fuel", "gearbox", "drive", "wheel", "color", "customs", "region", "gen_code"]
NUM_COLS_A = ["age", "engine_l"]
FEATURES_A = NUM_COLS_A + CAT_COLS
FEATURES_B = ["age", "engine_l", "log_mileage", "km_per_year"] + CAT_COLS

BIG_CITIES = ["Алматы", "Астана", "Шымкент", "Караганда", "Актобе", "Атырау", "Актау", "Тараз", "Павлодар",
              "Усть-Каменогорск", "Семей", "Костанай", "Кызылорда", "Уральск", "Петропавловск", "Кокшетау",
              "Талдыкорган", "Туркестан"]

# words in the description
TEXT_FLAGS = {
    "txt_native_km": r"родн\w* пробег|пробег родн|реальн\w* пробег|пробег реальн|оригинал\w* пробег|пробег оригинал",
    "txt_one_owner": r"один хозяин|1 хозяин|одного хозяина|первый хозяин|один владелец|1 владелец",
    "txt_no_crash": r"не бит|не крашен|без дтп|не битая|не битый|родная краска|в родной краске",
    "txt_urgent": r"срочно|торг|нужны деньги",
    "txt_no_invest": r"без вложени|вложений не требует|сел и поехал|сел поехал",
}

BODY_MAP = {"внедорожник": "suv", "кроссовер": "suv", "седан": "sedan", "лифтбек": "hatchback",
            "хэтчбек": "hatchback", "хетчбек": "hatchback", "универсал": "wagon"}
FUEL_MAP = [("газ-бензин", "gas-petrol"), ("гибрид", "hybrid"), ("дизель", "diesel"), ("бензин", "petrol"),
            ("электр", "electric"), ("газ", "gas-petrol")]
GEAR_MAP = [("механ", "manual"), ("автомат", "auto"), ("акпп", "auto"), ("типтроник", "auto"),
            ("вариатор", "cvt"), ("робот", "robot")]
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


def gen_code(text):
    # "2020 - н.в. XV70 рестайлинг (V75)" -> "XV70 рестайлинг (V75)"
    if not isinstance(text, str) or text == "":
        return "unknown"
    code = re.sub(r"^\s*\d{4}\s*[-–]\s*(\d{4}|н\.\s?в\.?)\s*", "", text).strip()
    return code if code else text


def clean_listings(df):
    # domain rules. returns clean df and the log of steps for the report
    log = [("raw ads", len(df))]
    df = df.drop_duplicates("ad_id")
    log.append(("unique ad id", len(df)))

    # reposts: the same car published twice
    key = ["model", "year", "price", "mileage", "city", "engine_l", "color"]
    has_km = df["mileage"].notna()
    dup = has_km & df.duplicated(key, keep="first")
    df = df[~dup]
    log.append(("without reposts", len(df)))

    df = df[df["is_new"].fillna(False).astype(str).str.lower() != "true"]
    df = df[df["price"].between(300_000, 100_000_000)]
    df = df[df["year"].between(1985, YEAR_NOW)]
    log.append(("normal price and year, used cars", len(df)))

    df = df[df["mileage"].notna()]
    log.append(("mileage is given", len(df)))
    df = df[df["mileage"].between(1000, 900_000)]
    log.append(("mileage 1000 - 900 000 km", len(df)))
    return df.reset_index(drop=True), log


def make_features(df):
    # raw columns -> model columns. works for the full table and for one car
    out = pd.DataFrame(index=df.index)
    out["ad_id"] = df["ad_id"]
    out["model"] = df["model"]
    out["year"] = df["year"].astype(float)
    out["price"] = df["price"].astype(float)
    out["mileage"] = df["mileage"].astype(float)
    out["age"] = (YEAR_NOW - out["year"]).clip(lower=0)
    out["engine_l"] = pd.to_numeric(df["engine_l"], errors="coerce").astype(float)
    out["body"] = df["body"].map(map_body)
    out["fuel"] = df["fuel"].map(lambda v: map_text(v, FUEL_MAP))
    out["gearbox"] = df["gearbox"].map(lambda v: map_text(v, GEAR_MAP))
    out["drive"] = df["drive"].map(lambda v: map_text(v, DRIVE_MAP))
    out["wheel"] = np.where(df["wheel"].fillna("").str.contains("справа"), "right", "left")
    out["color"] = df["color"].fillna("unknown").str.replace("ё", "е")
    out["customs"] = df["customs"].map({"да": "yes", "нет": "no"}).fillna("unknown")
    out["region"] = df["city"].map(map_region)
    out["gen_code"] = df["generation"].map(gen_code)
    text = df["description"].fillna("").str.lower()
    for name, pattern in TEXT_FLAGS.items():
        out[name] = text.str.contains(pattern, regex=True).astype(int)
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
