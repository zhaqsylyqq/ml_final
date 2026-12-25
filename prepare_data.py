# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# join six open datasets with kolesa.kz ads into data/listings.csv. run: python prepare_data.py
#
# we did NOT collect these ads. kolesa.kz doesnt allow scraping without written permission,
# so we use datasets that other people already published:
#   toyota_2026  github.com/250183002-ui/toyota-prices-analysis-kolesa-kz (no license file), end of 2026
#   kaggle_2025  kaggle.com/datasets/mutashevdarkhan/kolesa-cars-2025 (MIT), December 2025
#   allcars_2025 github.com/Ilyas1117/Cars_scrapping (no license file), November 2025
#   allcars_2026 github.com/Damenzzzz/AI-Car-Search (no license file), April 2026
#   allcars_2024 github.com/Oryngaliyev21/CarPricePrediction (no license file), July 2024
#   kaggle_2020  kaggle.com/datasets/kusayinzhumabek/kolesa-dataset-2020 (license unknown), 2020
# test ads are always from 2025-2026. older ads are only extra training data
# files are downloaded from the authors, we dont publish copies
#
# we checked one more dataset and did NOT use it:
#   github.com/damirzhambyl-sudo/Toyota-Car-Price-Predictor (MIT, 31 258 rows)
#   its "year" is the first year of the car generation, not the year of the car,
#   and missing mileage is filled with age * 12142.857. see the check in the notebook

import hashlib
import io
import json
import os
import re
import time
import zipfile

import numpy as np
import pandas as pd
import requests

from src.names import find_model

GITHUB = "https://raw.githubusercontent.com/"
SOURCES = {
    "toyota_2026": GITHUB + "250183002-ui/toyota-prices-analysis-kolesa-kz/fdf4054716e087dd6afd57ca3344db3d71e8045e/kolesa_toyota.csv",
    "kaggle_2025": "https://www.kaggle.com/api/v1/datasets/download/mutashevdarkhan/kolesa-cars-2025",
    "allcars_2025": GITHUB + "Ilyas1117/Cars_scrapping/ad0719a8153ceaa741885331f57b1c6288f6a0b2/data/raw/cars_final.csv",
}
SOURCES["allcars_2026"] = (GITHUB + "Damenzzzz/AI-Car-Search/8790745f1a52fd7ddc03fab9e59c3dc44886e34d"
                           "/ML_prediction_price/ML_for_predict/cars_ml_10k.csv")
SOURCES["allcars_2024"] = (GITHUB + "Oryngaliyev21/CarPricePrediction/e1bc3876decb8826466b20d7f5a311f7dc89a336"
                           "/combined_file_final_ver.csv")
SOURCES["kaggle_2020"] = "https://www.kaggle.com/api/v1/datasets/download/kusayinzhumabek/kolesa-dataset-2020"
# only for the check in the notebook
REJECTED = GITHUB + "damirzhambyl-sudo/Toyota-Car-Price-Predictor/dfd5327ca10474ced70d7d8674b4066468709255/toyota_cleaned_final.csv"
COLS = ["ad_id", "source", "snap_year", "model", "year", "price", "mileage", "city", "body", "engine_l", "fuel",
        "gearbox", "drive", "wheel", "color", "customs", "kolesa_avg"]

def to_number(text):
    digits = re.sub(r"\D", "", str(text))
    return float(digits) if digits else np.nan


def get_file(url, tries=5):
    # servers can be busy (503), so we wait and try again
    for i in range(tries):
        try:
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            if i == tries - 1:
                raise
            print("  try again:", str(e)[:80])
            time.sleep(5 * 2 ** i)


def download(name):
    path = f"data/open/{name}" + (".zip" if name.startswith("kaggle") else ".csv")
    if not os.path.exists(path):
        print("download", name)
        url = REJECTED if name == "rejected" else SOURCES[name]
        r = get_file(url)
        with open(path, "wb") as f:
            f.write(r.content)
    check_hash(name, path)
    return path


def check_hash(name, path):
    # data versioning: the file must be the same as on the day of our training
    with open(path, "rb") as f:
        found = hashlib.sha256(f.read()).hexdigest()
    with open("data/manifest.json") as f:
        expected = json.load(f).get(name)
    if expected != found:
        raise ValueError(f"{name}: the file has changed, sha256 is {found}")


def load_toyota():
    d = pd.read_csv(download("toyota_2026"), encoding="utf-8-sig")
    print("toyota_2026 raw:", len(d))
    # only used cars. no ad id here, so we remove full copies and give our own negative numbers
    d = d[d["type"] == "Б/у"].drop_duplicates().reset_index(drop=True)
    print("  used, without full copies:", len(d))
    out = pd.DataFrame({
        "ad_id": -(d.index + 100001), "model": d["title"].map(find_model),
        "year": pd.to_numeric(d["year"], errors="coerce"), "price": d["price"].map(to_number),
        "mileage": pd.to_numeric(d["mileage"], errors="coerce"), "city": None, "body": d["body_type"],
        "engine_l": pd.to_numeric(d["volume"], errors="coerce"), "fuel": d["fuel"], "gearbox": d["gearbox"],
        "drive": None, "wheel": None, "color": d["color"], "customs": None})
    return out.assign(source="toyota_2026", snap_year=2026)


def load_kaggle():
    z = zipfile.ZipFile(download("kaggle_2025"))
    name = [n for n in z.namelist() if n.endswith(".csv")][0]
    d = pd.read_csv(io.BytesIO(z.read(name)), encoding="utf-8-sig")
    print("kaggle_2025 raw:", len(d))
    d = d[d["condition"] == "used"]
    text = d["desc"]
    out = pd.DataFrame({
        "ad_id": d["link"].str.extract(r"/show/(\d+)")[0].astype(int), "model": (d["brand"] + " " + d["model"]).map(find_model),
        "year": d["year"], "price": d["price"], "mileage": d["mileage_km"], "city": None,
        "body": text.str.extract(r"Б/у ([\w\s\-]+?),")[0], "engine_l": text.str.extract(r"(\d+(?:\.\d+)?) л,")[0].astype(float),
        "fuel": text.str.extract(r"(газ-бензин|гибрид|бензин|дизель|электричество|газ),")[0],
        "gearbox": text.str.extract(r"КПП (\w+)")[0], "drive": None,
        "wheel": np.where(text.str.contains("равый руль"), "справа", "слева"), "color": None, "customs": None})
    return out.assign(source="kaggle_2025", snap_year=2025)


def load_allcars():
    d = pd.read_csv(download("allcars_2025"), encoding="utf-8-sig")
    print("allcars_2025 raw:", len(d))
    d = d.drop_duplicates()
    print("  without full copies:", len(d))
    engine = d["Объем двигателя, л"]
    out = pd.DataFrame({
        "model": d["title"].str.replace(r"\d{4}\s*г\.?$", "", regex=True).map(find_model),
        "year": d["title"].str.extract(r"(\d{4})\s*г")[0].astype(float),
        "price": d["price"].map(to_number), "mileage": d["Пробег"].map(to_number), "city": d["Город"],
        "body": d["Кузов"], "engine_l": engine.str.extract(r"(\d+(?:\.\d+)?)")[0].astype(float),
        "fuel": engine.str.extract(r"\(([^)]+)\)")[0], "gearbox": d["Коробка передач"], "drive": d["Привод"],
        "wheel": d["Руль"], "color": d["Цвет"], "customs": d["Растаможен в Казахстане"]})
    # no ad id in this file, so we give our own negative numbers
    out["ad_id"] = -np.arange(1, len(out) + 1)
    return out.assign(source="allcars_2025", snap_year=2025)


def load_allcars_2026():
    d = pd.read_csv(download("allcars_2026"), encoding="utf-8-sig")
    print("allcars_2026 raw:", len(d))
    d = d.drop_duplicates().reset_index(drop=True)
    out = pd.DataFrame({
        "ad_id": -(d.index + 200001), "model": (d["brand"] + " " + d["model"].astype(str)).map(find_model),
        "year": d["year"], "price": d["price"], "mileage": d["mileage_km"], "city": d["city"], "body": d["body_type"],
        "engine_l": d["engine_volume_l"], "fuel": d["fuel_type"], "gearbox": d["transmission"],
        "drive": d["drive_type"], "wheel": d["steering_wheel"], "color": d["color"], "customs": None})
    return out.assign(source="allcars_2026", snap_year=2026)


def load_allcars_2024():
    d = pd.read_csv(download("allcars_2024"), encoding="utf-8-sig", low_memory=False)
    print("allcars_2024 raw:", len(d))
    d = d.drop_duplicates().reset_index(drop=True)
    out = pd.DataFrame({
        "ad_id": -(d.index + 300001), "model": (d["Brand"] + " " + d["Name"].astype(str)).map(find_model),
        "year": d["Year"], "price": d["Price"], "mileage": d["Mileage"], "city": d["City"], "body": d["Car case"],
        "engine_l": pd.to_numeric(d["Volume"], errors="coerce"), "fuel": None, "gearbox": d["Transmission"],
        "drive": d["Gear"], "wheel": d["Steer wheel"], "color": d["Color"], "customs": d["Custom clearance"]})
    return out.assign(source="allcars_2024", snap_year=2024)


def load_old():
    z = zipfile.ZipFile(download("kaggle_2020"))
    d = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), encoding="utf-8-sig")
    print("kaggle_2020 raw:", len(d))
    d["ad_id"] = d["Ссылка"].str.extract(r"/show/(\d+)")[0].astype(int)
    d = d.drop_duplicates("ad_id")
    # the author filled missing mileage with one number, 140 000 km. we remove these rows
    fake = d["Пробег"] == 140000
    print("  unique ads:", len(d), " filled with 140 000 km, removed:", int(fake.sum()))
    d = d[~fake]
    name = d["Бренд"] + " " + d["Модель"]
    out = pd.DataFrame({
        "ad_id": d["ad_id"], "model": name.map(find_model), "year": d["Год"], "price": d["Цена"],
        "mileage": d["Пробег"], "city": d["Город"], "body": d["Кузов"], "engine_l": d["Объем двигателя, л"],
        "fuel": d["Вид топлива"], "gearbox": d["Коробка передач"], "drive": d["Привод"], "wheel": d["Руль"],
        "color": d["Цвет"], "customs": d["Растаможен в Казахстане"], "kolesa_avg": d["Средння цена"]})
    return out.assign(source="kaggle_2020", snap_year=2020)


def main():
    os.makedirs("data/open", exist_ok=True)
    df = pd.concat([load_toyota(), load_allcars_2026(), load_allcars(), load_kaggle(), load_allcars_2024(),
                    load_old()], ignore_index=True)
    print("all:", len(df))
    df = df.drop_duplicates("ad_id")  # some ads are in two datasets
    print("without the same ad id:", len(df))
    df = df[df["model"].notna()]
    # the same name can be written with different case
    best = df["model"].value_counts().reset_index().assign(key=lambda t: t["model"].str.lower()).drop_duplicates("key")
    df["model"] = df["model"].str.lower().map(best.set_index("key")["model"])
    print("model name is known:", len(df))
    df = df[COLS]
    df.to_csv("data/listings.csv", index=False)
    from src.db import listings, save_table
    save_table(df, listings)
    print(pd.crosstab(df["model"], df["source"], margins=True).sort_values("All", ascending=False).head(60).to_string())


if __name__ == "__main__":
    main()
