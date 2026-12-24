# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# join four open datasets with kolesa.kz ads into data/listings.csv. run: python prepare_data.py
#
# we did NOT collect these ads. kolesa.kz doesnt allow scraping without written permission,
# so we use datasets that other people already published:
#   toyota_2026  github.com/250183002-ui/toyota-prices-analysis-kolesa-kz (no license file), end of 2026
#   kaggle_2025  kaggle.com/datasets/mutashevdarkhan/kolesa-cars-2025 (MIT), December 2025
#   allcars_2025 github.com/Ilyas1117/Cars_scrapping (no license file), November 2025
#   kaggle_2020  kaggle.com/datasets/kusayinzhumabek/kolesa-dataset-2020 (license unknown), 2020,
#                only for the mileage model, because prices changed a lot since 2020
# files are downloaded from the authors, we dont publish copies
#
# we checked one more dataset and did NOT use it:
#   github.com/damirzhambyl-sudo/Toyota-Car-Price-Predictor (MIT, 31 258 rows)
#   its "year" is the first year of the car generation, not the year of the car,
#   and missing mileage is filled with age * 12142.857. see the check in the notebook

import io
import os
import re
import zipfile

import numpy as np
import pandas as pd
import requests

GITHUB = "https://raw.githubusercontent.com/"
SOURCES = {
    "toyota_2026": GITHUB + "250183002-ui/toyota-prices-analysis-kolesa-kz/HEAD/kolesa_toyota.csv",
    "kaggle_2025": "https://www.kaggle.com/api/v1/datasets/download/mutashevdarkhan/kolesa-cars-2025",
    "allcars_2025": GITHUB + "Ilyas1117/Cars_scrapping/HEAD/data/raw/cars_final.csv",
}
SOURCES["kaggle_2020"] = "https://www.kaggle.com/api/v1/datasets/download/kusayinzhumabek/kolesa-dataset-2020"
# only for the check in the notebook
REJECTED = GITHUB + "damirzhambyl-sudo/Toyota-Car-Price-Predictor/HEAD/toyota_cleaned_final.csv"
COLS = ["ad_id", "source", "snap_year", "model", "year", "price", "mileage", "city", "body", "engine_l", "fuel",
        "gearbox", "drive", "wheel", "color", "customs", "kolesa_avg"]

# title -> model name. longer names go first (prado before land cruiser)
MODEL_WORDS = [
    ("land cruiser prado", "Toyota Land Cruiser Prado"), ("land cruiser", "Toyota Land Cruiser"),
    ("camry", "Toyota Camry"), ("corolla", "Toyota Corolla"), ("rav4", "Toyota RAV4"),
    ("highlander", "Toyota Highlander"), ("alphard", "Toyota Alphard"), ("sienna", "Toyota Sienna"),
    ("avensis", "Toyota Avensis"), ("carina e", "Toyota Carina E"), ("estima", "Toyota Estima"),
    ("hilux surf", "Toyota Hilux Surf"), ("hilux", "Toyota Hilux"), ("mark ii", "Toyota Mark II"),
    ("sonata", "Hyundai Sonata"), ("tucson", "Hyundai Tucson"), ("accent", "Hyundai Accent"),
    ("elantra", "Hyundai Elantra"), ("santa fe", "Hyundai Santa Fe"), ("grandeur", "Hyundai Grandeur"),
    ("kia k5", "Kia K5"), ("kia rio", "Kia Rio"), ("sportage", "Kia Sportage"), ("sorento", "Kia Sorento"),
    ("priora", "Lada Priora"), ("granta", "Lada Granta"), ("vesta", "Lada Vesta"), ("nexia", "Daewoo / Ravon Nexia"),
    ("cobalt", "Chevrolet Cobalt"), ("passat", "Volkswagen Passat"), ("volkswagen polo", "Volkswagen Polo"),
    ("volkswagen golf", "Volkswagen Golf"), ("bmw x5", "BMW X5"), ("forester", "Subaru Forester"),
    ("lexus lx", "Lexus LX"), ("lexus rx", "Lexus RX"), ("lexus es", "Lexus ES"), ("audi a6", "Audi A6"),
]


def find_model(title):
    text = str(title).lower().replace("\xa0", " ")
    for word, name in MODEL_WORDS:
        if word in text:
            return name
    return None


def to_number(text):
    digits = re.sub(r"\D", "", str(text))
    return float(digits) if digits else np.nan


def download(name):
    path = f"data/open/{name}" + (".zip" if name.startswith("kaggle") else ".csv")
    if not os.path.exists(path):
        print("download", name)
        url = REJECTED if name == "rejected" else SOURCES[name]
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        with open(path, "wb") as f:
            f.write(r.content)
    return path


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
        "ad_id": d["link"].str.extract(r"/show/(\d+)")[0].astype(int), "model": d["name"].map(find_model),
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
        "model": d["submodel"].map(find_model), "year": d["title"].str.extract(r"(\d{4})\s*г")[0].astype(float),
        "price": d["price"].map(to_number), "mileage": d["Пробег"].map(to_number), "city": d["Город"],
        "body": d["Кузов"], "engine_l": engine.str.extract(r"(\d+(?:\.\d+)?)")[0].astype(float),
        "fuel": engine.str.extract(r"\(([^)]+)\)")[0], "gearbox": d["Коробка передач"], "drive": d["Привод"],
        "wheel": d["Руль"], "color": d["Цвет"], "customs": d["Растаможен в Казахстане"]})
    # no ad id in this file, so we give our own negative numbers
    out["ad_id"] = -np.arange(1, len(out) + 1)
    return out.assign(source="allcars_2025", snap_year=2025)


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
    name = (d["Бренд"] + " " + d["Модель"]).str.replace("RAV 4", "RAV4")
    name = name.str.replace("2190", "Granta 2190").str.replace(r"(217[012])", r"Priora \1", regex=True)
    out = pd.DataFrame({
        "ad_id": d["ad_id"], "model": name.map(find_model), "year": d["Год"], "price": d["Цена"],
        "mileage": d["Пробег"], "city": d["Город"], "body": d["Кузов"], "engine_l": d["Объем двигателя, л"],
        "fuel": d["Вид топлива"], "gearbox": d["Коробка передач"], "drive": d["Привод"], "wheel": d["Руль"],
        "color": d["Цвет"], "customs": d["Растаможен в Казахстане"], "kolesa_avg": d["Средння цена"]})
    return out.assign(source="kaggle_2020", snap_year=2020)


def main():
    os.makedirs("data/open", exist_ok=True)
    df = pd.concat([load_toyota(), load_allcars(), load_kaggle(), load_old()], ignore_index=True)
    print("all:", len(df))
    df = df.drop_duplicates("ad_id")  # some ads are in two datasets
    print("without the same ad id:", len(df))
    df = df[df["model"].notna()]
    print("our car models:", len(df))
    df = df[COLS]
    df.to_csv("data/listings.csv", index=False)
    from src.db import listings, save_table
    save_table(df, listings)
    print(pd.crosstab(df["model"], df["source"], margins=True).sort_values("All", ascending=False).to_string())


if __name__ == "__main__":
    main()
