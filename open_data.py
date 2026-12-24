# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# backup data: open datasets that other people already collected from kolesa.kz
# python open_data.py  -> data/listings.csv (open datasets + our own cards)
# sources (we dont copy their files to our repo, only download them):
#   1) kaggle.com/datasets/mutashevdarkhan/kolesa-cars-2025 (MIT license, all brands)
#   2) github.com/250183002-ui/toyota-prices-analysis-kolesa-kz (no license file, only Toyota)

import io
import os
import re
import zipfile

import pandas as pd
import requests

from collect import CARDS, read_jsonl
from src.scraper import MODELS, hide_phones, parse_card_text, to_int
from src.service import find_model

KAGGLE = "https://www.kaggle.com/api/v1/datasets/download/mutashevdarkhan/kolesa-cars-2025"
TOYOTA = "https://raw.githubusercontent.com/250183002-ui/toyota-prices-analysis-kolesa-kz/HEAD/kolesa_toyota.csv"


def download(url, path):
    if not os.path.exists(path):
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        with open(path, "wb") as f:
            f.write(r.content)
    return path


def load_kaggle():
    z = zipfile.ZipFile(download(KAGGLE, "data/open/kaggle.zip"))
    name = [n for n in z.namelist() if n.endswith(".csv")][0]
    df = pd.read_csv(io.BytesIO(z.read(name)), encoding="utf-8-sig")
    df = df[df["condition"] == "used"]
    rows = []
    for _, r in df.iterrows():
        ad = parse_card_text(r["desc"])
        ad["ad_id"] = int(re.search(r"/show/(\d+)", r["link"]).group(1))
        ad["title"], ad["price"] = r["name"], r["price"]
        # sometimes km is written without the word "с пробегом"
        ad["mileage"] = ad["mileage"] or r["mileage_km"]
        ad["description"] = hide_phones(r["desc"])
        rows.append(ad)
    return pd.DataFrame(rows).assign(source="kaggle_2025")


def load_toyota():
    df = pd.read_csv(download(TOYOTA, "data/open/toyota.csv"), encoding="utf-8-sig")
    # no ad id in this file, so remove full copies and make our own negative ids
    df = df[df["type"] == "Б/у"].drop_duplicates().reset_index(drop=True)
    df["ad_id"] = -(df.index + 1)
    df["price"] = df["price"].map(to_int)
    df["body"], df["engine_l"] = df["body_type"], pd.to_numeric(df["volume"], errors="coerce")
    return df[["ad_id", "title", "price", "year", "body", "engine_l", "fuel", "gearbox", "mileage", "color"]].assign(
        source="github_toyota_2026")


def main():
    os.makedirs("data/open", exist_ok=True)
    parts = [load_kaggle(), load_toyota()]
    cards = pd.DataFrame(read_jsonl(CARDS))
    if len(cards):
        cards["description"] = cards["card_text"]
        cards["n_photos"] = cards["photos"].str.len()
        parts.insert(0, cards.drop(columns=["photos", "model"]).assign(source="own_2026"))
    df = pd.concat(parts, ignore_index=True)
    df["model"] = df["title"].map(find_model)
    df = df[df["model"].isin(MODELS.values())].drop_duplicates("ad_id")
    for col in ["generation", "drive", "customs", "is_new", "publish_date"]:
        df[col] = None
    df["has_page"] = 0
    cols = ["ad_id", "model", "title", "generation", "year", "price", "city", "body", "engine_l", "fuel", "mileage",
            "gearbox", "drive", "wheel", "color", "customs", "is_new", "publish_date", "description", "n_photos",
            "has_page", "source"]
    df[cols].to_csv("data/listings.csv", index=False)
    print(pd.crosstab(df["model"], df["source"], margins=True).to_string())


if __name__ == "__main__":
    main()
