# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# test on cars that we collected by hand. the file is not in the repo. run: python check_my_cars.py my_cars.xlsx

import json
import sys

import joblib
import pandas as pd

from src.service import analyze

cars = pd.read_excel(sys.argv[1], sheet_name="cars").rename(columns={"price_tenge": "price", "mileage_km": "mileage"})
cars = cars.dropna(subset=["model", "year", "mileage", "price"])
cars = cars[~cars["how_do_you_know"].astype(str).str.startswith("ПРИМЕР")]
models = {name: joblib.load(f"models/{name}.joblib") for name in ["mileage", "price", "risk"]}
with open("models/model_info.json", encoding="utf8") as f:
    known = json.load(f)["models"]

rows = []
for i, car in cars.iterrows():
    car = {k: (None if pd.isna(v) else v) for k, v in car.items()}
    if car["model"] not in known:
        print("row", i + 2, "unknown model:", car["model"])
        continue
    r = analyze(car, models, known)
    km, price = r["mileage_range"], r["price_range"]
    rows.append({"model": car["model"], "year": car["year"], "km": car["mileage"], "q10": km["q10"], "q50": km["q50"],
                 "q90": km["q90"], "price": car["price"], "fair": price["fair"], "level": r["risk"]["level"],
                 "score": r["risk"]["score"], "truth": car["truth"]})
out = pd.DataFrame(rows)
print(out.round(2).to_string())
honest = out[out["truth"] != "rolled_back"]
print("cars:", len(out))
print("inside the 80% range:", round(honest["km"].between(honest["q10"], honest["q90"]).mean() * 100, 1), "%")
print("mileage MAE:", round((honest["km"] - honest["q50"]).abs().mean()))
print("price MAPE:", round(((out["price"] - out["fair"]).abs() / out["price"]).mean() * 100, 1), "%")
print(pd.crosstab(out["truth"], out["level"]))
