# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# model C: rollback simulation, risk features, reasons in simple words

import numpy as np

from src.features import SEED, add_mileage_features

MIN_AGE = 3  # nobody rolls back an almost new car

RISK_FEATURES = [
    "gap_z", "log_gap", "below_q10", "price_resid", "photo_gap", "wear_mean", "wear_max", "wear_interior",
    "n_interior", "age", "km_per_year_all", "txt_native_km", "txt_one_owner", "txt_no_crash", "txt_urgent",
    "txt_no_invest",
]


def simulate_rollback(df, share=0.3, seed=SEED):
    # take random cars and cut mileage by 30-60%. price, photos and text stay the same
    # cars are chosen without looking at mileage, else the label would leak into the feature
    rng = np.random.default_rng(seed)
    df = df[df["age"] >= MIN_AGE].copy()
    df["true_mileage"] = df["mileage"]
    df["label"] = (rng.random(len(df)) < share).astype(int)
    df["cut"] = np.where(df["label"] == 1, rng.uniform(0.3, 0.6, len(df)), 0.0)
    new_km = (df["mileage"] * (1 - df["cut"]) / 1000).round() * 1000
    df["mileage"] = np.where(df["label"] == 1, new_km.clip(lower=1000), df["mileage"])
    return add_mileage_features(df)


def risk_features(df, q10, q50, q90, fair_price, photo_log_km):
    # df has declared mileage. q10..q90 are model A, fair_price is model B, photo_log_km is the photo model
    df = df.copy()
    width = np.maximum(q90 - q10, 1000)
    df["gap_z"] = (df["mileage"] - q50) / width
    df["log_gap"] = np.log(df["mileage"]) - np.log(q50)
    df["below_q10"] = (df["mileage"] < q10).astype(int)
    df["price_resid"] = np.log(df["price"]) - np.log(fair_price)
    df["photo_gap"] = np.log(df["mileage"]) - photo_log_km
    df["km_per_year_all"] = df["mileage"] / df["age"].clip(lower=1)
    return df


def level(score, thresholds):
    if score >= thresholds["high"]:
        return "HIGH"
    if score >= thresholds["medium"]:
        return "MEDIUM"
    return "LOW"


def reason_text(name, row):
    # shap feature -> sentence for the buyer
    km = f"{row['mileage']:,.0f}".replace(",", " ")
    q10 = f"{row['q10']:,.0f}".replace(",", " ")
    q50 = f"{row['q50']:,.0f}".replace(",", " ")
    if name in ("gap_z", "log_gap", "km_per_year_all"):
        side = "lower" if row["mileage"] < row["q50"] else "higher"
        return f"declared {km} km is {side} than typical {q50} km for this car"
    if name == "below_q10":
        if row["below_q10"] == 1:
            return f"mileage is below the 10% line ({q10} km), only 1 of 10 such cars drives so little"
        return f"mileage is inside the normal range (above {q10} km)"
    if name == "price_resid":
        pct = (np.exp(row["price_resid"]) - 1) * 100
        side = "cheaper" if pct < 0 else "more expensive"
        return f"price is {abs(pct):.0f}% {side} than fair price for this mileage"
    if name in ("photo_gap", "wear_mean", "wear_max", "wear_interior", "n_interior"):
        photo_km = np.exp(np.log(row["mileage"]) - row["photo_gap"])
        photo = f"{photo_km:,.0f}".replace(",", " ")
        if row["photo_gap"] < 0:
            return f"car on photos looks older than declared mileage (photos say about {photo} km)"
        return f"car on photos looks fine for this mileage (photos say about {photo} km)"
    if name == "age":
        return f"car age is {row['age']:.0f} years"
    texts = {
        "txt_native_km": "seller writes 'native mileage' in the text",
        "txt_one_owner": "seller writes 'one owner' in the text",
        "txt_no_crash": "seller writes 'no crash / not painted' in the text",
        "txt_urgent": "seller writes 'urgent' or 'bargain' in the text",
        "txt_no_invest": "seller writes 'no repair needed' in the text",
    }
    if name in texts:
        return texts[name] if row[name] == 1 else texts[name].replace("seller writes", "seller doesnt write")
    return name
