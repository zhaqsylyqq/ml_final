# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# drift check: compare requests from the predictions table with training data (PSI)
# run: python monitor.py

import numpy as np
import pandas as pd


def psi(train, new, bins=10):
    # 0 = same distribution, above 0.2 = strong shift
    edges = np.unique(np.quantile(train, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    a = np.histogram(train, edges)[0] / len(train)
    b = np.histogram(new, edges)[0] / len(new)
    a, b = np.clip(a, 0.001, None), np.clip(b, 0.001, None)
    return float(np.sum((b - a) * np.log(b / a)))


if __name__ == "__main__":
    from src.db import init_db, predictions, read_table
    init_db()
    new = read_table(predictions)
    train = pd.read_csv("data/listings.csv").dropna(subset=["mileage", "price"])
    train = train[train["snap_year"] >= 2025]
    print("requests in the table:", len(new))
    if len(new) < 100:
        print("need at least 100 requests for a fair check")
    else:
        for col in ["mileage", "price", "year"]:
            value = psi(train[col], new[col])
            print(f"{col}: PSI = {value:.3f}", "-> retrain" if value > 0.2 else "-> ok")
