# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# small checks. run: python -m pytest tests

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from monitor import psi
from prepare_data import find_model, to_number
from src.features import clean_listings, make_features
from src.risk import simulate_rollback


def one_ad(**changes):
    ad = {"ad_id": 1, "source": "x", "snap_year": 2026, "model": "Toyota Camry", "year": 2016, "price": 9000000,
          "city": "Алматы, алматинская область", "body": "Седан", "engine_l": 2.5, "fuel": "бензин", "mileage": 150000,
          "gearbox": "Автомат", "drive": "Передний привод", "wheel": "Справа", "color": "Белый металлик", "customs": "Да"}
    ad.update(changes)
    return ad


def test_find_model():
    assert find_model("С пробегом Toyota Land Cruiser Prado в Алматы") == "Toyota Land Cruiser Prado"
    assert find_model("ВАЗ (Lada) Granta 2190") == "Lada Granta"
    assert find_model("Jetour X70") is None


def test_to_number():
    assert to_number("8 200 000₸") == 8200000
    assert np.isnan(to_number("nan"))


def test_clean():
    ads = [one_ad(), one_ad(ad_id=2), one_ad(ad_id=3, mileage=None), one_ad(ad_id=4, mileage=250),
           one_ad(ad_id=5, mileage=111111), one_ad(ad_id=6, year=2010),
           one_ad(ad_id=7, mileage=123451), one_ad(ad_id=8, mileage=123451, price=8000000)]
    clean, _ = clean_listings(pd.DataFrame(ads), min_ads=1)
    assert list(clean["ad_id"]) == [1, 6, 7]


def test_features():
    f = make_features(pd.DataFrame([one_ad()])).iloc[0]
    assert f["age"] == 10 and f["km_per_year"] == 15000
    assert f["wheel"] == "right" and f["color"] == "белый" and f["region"] == "Алматы"
    assert f["drive"] == "front" and f["body"] == "sedan" and f["customs"] == "yes"


def test_simulation():
    df = make_features(pd.DataFrame([one_ad(ad_id=i) for i in range(500)]))
    sim = simulate_rollback(df)
    cut = sim[sim["label"] == 1]
    honest = sim[sim["label"] == 0]
    assert 0.2 < sim["label"].mean() < 0.4
    assert (honest["mileage"] == 150000).all()
    assert cut["mileage"].between(59000, 106000).all()
    assert np.allclose(cut["km_per_year"], cut["mileage"] / 10)


def test_psi():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 5000)
    assert psi(a, rng.normal(0, 1, 5000)) < 0.05
    assert psi(a, rng.normal(1, 1, 5000)) > 0.2


def test_api(monkeypatch):
    import api.main as main
    monkeypatch.setattr(main, "save_to_db", lambda car, r: None)
    client = TestClient(main.app)
    honest = client.post("/analyze", json={"mileage": 190000}).json()
    cut = client.post("/analyze", json={"mileage": 40000}).json()
    assert honest["mileage_range"]["q10"] < honest["mileage_range"]["q50"] < honest["mileage_range"]["q90"]
    assert cut["risk"]["score"] > honest["risk"]["score"]
    assert client.post("/analyze", json={"model": "Ferrari"}).status_code == 422
    assert client.post("/analyze", json={"mileage": -5}).status_code == 422
    assert len(client.get("/examples").json()) == 3


def test_api_examples():
    # all demo examples must work through the real api
    from fastapi.testclient import TestClient
    from api.main import app
    client = TestClient(app)
    examples = client.get("/examples").json()
    levels = []
    for e in examples:
        r = client.post("/analyze", json=e["car"])
        assert r.status_code == 200, r.text
        levels.append(r.json()["risk"]["level"])
    assert levels == ["LOW", "HIGH", "HIGH"]
