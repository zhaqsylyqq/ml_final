# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# small checks. run: python -m pytest tests

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from prepare_data import to_number
from quality_gate import check_limits, compare
from src.drift import make_reference, psi
from src.features import FEATURES_A, Preprocessor, clean_listings, make_features
from src.names import find_model
from src.net import TableNet
from src.risk import simulate_rollback
from src.validate import check_filled_values


def one_ad(**changes):
    ad = {"ad_id": 1, "source": "x", "snap_year": 2026, "model": "Toyota Camry", "year": 2016, "price": 9000000,
          "city": "Алматы, алматинская область", "body": "Седан", "engine_l": 2.5, "fuel": "бензин", "mileage": 150000,
          "gearbox": "Автомат", "drive": "Передний привод", "wheel": "Справа", "color": "Белый металлик", "customs": "Да"}
    ad.update(changes)
    return ad


def test_find_model():
    assert find_model("ВАЗ (Lada) Granta 2190") == "Lada Granta"
    assert find_model("ВАЗ (Lada) 2170 (седан)") == "Lada Priora"
    assert find_model("BMW 525") == "BMW 5-series"
    assert find_model("Mercedes-Benz E 320") == "Mercedes-Benz E-class"
    assert find_model("Lexus RX 300") == "Lexus RX"
    assert find_model("Toyota RAV 4") == "Toyota RAV4"
    assert find_model("Toyota nan") is None


def test_to_number():
    assert to_number("8 200 000₸") == 8200000
    assert np.isnan(to_number("nan"))


def test_clean():
    ads = [one_ad(), one_ad(ad_id=2), one_ad(ad_id=3, mileage=None), one_ad(ad_id=4, mileage=250),
           one_ad(ad_id=5, mileage=111111), one_ad(ad_id=6, year=2010),
           one_ad(ad_id=7, mileage=123451), one_ad(ad_id=8, mileage=123451, price=8000000)]
    clean, _ = clean_listings(pd.DataFrame(ads), min_ads=1)
    # 7 and 8 are one car: we keep the lowest price, sellers usually go down
    assert list(clean["ad_id"]) == [1, 6, 8]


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
    train = pd.DataFrame({c: rng.normal(0, 1, 5000) for c in ["mileage", "price", "year"]})
    ref = make_reference(train)["price"]
    assert psi(rng.normal(0, 1, 5000), ref) < 0.05
    assert psi(rng.normal(1, 1, 5000), ref) > 0.2


def test_quality_gate():
    good = {"mileage_MAE": 50000, "mileage_coverage80": 80, "price_MAPE": 15, "price_R2": 0.94, "risk_PR_AUC": 0.75,
            "risk_precision_high": 0.8, "mileage_pinball": 17000}
    assert check_limits(good) == [] and compare(good, good) == []
    assert len(check_limits({**good, "price_MAPE": 25})) == 1
    assert len(compare({**good, "risk_PR_AUC": 0.70}, good)) == 1


def test_bad_data_is_found():
    # like the 2020 dataset: many ads with exactly 140 000 km
    df = pd.DataFrame({"source": "x", "mileage": [140000] * 30 + list(range(5000, 75000, 1000))})
    assert len(check_filled_values(df)) == 1
    # like the rejected dataset: mileage = age * 12142.857
    age = pd.Series(np.arange(3000) % 20 + 1)
    honest = 1001 + 7 * np.arange(3000)
    df = pd.DataFrame({"source": "x", "mileage": np.where(np.arange(3000) % 4 == 0, (age * 85000 / 7).round(), honest)})
    assert len(check_filled_values(df)) == 1


def test_net_without_torch_code():
    # numpy prediction works for unknown categories and empty numbers too
    pytest.importorskip("torch")
    cars = make_features(pd.DataFrame([one_ad(ad_id=i, year=2005 + i % 20) for i in range(300)]))
    prep = Preprocessor().fit(cars)
    X = prep.transform(cars)[FEATURES_A]
    net = TableNet([0.1, 0.5, 0.9], epochs=2, seeds=1).fit(X, cars["log_mileage"] + np.arange(300) / 300)
    new = prep.transform(make_features(pd.DataFrame([one_ad(color="new color", engine_l=None)])))[FEATURES_A]
    assert net.predict(new).shape == (1, 3) and np.isfinite(net.predict(new)).all()


def test_api(monkeypatch):
    import api.main as main
    monkeypatch.setattr(main, "save_to_db", lambda car, r: None)
    client = TestClient(main.app)
    honest = client.post("/analyze", json={"mileage": 190000}).json()
    cut = client.post("/analyze", json={"mileage": 40000}).json()
    assert honest["mileage_range"]["q10"] < honest["mileage_range"]["q50"] < honest["mileage_range"]["q90"]
    assert cut["risk"]["score"] > honest["risk"]["score"]
    # a car with a cut mileage costs less if its real mileage is typical
    assert cut["if_typical_mileage"]["fair"] < cut["price_range"]["fair"]
    new_car = client.post("/analyze", json={"year": 2026, "mileage": 50}).json()["risk"]
    assert new_car["level"] == "LOW" and not new_car["checked"] and honest["risk"]["checked"]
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


def test_health_and_metrics():
    import api.main as main
    client = TestClient(main.app)
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").json()["status"] == "ready"
    client.post("/analyze", json={"mileage": 190000})
    text = client.get("/metrics").text
    assert "risk_level_total" in text and "api_latency_seconds_bucket" in text


def test_api_key(monkeypatch):
    import api.main as main
    monkeypatch.setenv("API_KEY", "secret")
    client = TestClient(main.app)
    assert client.post("/analyze", json={}).status_code == 401
    assert client.post("/analyze", json={}, headers={"X-API-Key": "secret"}).status_code == 200
