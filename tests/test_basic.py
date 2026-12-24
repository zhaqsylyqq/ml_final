# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# small checks of parser, features and rollback simulation. run: python -m pytest tests

import numpy as np
import pandas as pd

from src.features import clean_listings, gen_code, make_features
from src.risk import simulate_rollback
from src.scraper import ad_id_from_url, hide_phones, parse_card_text, photo_urls


def one_ad(**changes):
    ad = {"ad_id": 1, "model": "Toyota Camry", "title": "Toyota Camry", "generation": None, "year": 2016,
          "price": 9000000, "city": "Алматы", "body": "седан", "engine_l": 2.5, "fuel": "бензин",
          "mileage": 150000, "gearbox": "автомат", "drive": "передний привод", "wheel": "слева",
          "color": "белый", "customs": "да", "is_new": False, "description": "Родной пробег, срочно"}
    ad.update(changes)
    return ad


def test_card_text():
    r = parse_card_text("2011 г., Б/у кроссовер, 2.5 л, бензин, Правый руль, КПП автомат, с пробегом 165 000 км, серебристый, люк")
    assert r["year"] == 2011 and r["mileage"] == 165000 and r["engine_l"] == 2.5
    assert r["wheel"] == "справа" and r["color"] == "серебристый" and r["gearbox"] == "автомат"


def test_no_mileage():
    assert parse_card_text("2000 г., Б/у седан, 2.2 л, бензин, КПП автомат, Срочно")["mileage"] is None


def test_phone_is_hidden():
    assert "777" not in hide_phones("звоните +7 777 123 45 67")
    assert "150 000" in hide_phones("пробег 150 000 км")


def test_photo_urls_unique():
    base = "https://kolesa-photos.kcdn.online/webp/02/abc-1/3-"
    assert photo_urls(f"{base}160x120.jpg {base}320x240.webp") == [f"{base}320x240.jpg"]


def test_url():
    assert ad_id_from_url("https://kolesa.kz/a/show/123?x=1") == 123
    assert ad_id_from_url("https://google.com") is None


def test_gen_code():
    assert gen_code("2020 - н.в. XV70 рестайлинг (V75)") == "XV70 рестайлинг (V75)"


def test_clean():
    df = pd.DataFrame([one_ad(), one_ad(ad_id=2), one_ad(ad_id=3, mileage=None), one_ad(ad_id=4, mileage=5),
                       one_ad(ad_id=5, year=2010)])
    clean, _ = clean_listings(df)
    assert list(clean["ad_id"]) == [1, 5]


def test_features():
    f = make_features(pd.DataFrame([one_ad()])).iloc[0]
    assert f["age"] == 10 and f["km_per_year"] == 15000
    assert f["txt_native_km"] == 1 and f["txt_urgent"] == 1 and f["txt_one_owner"] == 0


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
    from monitor import psi
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 5000)
    assert psi(a, rng.normal(0, 1, 5000)) < 0.05
    assert psi(a, rng.normal(1, 1, 5000)) > 0.2
