# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# download and parse kolesa.kz pages (used by collect.py and by the api)

import json
import random
import re
import threading
import time

import requests
from bs4 import BeautifulSoup

BASE = "https://kolesa.kz"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0 Safari/537.36",
    "Accept-Language": "ru-RU,ru;q=0.9",
}

# slug on the site -> model name in our data
# wrong slug doesnt give 404, site just shows the whole brand, so slugs were checked by hand
MODELS = {
    "toyota/camry": "Toyota Camry",
    "toyota/corolla": "Toyota Corolla",
    "toyota/rav-4": "Toyota RAV4",
    "toyota/land-cruiser-prado": "Toyota Land Cruiser Prado",
    "hyundai/sonata": "Hyundai Sonata",
    "hyundai/elantra": "Hyundai Elantra",
    "hyundai/tucson": "Hyundai Tucson",
    "kia/rio": "Kia Rio",
    "kia/k-5": "Kia K5",
    "kia/sportage": "Kia Sportage",
    "vaz/lada-granta": "Lada Granta",
    "vaz/vesta": "Lada Vesta",
    "ravon/nexia-r3": "Ravon Nexia R3",
    "chevrolet/cobalt": "Chevrolet Cobalt",
    "volkswagen/polo": "Volkswagen Polo",
}


COLORS = ["белый", "черный", "чёрный", "серый", "серебристый", "синий", "голубой", "красный", "вишня",
          "бордовый", "зеленый", "бежевый", "коричневый", "золотистый", "оранжевый", "желтый",
          "фиолетовый", "бронзовый", "мокрый асфальт", "темно-синий", "темно-зеленый"]


class Blocked(Exception):
    pass


class Fetcher:
    # one common speed limit for all threads
    def __init__(self, delay=1.0):
        self.delay = delay
        self.lock = threading.Lock()
        self.next_time = 0
        self.fails = 0
        self.stopped = False
        self.session = requests.Session()
        self.session.headers.update(HEADERS)

    def wait(self):
        with self.lock:
            now = time.time()
            start = max(now, self.next_time)
            self.next_time = start + self.delay * random.uniform(0.7, 1.4)
        time.sleep(max(0, start - now))

    def get(self, url, timeout=20):
        if self.stopped:
            raise Blocked("stopped")
        self.wait()
        try:
            r = self.session.get(url, timeout=timeout)
        except requests.RequestException as e:
            self.on_fail(str(e)[:80])
            return None
        if r.status_code in (403, 429, 468, 503):
            self.on_fail(str(r.status_code))
            return None
        self.fails = 0
        if r.status_code != 200:
            return None
        r.encoding = "utf-8"
        return r.text

    def on_fail(self, reason):
        # site is unhappy: make a pause and go slower
        with self.lock:
            self.fails += 1
            fails = self.fails
            pause = min(300, 15 * 2 ** fails)
            self.next_time = max(self.next_time, time.time() + pause)
            self.delay = min(4.0, self.delay * 1.2)
        print(f"  fail #{fails} ({reason}), pause {pause}s, delay {self.delay:.1f}s", flush=True)
        if fails >= 6:
            self.stopped = True
            raise Blocked(reason)


def to_int(text):
    digits = re.sub(r"\D", "", text or "")
    return int(digits) if digits else None


def clean(text):
    return re.sub(r"\s+", " ", (text or "").replace("\xa0", " ")).strip()


def hide_phones(text):
    # privacy: sellers write phone numbers inside the description
    return re.sub(r"(\+?[78][\s\-()]*)?\d{3}[\s\-()]*\d{3}[\s\-]*\d{2}[\s\-]*\d{2}", "[phone]", text or "")


def photo_urls(html):
    # same photo comes in many sizes, keep one small jpg per photo
    urls = []
    seen = set()
    for base, num in re.findall(r"(https://[\w.\-]*kcdn\.online/webp/\w+/[\w\-]+)/(\d+)-", html):
        if (base, num) not in seen:
            seen.add((base, num))
            urls.append(f"{base}/{num}-320x240.jpg")
    return urls


def parse_card_text(text):
    # "2011 г., Б/у кроссовер, 2.5 л, бензин, КПП автомат, с пробегом 165 000 км, серебристый, ..."
    out = {}
    m = re.search(r"\b(19|20)\d{2}\b", text)
    out["year"] = int(m.group()) if m else None
    m = re.search(r"Б/у ([\w\s\-]+?),", text)
    out["body"] = m.group(1).strip() if m else None
    m = re.search(r"(\d+(?:\.\d+)?) л\b", text)
    out["engine_l"] = float(m.group(1)) if m else None
    out["fuel"] = None
    for fuel in ["газ-бензин", "гибрид", "бензин", "дизель", "электричество", "газ"]:
        if fuel in text:
            out["fuel"] = fuel
            break
    m = re.search(r"КПП (\w+)", text)
    out["gearbox"] = m.group(1) if m else None
    out["wheel"] = "справа" if "равый руль" in text else "слева"
    m = re.search(r"с пробегом ([\d\s]+) км", text)
    out["mileage"] = to_int(m.group(1)) if m else None
    out["color"] = None
    for part in text.lower().split(","):
        if part.strip() in COLORS:
            out["color"] = part.strip()
            break
    return out


def parse_list(html, model_name):
    soup = BeautifulSoup(html, "lxml")
    ads = []
    for card in soup.select("div.a-card[data-id]"):
        desc = card.select_one(".a-card__description")
        price = card.select_one(".a-card__price")
        title = card.select_one(".a-card__title")
        if desc is None or price is None or title is None:
            continue
        text = clean(desc.get_text())
        ad = {"ad_id": int(card["data-id"]), "model": model_name}
        ad["title"] = clean(title.get_text())
        ad["price"] = to_int(price.get_text())
        ad.update(parse_card_text(text))
        ad["card_text"] = hide_phones(text)
        region = card.select_one('[data-test="region"]')
        ad["city"] = clean(region.get_text()) if region else None
        date = card.select_one(".a-card__param--date")
        ad["card_date"] = clean(date.get_text()) if date else None
        ad["photos"] = photo_urls(str(card))
        ads.append(ad)
    return ads


def read_json_var(html, name):
    m = re.search(r"\b" + name + r"\s*=\s*(?=\{)", html)
    if m is None:
        return {}
    try:
        return json.JSONDecoder().raw_decode(html[m.end():])[0]
    except ValueError:
        return {}


def parse_ad(html):
    soup = BeautifulSoup(html, "lxml")
    spec = {}
    for dt in soup.select(".offer__parameters dt"):
        dd = dt.find_next_sibling("dd")
        if dd is not None:
            spec[clean(dt.get_text())] = clean(dd.get_text())

    data = read_json_var(html, "data")
    product = read_json_var(html, "digitalData").get("product", {})
    if not product.get("id"):
        return None

    engine = spec.get("Объем двигателя, л", "")
    m = re.search(r"(\d+(?:\.\d+)?)", engine)
    engine_l = float(m.group(1)) if m else None
    m = re.search(r"\(([^)]+)\)", engine)
    fuel = m.group(1) if m else None
    year = soup.select_one("h1 .year")
    wheel = spec.get("Руль", "").lower() or None
    attrs = product.get("attributes", {})
    text = data.get("advert", {}).get("descriptionText") or ""
    text = clean(BeautifulSoup(text, "lxml").get_text(" "))
    customs = spec.get("Растаможен в Казахстане")

    gallery = soup.select_one(".offer__gallery")
    return {
        "ad_id": int(product["id"]),
        "title": clean(f"{attrs.get('brand', '')} {attrs.get('model', '')}"),
        "generation": spec.get("Поколение"),
        "year": to_int(year.get_text()) if year else None,
        "price": product.get("unitPrice"),
        "city": spec.get("Город"),
        "body": spec.get("Кузов", "").lower() or None,
        "engine_l": engine_l,
        "fuel": fuel,
        "mileage": to_int(spec.get("Пробег")),
        "gearbox": spec.get("Коробка передач", "").lower() or None,
        "drive": spec.get("Привод", "").lower() or None,
        "wheel": wheel,
        "color": spec.get("Цвет", "").lower() or None,
        "customs": customs.lower() if customs else None,
        "is_new": product.get("isNewAuto"),
        "publish_date": (product.get("publicationDate") or "")[:10] or None,
        "description": hide_phones(text),
        "photos": photo_urls(str(gallery)) if gallery else [],
    }


def ad_id_from_url(url):
    m = re.search(r"/a/show/(\d+)", url)
    if m is None and url.strip().isdigit():
        return int(url)
    return int(m.group(1)) if m else None
