# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# one name for one car model. datasets write it in different ways: "E 320", "Priora 2170 (седан)", "RAV 4"

import re

BRANDS = {"ВАЗ (Lada)": "Lada", "ВАЗ": "Lada", "ГАЗ": "GAZ", "УАЗ": "UAZ", "ЗАЗ": "ZAZ", "Li": "Li Auto"}
TWO_WORDS = ["ВАЗ (Lada)", "Land Rover", "Great Wall", "Alfa Romeo", "Aston Martin", "Li Auto"]
CLASSES = {"Mercedes-Benz": r"^([A-Z]{1,3}) ?\d", "Lexus": r"^([A-Z]{2}) ?\d", "Infiniti": r"^(FX|EX|JX|G|M|Q) ?\d{2}\b"}


def split_brand(title):
    text = re.sub(r"\s+", " ", str(title).replace("\xa0", " ")).strip()
    for name in TWO_WORDS:
        if text.lower().startswith(name.lower()):
            return name, text[len(name):].strip()
    brand, _, model = text.partition(" ")
    return brand, model


def lada(model):
    if "Priora" in model or re.search(r"\b217\d", model):
        return "Priora"
    if "Granta" in model or re.search(r"\b219\d", model):
        return "Granta"
    if re.search(r"Нива|Niva|\b2121|\b2131", model):
        return "Niva"
    for name in ["Vesta", "Largus", "XRAY", "Kalina"]:
        if name.lower() in model.lower().replace("-", ""):
            return name
    number = re.search(r"\b21\d{2,3}\b", model)
    return number.group(0) if number else model


def find_model(title):
    # "Mercedes-Benz E 320" -> "Mercedes-Benz E-class", "BMW 525" -> "BMW 5-series"
    brand, model = split_brand(title)
    model = re.sub(r"\(.*?\)", "", model.replace("(Lada)", "")).replace("’", "'").strip()
    if not model or model.lower() == "nan":
        return None
    name = BRANDS.get(brand, brand)
    if name == "Lada":
        return "Lada " + lada(model)
    if "nexia" in model.lower():
        return "Daewoo / Ravon Nexia"
    if name == "BMW":
        if re.match(r"^\d{3}", model):
            return f"BMW {model[0]}-series"
        model = model.split()[0]
    if name == "Toyota":
        model = re.sub(r"^RAV ?4.*", "RAV4", model)
        model = re.sub(r"^Camry .*", "Camry", model)
    if name in CLASSES:
        m = re.match(CLASSES[name], re.sub(r"^AMG ", "", model))
        if m:
            return f"{name} {m.group(1)}" + ("-class" if name == "Mercedes-Benz" else "")
    return f"{name} {model}"
