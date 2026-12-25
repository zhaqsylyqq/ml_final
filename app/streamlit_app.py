# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# frontend. run: streamlit run app/streamlit_app.py

import os
import sys

import requests
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)   # streamlit sees only its own folder
from src.tracing import trace_web  # noqa: E402

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
API_KEY = os.getenv("API_KEY")
HEADERS = {"X-API-Key": API_KEY} if API_KEY else {}
COLORS = {"LOW": "#2e7d32", "MEDIUM": "#b75a00", "HIGH": "#b71c1c"}

# label in the form -> value like in the data
BODY = {"sedan": "седан", "SUV / crossover": "внедорожник", "hatchback": "хэтчбек", "wagon": "универсал", "other": "минивэн"}
FUEL = {"petrol": "бензин", "gas + petrol": "газ-бензин", "diesel": "дизель", "hybrid": "гибрид", "electric": "электричество"}
GEARBOX = {"automatic": "автомат", "manual": "механика", "CVT": "вариатор", "robot": "робот"}
DRIVE = {"front": "передний привод", "full": "полный привод", "rear": "задний привод"}
WHEEL = {"left": "слева", "right": "справа"}
CUSTOMS = {"yes": "Да", "no": "Нет"}
CITIES = {"Almaty": "Алматы", "Astana": "Астана", "Shymkent": "Шымкент", "Karaganda": "Караганда", "Aktobe": "Актобе",
          "Atyrau": "Атырау", "Aktau": "Актау", "Taraz": "Тараз", "Pavlodar": "Павлодар", "Kostanay": "Костанай",
          "Other": "Другой"}

st.set_page_config(page_title="Odometer check", page_icon="🚗", layout="wide")
st.cache_resource(trace_web)()   # one time, not on every click
st.title("Odometer Fraud Risk & Fair Price")
st.caption("Fill in the numbers from a car ad. No VIN and no payment needed.")


def km(x):
    return f"{x:,.0f}".replace(",", " ") + " km"


def tenge(x):
    return f"{x / 1e6:.2f} mln ₸"


def call_api(car):
    st.session_state.pop("result", None)  # dont show the old result if there is an error
    try:
        r = requests.post(f"{API_URL}/analyze", json=car, headers=HEADERS, timeout=30)
    except requests.RequestException:
        st.error("API is not running")
        return
    if r.status_code != 200:
        st.error(str(r.json().get("detail", "error")))
        return
    st.session_state["last_car"] = car
    st.session_state["result"] = r.json()


try:
    info = requests.get(f"{API_URL}/model-info", timeout=10).json()
    examples = requests.get(f"{API_URL}/examples", timeout=10).json()
except requests.RequestException:
    st.error("API is not running. Start it: uvicorn api.main:app --port 8000")
    st.stop()

with st.sidebar:
    st.header("System")
    st.write("Models from:", info["loaded_from"])
    for name, version in info["versions"].items():
        st.write(f"kolesa-{name}: version {version}")
    st.write("Trained on", info["n_train"], "ads,", len(info["models"]), "car models")

tab_example, tab_form, tab_photo = st.tabs(["Examples", "My car", "Photo check (experiment)"])

with tab_example:
    cols = st.columns(len(examples))
    for col, ex in zip(cols, examples):
        if col.button(ex["name"], width="stretch"):
            call_api(ex["car"])
        col.caption(ex["note"])

with tab_form:
    with st.form("car_form"):
        c1, c2, c3, c4 = st.columns(4)
        # 100+ car models: start typing in the box to find one
        model = c1.selectbox("Model", info["models"], index=info["models"].index("Toyota Camry"))
        year = c2.number_input("Year", 1985, 2026, 2015)
        price = c3.number_input("Price, tenge", 300000, 100000000, 9500000, 100000)
        mileage = c4.number_input("Mileage, km", 1000, 900000, 90000, 1000)
        engine = c1.number_input("Engine, l", 0.6, 8.0, 2.5, 0.1)
        fuel = c2.selectbox("Fuel", list(FUEL))
        gearbox = c3.selectbox("Gearbox", list(GEARBOX))
        drive = c4.selectbox("Drive", list(DRIVE))
        body = c1.selectbox("Body", list(BODY))
        wheel = c2.selectbox("Steering wheel", list(WHEEL))
        customs = c3.selectbox("Customs cleared", list(CUSTOMS))
        city = c4.selectbox("City", list(CITIES))
        if st.form_submit_button("Check the car", type="primary"):
            call_api({"model": model, "year": int(year), "price": int(price), "mileage": int(mileage),
                      "engine_l": float(engine), "fuel": FUEL[fuel], "gearbox": GEARBOX[gearbox],
                      "drive": DRIVE[drive], "body": BODY[body], "wheel": WHEEL[wheel],
                      "customs": CUSTOMS[customs], "city": CITIES[city]})

with tab_photo:
    st.write("CLIP says what is on the photo and if it looks worn or clean. It doesnt change the risk score.")
    photo = st.file_uploader("Photo of the car", type=["jpg", "jpeg", "png"])
    if photo is not None:
        left, right = st.columns([1, 2])
        left.image(photo)
        with st.spinner("CLIP is thinking..."):
            try:
                r = requests.post(f"{API_URL}/photo-check", files={"file": photo.getvalue()}, headers=HEADERS, timeout=120)
                if r.status_code == 200:
                    p = r.json()
                    right.metric("On the photo", p["photo_type"].replace("_", " "))
                    right.metric("Looks closer to", p["closer_to"], f"wear score {p['wear_score']}", delta_color="off")
                else:
                    right.error("photo check doesnt work now")
            except requests.RequestException:
                right.error("photo check doesnt work now")

r = st.session_state.get("result")
if r:
    level = r["risk"]["level"]
    # model C is trained on cars of 3+ years, for new cars we dont show its score
    score_text = f"(score {r['risk']['score']:.2f})" if r["risk"]["checked"] else "(car is too new for the risk model)"
    st.markdown(
        f"<div style='background:{COLORS[level]};color:white;padding:14px 20px;border-radius:8px;font-size:24px'>"
        f"<b>{r['title']}</b>: rollback risk <b>{level}</b> {score_text}</div>",
        unsafe_allow_html=True)
    st.write("")
    m, p = r["mileage_range"], r["price_range"]
    c1, c2 = st.columns(2)
    c1.metric("Declared mileage", km(r["declared"]["mileage"]))
    c1.write(f"Expected: **{km(m['q10'])} – {km(m['q90'])}**, typical {km(m['q50'])}")
    c2.metric("Price in the ad", tenge(r["declared"]["price"]))
    c2.write(f"Fair price: **{tenge(p['low'])} – {tenge(p['high'])}**, middle {tenge(p['fair'])}")

    # simple scale: grey = expected range, colored line = declared mileage
    right = max(m["q90"], r["declared"]["mileage"]) * 1.15
    left_pct, width_pct = m["q10"] / right * 100, (m["q90"] - m["q10"]) / right * 100
    st.markdown(
        f"<div style='position:relative;height:26px;background:#eceff1;border-radius:6px'>"
        f"<div style='position:absolute;left:{left_pct}%;width:{width_pct}%;height:26px;background:#90a4ae'></div>"
        f"<div style='position:absolute;left:{r['declared']['mileage'] / right * 100}%;width:6px;height:26px;"
        f"background:{COLORS[level]}'></div></div>", unsafe_allow_html=True)
    st.caption("Grey zone = expected mileage for 80% of such cars, colored line = mileage in the ad")

    t = r["if_typical_mileage"]
    if level != "LOW":
        text = f"If the real mileage is typical ({km(t['mileage'])}), a fair price is about **{tenge(t['fair'])}**."
        if t["overpay"] > 0:
            text += f" With this ad you would pay **{tenge(t['overpay'])}** more."
        st.warning(text)

    left, right = st.columns(2)
    with left:
        st.subheader("Why")
        for reason in r["reasons"]:
            st.write("•", reason)
        st.info(r["advice"])
    with right:
        st.subheader("What if the mileage was different?")
        new_km = st.slider("Mileage", 5000, 400000, min(400000, max(5000, r["declared"]["mileage"])), 5000)
        if st.button("Recalculate"):
            call_api({**st.session_state["last_car"], "mileage": new_km})
            st.rerun()
