# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# frontend. run: streamlit run app/streamlit_app.py

import base64
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
COLORS = {"LOW": "#2e7d32", "MEDIUM": "#ef6c00", "HIGH": "#c62828"}

st.set_page_config(page_title="Odometer check", page_icon="🚗", layout="wide")
st.title("Odometer Fraud Risk & Fair Price")
st.caption("Paste a link to a kolesa.kz ad. No VIN and no payment needed.")


def km(x):
    return f"{x:,.0f}".replace(",", " ") + " km"


def tenge(x):
    return f"{x / 1e6:.2f} mln ₸"


def call_api(body):
    try:
        r = requests.post(f"{API_URL}/analyze", json=body, timeout=90)
    except requests.RequestException:
        st.error("API is not running")
        return None
    if r.status_code != 200:
        st.error(r.json().get("detail", "error"))
        return None
    return r.json()


# sidebar: model versions and saved examples
with st.sidebar:
    st.header("System")
    try:
        info = requests.get(f"{API_URL}/model-info", timeout=10).json()
        st.write("Models loaded from:", info["loaded_from"])
        st.write("Versions:", info["versions"])
        st.write("Trained on", info["n_train"], "ads,", len(info["models"]), "car models")
        examples = requests.get(f"{API_URL}/examples", timeout=10).json()
    except requests.RequestException:
        st.error("API is not running")
        examples = []

tab_link, tab_example = st.tabs(["Link from kolesa.kz", "Saved examples (no internet)"])
with tab_link:
    url = st.text_input("Link", placeholder="https://kolesa.kz/a/show/...")
    if st.button("Check the car", type="primary") and url:
        with st.spinner("Reading the ad and photos..."):
            st.session_state["body"] = {"url": url}
            st.session_state["result"] = call_api({"url": url})
with tab_example:
    for ex in examples:
        if st.button(ex["name"], help=ex["note"]):
            st.session_state["body"] = {"example": ex["name"]}
            st.session_state["result"] = call_api({"example": ex["name"]})
        st.caption(ex["note"])

r = st.session_state.get("result")
if r:
    level = r["risk"]["level"]
    st.markdown(
        f"<div style='background:{COLORS[level]};color:white;padding:16px 20px;border-radius:8px;font-size:26px'>"
        f"<b>{r['title']}</b>: rollback risk <b>{level}</b> (score {r['risk']['score']:.2f})</div>",
        unsafe_allow_html=True)
    st.write("")
    c1, c2, c3 = st.columns(3)
    m = r["mileage_range"]
    c1.metric("Declared mileage", km(r["declared"]["mileage"]))
    c1.write(f"Expected: **{km(m['q10'])} – {km(m['q90'])}**, typical {km(m['q50'])}")
    p = r["price_range"]
    c2.metric("Price in the ad", tenge(r["declared"]["price"]))
    c2.write(f"Fair price: **{tenge(p['low'])} – {tenge(p['high'])}**, middle {tenge(p['fair'])}")
    c3.metric("Mileage by photos", km(r["photo_mileage"]) if r["photo_mileage"] else "no photos")
    c3.write("What mileage the car looks like (CLIP)")

    # simple scale: grey = expected range, line = declared mileage
    right = max(m["q90"], r["declared"]["mileage"]) * 1.15
    left_pct, width_pct = m["q10"] / right * 100, (m["q90"] - m["q10"]) / right * 100
    st.markdown(
        f"<div style='position:relative;height:26px;background:#eceff1;border-radius:6px'>"
        f"<div style='position:absolute;left:{left_pct}%;width:{width_pct}%;height:26px;background:#90a4ae'></div>"
        f"<div style='position:absolute;left:{r['declared']['mileage'] / right * 100}%;width:5px;height:26px;"
        f"background:{COLORS[level]}'></div></div>", unsafe_allow_html=True)
    st.caption("Grey zone = expected mileage (80% of such cars), colored line = declared mileage")

    st.subheader("Why")
    for reason in r["reasons"]:
        st.write("•", reason)
    st.info(r["advice"])

    if r["photos"]:
        cols = st.columns(4)
        for i, src in enumerate(r["photos"]):
            col = cols[i % 4]
            if src.startswith("http"):
                col.image(src)
            elif os.path.exists(src):
                with open(src, "rb") as f:
                    data = base64.b64encode(f.read()).decode()
                col.markdown(f"<img src='data:image/jpeg;base64,{data}' style='width:100%'>", unsafe_allow_html=True)

    st.subheader("What if the seller rolled it back?")
    new_km = st.slider("Declared mileage", 5000, 400000, int(r["declared"]["mileage"]), 5000)
    if st.button("Recalculate"):
        body = dict(st.session_state["body"])
        body["mileage"] = new_km
        new = call_api(body)
        if new:
            st.session_state["result"] = new
            st.rerun()
