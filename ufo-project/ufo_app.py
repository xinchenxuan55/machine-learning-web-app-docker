"""Streamlit frontend for the locally deployed UFO project."""

from __future__ import annotations

import os
from pathlib import Path

import altair as alt
import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parent
BACKEND_URL = os.getenv("UFO_BACKEND_URL", "http://127.0.0.1:8001").rstrip("/")

st.set_page_config(
    page_title="UFO Sightings Intelligence",
    page_icon="🛸",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background:#fff; }
    .block-container { max-width: 1200px; padding-top: 2rem; }
    .hero { background:linear-gradient(120deg,#f8fbff,#eef4ff); border:1px solid #dce5f4;
      border-radius:22px; padding:28px 32px; margin-bottom:18px; }
    .eyebrow { color:#385f9e; font-size:.72rem; letter-spacing:.13em; font-weight:800; }
    .hero h1 { color:#18263d; font-size:2.4rem; letter-spacing:-.035em; margin:.4rem 0; }
    .hero p { color:#5c6d86; max-width:820px; line-height:1.6; margin:0; }
    .result { background:#fff; border:1px solid #dce5f4; border-radius:18px;
      padding:20px; box-shadow:0 8px 24px rgba(43,65,98,.07); }
    .shape { color:#315b9a; font-size:2.5rem; font-weight:800; }
    div[data-testid="stMetric"] { border:1px solid #dce5f4; border-radius:14px;
      background:#fff; padding:12px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "processed" / "ufo_clean.csv")


@st.cache_data(ttl=15)
def health(url: str) -> tuple[bool, dict]:
    try:
        response = requests.get(f"{url}/health", timeout=3)
        response.raise_for_status()
        return True, response.json()
    except requests.RequestException as exc:
        return False, {"error": str(exc)}


data = load_data()
with st.sidebar:
    st.markdown("## UFO Intelligence")
    st.caption("80,328 cleaned public sightings")
    st.divider()
    backend_url = st.text_input("FastAPI backend", value=BACKEND_URL)
    online, service = health(backend_url)
    if online:
        st.success("Backend online")
        st.caption(
            f"Top-1 accuracy: {service['accuracy_top1']:.1%}\n\n"
            f"Top-3 accuracy: {service['accuracy_top3']:.1%}"
        )
    else:
        st.error("Backend offline")
    st.divider()
    st.info(
        "A reported shape is a witness label, not proof of an object's identity. "
        "Context features explain only a modest part of the label."
    )

st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">STREAMLIT · FASTAPI · UVICORN · LOCAL DEPLOYMENT</div>
      <h1>What shape do similar sightings tend to report?</h1>
      <p>Explore 80,328 cleaned historical UFO sighting records and call the
      local FastAPI model with country, region, season, time, location, and
      encounter duration. The project demonstrates the same frontend/backend
      architecture as the MNIST canvas recognizer.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

predict_tab, explore_tab, model_tab = st.tabs(
    ["Shape prediction", "Explore sightings", "Model & limits"]
)

with predict_tab:
    left, right = st.columns([1, 1.1], gap="large")
    with left:
        st.markdown("### Sighting context")
        with st.form("ufo_prediction"):
            country = st.selectbox(
                "Country",
                options=data["country"].value_counts().head(25).index.tolist(),
                index=0,
            )
            region_options = data.loc[data["country"].eq(country), "region"].value_counts().head(30).index.tolist()
            if not region_options:
                region_options = ["Unknown"]
            region = st.selectbox("Region / state", options=region_options)
            col_a, col_b = st.columns(2)
            season = col_a.selectbox("Season", ["Winter", "Spring", "Summer", "Autumn", "Unknown"])
            hour = col_b.slider("Hour of day", 0, 23, 21)
            col_c, col_d = st.columns(2)
            year = col_c.slider("Year", int(data["year"].min()), int(data["year"].max()), 2010)
            month = col_d.slider("Month", 1, 12, 10)
            col_e, col_f = st.columns(2)
            latitude = col_e.number_input("Latitude", -90.0, 90.0, 34.05, 0.1)
            longitude = col_f.number_input("Longitude", -180.0, 180.0, -118.24, 0.1)
            minutes = st.slider("Encounter duration · minutes", 1, 180, 5)
            submitted = st.form_submit_button(
                "Predict reported shape",
                type="primary",
                use_container_width=True,
            )
    with right:
        st.markdown("### Backend response")
        if not submitted:
            st.info("Submit the sighting context to call `POST /predict` on FastAPI.")
        else:
            payload = {
                "country": country,
                "region": region,
                "season": season,
                "year": year,
                "month": month,
                "hour": hour,
                "latitude": latitude,
                "longitude": longitude,
                "encounter_seconds": minutes * 60,
            }
            try:
                response = requests.post(
                    f"{backend_url}/predict",
                    json=payload,
                    timeout=10,
                )
                response.raise_for_status()
                result = response.json()
            except requests.RequestException as exc:
                result = None
                st.error(f"Prediction failed: {exc}")
            if result:
                st.markdown(
                    f"""
                    <div class="result">
                      <div style="color:#68778e;font-weight:700">MOST LIKELY REPORTED SHAPE</div>
                      <div class="shape">{result['predicted_shape']}</div>
                      <div style="font-size:1.15rem;color:#263b5c">
                        {result['confidence']:.1%} model probability
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if result.get("warning"):
                    st.warning(result["warning"])
                chart_data = pd.DataFrame(result["top5"])
                chart = (
                    alt.Chart(chart_data)
                    .mark_bar(cornerRadiusEnd=5, color="#3f6da8")
                    .encode(
                        y=alt.Y("shape:N", sort="-x", title=None),
                        x=alt.X(
                            "probability:Q",
                            title="Probability",
                            axis=alt.Axis(format="%"),
                        ),
                        tooltip=["shape:N", alt.Tooltip("probability:Q", format=".2%")],
                    )
                    .properties(height=270)
                )
                st.altair_chart(chart, width="stretch")

with explore_tab:
    metrics = st.columns(5)
    metrics[0].metric("Sightings", f"{len(data):,}")
    metrics[1].metric("Countries", f"{data['country'].nunique()}")
    metrics[2].metric("Shapes", f"{data['shape'].nunique()}")
    metrics[3].metric("Years", f"{int(data['year'].min())}–{int(data['year'].max())}")
    metrics[4].metric("Most reported", data["shape"].value_counts().index[0])
    chart_left, chart_right = st.columns(2, gap="large")
    with chart_left:
        st.markdown("### Most reported shapes")
        shape_counts = (
            data["shape"].value_counts().rename_axis("shape").reset_index(name="sightings")
        )
        shape_chart = (
            alt.Chart(shape_counts.head(12))
            .mark_bar(color="#4c78b5", cornerRadiusEnd=5)
            .encode(
                y=alt.Y("shape:N", sort="-x", title=None),
                x=alt.X("sightings:Q", title="Sightings"),
                tooltip=["shape:N", alt.Tooltip("sightings:Q", format=",.0f")],
            )
            .properties(height=360)
        )
        st.altair_chart(shape_chart, width="stretch")
    with chart_right:
        st.markdown("### Sightings over time")
        yearly = data.groupby("year", as_index=False).size().rename(columns={"size": "sightings"})
        year_chart = (
            alt.Chart(yearly)
            .mark_area(line={"color": "#315b9a"}, color="#dbe8fa")
            .encode(
                x=alt.X("year:Q", title="Year"),
                y=alt.Y("sightings:Q", title="Reported sightings"),
                tooltip=["year:Q", alt.Tooltip("sightings:Q", format=",.0f")],
            )
            .properties(height=360)
        )
        st.altair_chart(year_chart, width="stretch")
    st.markdown("### Leading countries in this dataset")
    country_counts = data["country"].value_counts().head(15).rename_axis("country").reset_index(name="sightings")
    country_chart = (
        alt.Chart(country_counts)
        .mark_bar(color="#6f95c9", cornerRadiusEnd=5)
        .encode(
            y=alt.Y("country:N", sort="-x", title=None),
            x=alt.X("sightings:Q", title="Sightings", scale=alt.Scale(type="log")),
            tooltip=["country:N", alt.Tooltip("sightings:Q", format=",.0f")],
        )
        .properties(height=360)
    )
    st.altair_chart(country_chart, width="stretch")

with model_tab:
    st.markdown("### Model card")
    st.markdown(
        """
        The model predicts **witness-reported shape**, one of 21 cleaned labels,
        using country, region, season, year, month, hour, latitude, longitude,
        and encounter duration. Rare shapes with fewer than 30 records are grouped
        into **Other** so evaluation is honest.

        The deployed model is a `HistGradientBoostingClassifier` behind a
        preprocessing pipeline. Its accuracy is modest because shape is weakly
        determined by time and place, and this is a valuable result: context alone
        cannot reliably infer what a witness says they saw.
        """
    )
    if online:
        st.code(
            f"Top-1 accuracy: {service['accuracy_top1']:.2%}\n"
            f"Top-3 accuracy: {service['accuracy_top3']:.21%}\n"
            f"Model version: {service['version']}",
            language="text",
        )
        try:
            model_card = requests.get(f"{backend_url}/model", timeout=5).json()
            st.dataframe(
                pd.DataFrame(
                    [
                        ["Test rows", f"{model_card['test_rows']:,}"],
                        ["Training rows", f"{model_card['train_rows']:,}"],
                        ["Majority-class baseline", f"{model_card['majority_baseline']:.2%}"],
                        ["Top-1 accuracy", f"{model_card['accuracy_top1']:.2%}"],
                        ["Top-3 accuracy", f"{model_card['accuracy_top3']:.2%}"],
                        ["Macro F1", f"{model_card['macro_f1']:.3f}"],
                    ],
                    columns=["Metric", "Value"],
                ),
                hide_index=True,
                width="stretch",
            )
        except requests.RequestException:
            st.warning("Start the backend to load the full model card.")
