"""Streamlit frontend with a drawable canvas and FastAPI backend."""

from __future__ import annotations

from io import BytesIO
import json
import os
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
from PIL import Image
import requests
import streamlit as st
from streamlit_drawable_canvas import st_canvas

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.mnist_app.preprocessing import preview_28, preprocess_canvas

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
CANVAS_SIZE = 340

st.set_page_config(
    page_title="MNIST Canvas Lab",
    page_icon="✍",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(180deg,#ffffff 0%,#f7fbfa 100%); }
    .block-container { max-width: 1180px; padding-top: 2.2rem; padding-bottom: 3rem; }
    .hero { border:1px solid #d7e5e0; border-radius:22px; padding:28px 32px;
      background:linear-gradient(120deg,#ffffff 0%,#eef8f5 100%); margin-bottom:18px; }
    .eyebrow { color:#0b6e69; font-weight:800; letter-spacing:.12em; font-size:.72rem; }
    .hero h1 { color:#17312e; margin:.35rem 0 .45rem; font-size:2.5rem; letter-spacing:-.035em; }
    .hero p { color:#5d716c; margin:0; max-width:800px; line-height:1.6; }
    .result-card { background:#fff; border:1px solid #d7e5e0; border-radius:18px;
      padding:20px 22px; box-shadow:0 7px 24px rgba(23,49,46,.06); }
    .digit { font-size:5.2rem; line-height:1; font-weight:800; color:#0b6e69; }
    .confidence { font-size:1.35rem; color:#17312e; font-weight:700; }
    .muted { color:#667975; }
    .success-pill { display:inline-block; background:#e3f3ef; color:#0b6e69;
      border-radius:999px; padding:4px 11px; font-weight:700; font-size:.78rem; }
    .warning-pill { display:inline-block; background:#fff3dc; color:#8b6117;
      border-radius:999px; padding:4px 11px; font-weight:700; font-size:.78rem; }
    div[data-testid="stMetric"] { background:#fff; border:1px solid #d7e5e0;
      border-radius:14px; padding:12px 14px; }
    .stButton>button { border-radius:11px; min-height:46px; font-weight:750; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=10, show_spinner=False)
def backend_health(url: str) -> tuple[bool, dict]:
    try:
        response = requests.get(f"{url}/health", timeout=3)
        response.raise_for_status()
        return True, response.json()
    except requests.RequestException as exc:
        return False, {"error": str(exc)}


def send_canvas(image: Image.Image, url: str) -> tuple[dict | None, str | None]:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    try:
        response = requests.post(
            f"{url}/predict",
            files={"img": ("canvas.png", buffer.getvalue(), "image/png")},
            timeout=20,
        )
        response.raise_for_status()
        return response.json(), None
    except requests.RequestException as exc:
        detail = str(exc)
        if getattr(exc, "response", None) is not None:
            try:
                detail = exc.response.json().get("detail", detail)
            except (ValueError, json.JSONDecodeError):
                pass
        return None, detail


with st.sidebar:
    st.markdown("## MNIST Canvas Lab")
    st.caption("Improved recognition with MNIST-aware preprocessing")
    st.divider()
    backend_url = st.text_input("FastAPI backend", value=BACKEND_URL)
    healthy, health = backend_health(backend_url)
    if healthy:
        st.success("Backend online")
        accuracy = health.get("test_accuracy")
        st.caption(
            f"Model: {health.get('version', 'unknown')}"
            + (f"\n\nTest accuracy: {accuracy:.2%}" if accuracy is not None else "")
        )
    else:
        st.error("Backend offline")
        st.caption("Start FastAPI/uvicorn on port 8000, then refresh.")
    st.divider()
    st.markdown("### Tips for a better drawing")
    st.markdown(
        "- Draw one digit.\n"
        "- Keep strokes connected.\n"
        "- Size and position are normalized automatically.\n"
        "- Use undo or clear if a stray mark remains."
    )

st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">STREAMLIT FRONTEND · FASTAPI BACKEND · LOCAL DEPLOYMENT</div>
      <h1>Draw a digit. Let the model explain its answer.</h1>
      <p>Your canvas is cropped, resized to preserve shape, centered by pixel mass,
      and normalized to 28 × 28 before prediction. The preprocessing fixes the
      position and scale shortcuts that make raw canvas resizing unreliable.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

left, right = st.columns([1.02, 1.18], gap="large")
with left:
    st.markdown("### Draw your digit")
    canvas_result = st_canvas(
        fill_color="rgba(0,0,0,0)",
        stroke_width=18,
        stroke_color="#ffffff",
        background_color="#000000",
        height=CANVAS_SIZE,
        width=CANVAS_SIZE,
        drawing_mode="freedraw",
        update_streamlit=True,
        return_image_data=True,
        key="mnist_canvas",
    )
    predict_clicked = st.button(
        "Predict digit",
        type="primary",
        use_container_width=True,
        disabled=canvas_result.image_data is None,
    )

canvas_array = canvas_result.image_data if canvas_result is not None else None
normalized = None
if canvas_array is not None:
    rgba = np.asarray(canvas_array, dtype=np.uint8)
    if rgba.ndim == 3 and rgba.shape[2] >= 3:
        normalized = preprocess_canvas(rgba[:, :, :3])

with right:
    st.markdown("### Model at work")
    if normalized is None or normalized.blank:
        st.info("Draw a visible digit on the canvas, then select **Predict digit**.")
    elif not predict_clicked:
        preview_col, explanation_col = st.columns([1, 1.7])
        with preview_col:
            st.image(
                preview_28(normalized.image),
                caption="Normalized 28 × 28 input",
                width=180,
            )
        with explanation_col:
            st.markdown(
                """
                **Your drawing is normalized before it reaches the model.**

                The crop preserves aspect ratio, fits the longest side to 20 pixels,
                and places the digit's center of mass at the middle of a 28 × 28 field.
                """
            )
    else:
        result, error = send_canvas(Image.fromarray(rgba), backend_url)
        if error:
            st.error(f"Prediction failed: {error}")
        elif result and not result.get("ok"):
            st.warning(result.get("message", "No digit detected."))
        else:
            prediction = int(result["prediction"])
            confidence = float(result["confidence"])
            margin = float(result["margin"])
            warnings = result.get("warnings", [])
            result_cols = st.columns([0.75, 1.25])
            with result_cols[0]:
                pill = (
                    "<span class='success-pill'>HIGH CONFIDENCE</span>"
                    if confidence >= 0.90 and not warnings
                    else "<span class='warning-pill'>REVIEW DRAWING</span>"
                )
                st.markdown(
                    f"""
                    <div class="result-card">
                      <div class="muted">PREDICTED DIGIT</div>
                      <div class="digit">{prediction}</div>
                      <div class="confidence">{confidence:.1%} confidence</div>
                      <div class="muted">Margin over second choice: {margin:.1%}</div>
                      <div style="margin-top:10px">{pill}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with result_cols[1]:
                probability_frame = pd.DataFrame(
                    {
                        "Digit": [str(index) for index in range(10)],
                        "Probability": result["probabilities"],
                    }
                )
                probability_chart = (
                    alt.Chart(probability_frame)
                    .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                    .encode(
                        x=alt.X("Digit:N", title="Digit", sort=[str(i) for i in range(10)]),
                        y=alt.Y(
                            "Probability:Q",
                            title="Model probability",
                            axis=alt.Axis(format="%"),
                            scale=alt.Scale(domain=[0, 1]),
                        ),
                        color=alt.condition(
                            alt.datum.Digit == str(prediction),
                            alt.value("#0b6e69"),
                            alt.value("#b9dcd5"),
                        ),
                        tooltip=["Digit:N", alt.Tooltip("Probability:Q", format=".2%")],
                    )
                    .properties(height=255)
                )
                st.altair_chart(probability_chart, width="stretch")

            for warning in warnings:
                st.warning(warning)

            preview_col, stats_col = st.columns([0.8, 1.7])
            with preview_col:
                preview = np.asarray(result["preprocessing"]["normalized_preview"]).reshape(28, 28)
                st.image(
                    preview_28(preview.astype(np.float32)),
                    caption="Normalized input sent to model",
                    width=170,
                )
            with stats_col:
                preprocessing = result["preprocessing"]
                top3 = " · ".join(
                    f"{item['digit']} ({item['probability']:.1%})"
                    for item in result["top3"]
                )
                st.markdown(
                    f"""
                    **Top three:** {top3}

                    **Normalization:** cropped to {preprocessing['source_bbox']},
                    resized to {preprocessing['resized_shape']},
                    shifted by {tuple(preprocessing['shift'])},
                    with {preprocessing['foreground_pixels']:,} drawn pixels.
                    """
                )

with st.expander("Why is this better than resizing the whole canvas directly?"):
    st.markdown(
        """
        A digit drawn large or near one edge is very different from centered MNIST
        training images. Directly shrinking a 320 px canvas keeps that background
        and makes the digit too small or off-center. This project measures both
        pipelines on simulated freehand canvases with random position, scale, and
        rotation; the metrics are shown in the README and `/health` response.
        """
    )
