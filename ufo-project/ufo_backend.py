"""FastAPI backend for the UFO sightings project."""

from __future__ import annotations

import os
from pathlib import Path
import sys

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ufo_app.preprocessing import FEATURE_COLUMNS

app = FastAPI(
    title="UFO Sightings Intelligence API",
    version="1.0.0",
    description="Predicts a likely reported UFO shape from sighting context.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = Path(os.getenv("UFO_MODEL_PATH", ROOT / "artifacts" / "ufo_model.joblib"))
artifact = joblib.load(MODEL_PATH)
pipeline = artifact["pipeline"]
metrics = artifact["metrics"]


class SightingRequest(BaseModel):
    country: str = Field(default="United States", min_length=1, max_length=80)
    region: str = Field(default="California", min_length=1, max_length=120)
    season: str = Field(default="Autumn", min_length=1, max_length=30)
    year: int = Field(default=2010, ge=1900, le=2014)
    month: int = Field(default=10, ge=1, le=12)
    hour: int = Field(default=21, ge=0, le=23)
    latitude: float = Field(default=34.05, ge=-90, le=90)
    longitude: float = Field(default=-118.24, ge=-180, le=180)
    encounter_seconds: float = Field(default=300.0, ge=0, le=7 * 86400)


@app.get("/")
def root() -> dict:
    return {
        "ok": True,
        "service": "ufo-sightings-intelligence",
        "version": artifact["version"],
        "endpoints": ["/health", "/model", "/predict", "/docs"],
    }


@app.get("/health")
def health() -> dict:
    return {
        "status": "healthy",
        "service": "ufo-sightings-intelligence",
        "version": artifact["version"],
        "accuracy_top1": metrics["accuracy_top1"],
        "accuracy_top3": metrics["accuracy_top3"],
    }


@app.get("/model")
def model_card() -> dict:
    return metrics


@app.post("/predict")
def predict(payload: SightingRequest) -> dict:
    row = payload.model_dump()
    frame = pd.DataFrame([row], columns=FEATURE_COLUMNS)
    try:
        probabilities = pipeline.predict_proba(frame)[0]
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Prediction failed: {exc}") from exc
    classes = pipeline.named_steps["classifier"].classes_
    order = np.argsort(probabilities)[::-1]
    prediction = str(classes[order[0]])
    confidence = float(probabilities[order[0]])
    return {
        "ok": True,
        "predicted_shape": prediction,
        "confidence": round(confidence, 6),
        "top5": [
            {
                "shape": str(classes[index]),
                "probability": round(float(probabilities[index]), 6),
            }
            for index in order[:5]
        ],
        "warning": (
            "This is a modest-confidence association model, not evidence of what an object was."
            if confidence < 0.45
            else None
        ),
        "model_version": artifact["version"],
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "ufo_backend:app",
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8001")),
    )
