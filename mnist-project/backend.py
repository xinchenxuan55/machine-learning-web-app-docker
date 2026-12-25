"""FastAPI backend for the improved MNIST recognizer."""

from __future__ import annotations

from io import BytesIO
import os
from pathlib import Path
import sys

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field, field_validator

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.mnist_app.model import DigitPredictor

app = FastAPI(
    title="MNIST Canvas Recognition API",
    version="1.0.0",
    description=(
        "Serves the improved MLP recognizer. Uploaded canvases are cropped, "
        "aspect-preserving resized to 20 px, centered by mass, and normalized."
    ),
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

predictor = DigitPredictor()


class NormalizedImage(BaseModel):
    image: list[float] = Field(
        ...,
        description="784 normalized pixels in row-major 28x28 order",
    )

    @field_validator("image")
    @classmethod
    def validate_length(cls, value: list[float]) -> list[float]:
        if len(value) != 784:
            raise ValueError("image must contain exactly 784 values")
        return value


@app.get("/")
def root() -> dict:
    return {
        "ok": True,
        "service": "mnist-canvas-recognition",
        "version": predictor.version,
        "endpoints": ["/health", "/predict", "/predict/normalized", "/docs"],
    }


@app.get("/health")
def health() -> dict:
    return {
        "status": "healthy",
        "service": "mnist-canvas-recognition",
        **predictor.metadata,
    }


@app.post("/predict")
async def predict(img: UploadFile = File(...)) -> dict:
    """Predict from a browser-canvas PNG or another common image format."""
    contents = await img.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded image is empty")
    if len(contents) > 5 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image exceeds the 5 MB limit")
    try:
        image = Image.open(BytesIO(contents))
        image.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="File is not a valid image") from exc
    try:
        return predictor.predict_image(image)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/predict/normalized")
def predict_normalized(payload: NormalizedImage) -> dict:
    """Predict from a pre-normalized 28x28 tensor for integration and tests."""
    try:
        return predictor.predict_normalized(payload.image)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "backend:app",
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8000")),
        reload=False,
    )
