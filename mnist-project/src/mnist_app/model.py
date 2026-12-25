"""Model loading and prediction service."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from .preprocessing import PreprocessedDigit, preprocess_canvas

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = ROOT / "artifacts" / "model.joblib"
DEFAULT_METRICS_PATH = ROOT / "artifacts" / "metrics.json"


class DigitPredictor:
    """Load the trained MLP and expose calibrated, auditable predictions."""

    def __init__(self, model_path: str | Path | None = None):
        path = Path(model_path or os.getenv("MNIST_MODEL_PATH", DEFAULT_MODEL_PATH))
        if not path.is_file():
            raise FileNotFoundError(f"Model artifact not found: {path}")
        self.model_path = path
        artifact = joblib.load(path)
        self.model = artifact["pipeline"]
        self.version = artifact.get("version", "unknown")
        self.training = artifact.get("training", {})
        metrics_path = path.with_name("metrics.json")
        self.metrics: dict[str, Any] = (
            json.loads(metrics_path.read_text(encoding="utf-8"))
            if metrics_path.exists()
            else {}
        )

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "model_path": str(self.model_path),
            "training": self.training,
            "test_accuracy": self.metrics.get("test", {}).get("accuracy"),
            "robustness": self.metrics.get("robustness", {}),
        }

    def predict_digit(self, digit: PreprocessedDigit) -> dict[str, Any]:
        if digit.blank:
            return {
                "ok": False,
                "error": "blank_canvas",
                "message": "Draw a digit before asking for a prediction.",
                "prediction": None,
                "confidence": None,
                "probabilities": [0.0] * 10,
                "top3": [],
                "warnings": ["The canvas contains no visible ink."],
            }

        features = digit.image.reshape(1, -1)
        probabilities = self.model.predict_proba(features)[0].astype(float)
        ordered = np.argsort(probabilities)[::-1]
        prediction = int(ordered[0])
        confidence = float(probabilities[prediction])
        runner_up = float(probabilities[ordered[1]])
        margin = confidence - runner_up
        warnings: list[str] = []
        if confidence < 0.65:
            warnings.append("Low confidence: redraw with one complete digit near the canvas center.")
        elif margin < 0.20:
            warnings.append("The top two candidates are close; inspect the probability distribution.")

        return {
            "ok": True,
            "prediction": prediction,
            "confidence": round(confidence, 6),
            "margin": round(margin, 6),
            "probabilities": [round(float(value), 6) for value in probabilities],
            "top3": [
                {
                    "digit": int(index),
                    "probability": round(float(probabilities[index]), 6),
                }
                for index in ordered[:3]
            ],
            "warnings": warnings,
            "preprocessing": {
                "blank": digit.blank,
                "foreground_pixels": digit.foreground_pixels,
                "source_bbox": digit.source_bbox,
                "resized_shape": digit.resized_shape,
                "shift": digit.shift,
                "normalized_preview": np.round(digit.image, 4).ravel().tolist(),
            },
            "model_version": self.version,
        }

    def predict_image(self, image: Any) -> dict[str, Any]:
        return self.predict_digit(preprocess_canvas(image))

    def predict_normalized(self, values: list[float]) -> dict[str, Any]:
        if len(values) != 784:
            raise ValueError("image must contain exactly 784 pixel values")
        array = np.asarray(values, dtype=np.float32).reshape(28, 28)
        if not np.isfinite(array).all():
            raise ValueError("image contains non-finite values")
        if array.min() < 0 or array.max() > 1:
            raise ValueError("normalized pixels must be between 0 and 1")
        digit = PreprocessedDigit(
            image=array,
            blank=bool(float(array.max()) <= 0.01),
            foreground_pixels=int((array > 0.1).sum()),
            source_bbox=(0, 0, 28, 28),
            resized_shape=(28, 28),
            shift=(0, 0),
        )
        return self.predict_digit(digit)
