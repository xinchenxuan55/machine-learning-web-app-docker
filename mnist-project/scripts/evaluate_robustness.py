"""Compare naive canvas downscaling with MNIST-aware normalization."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import joblib
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.mnist_app.preprocessing import preprocess_canvas


def make_pseudo_canvas(
    image: np.ndarray,
    rng: np.random.Generator,
    *,
    canvas_size: int = 320,
) -> np.ndarray:
    """Simulate a freely positioned, scaled, rotated stroke on a large canvas."""
    source = Image.fromarray(np.clip(image * 255, 0, 255).astype(np.uint8), mode="L")
    target_size = int(rng.integers(115, 235))
    enlarged = source.resize((target_size, target_size), resample=Image.Resampling.BILINEAR)
    angle = float(rng.uniform(-14.0, 14.0))
    enlarged = enlarged.rotate(
        angle,
        resample=Image.Resampling.BICUBIC,
        expand=True,
        fillcolor=0,
    )
    canvas = Image.new("L", (canvas_size, canvas_size), 0)
    center_x = canvas_size / 2 + float(rng.uniform(-35, 35))
    center_y = canvas_size / 2 + float(rng.uniform(-35, 35))
    left = int(round(center_x - enlarged.width / 2))
    top = int(round(center_y - enlarged.height / 2))
    canvas.paste(enlarged, (left, top))
    return np.asarray(canvas, dtype=np.float32) / 255.0


def naive_downscale(canvas: np.ndarray) -> np.ndarray:
    image = Image.fromarray(np.clip(canvas * 255, 0, 255).astype(np.uint8), mode="L")
    resized = image.resize((28, 28), resample=Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32).ravel() / 255.0


def main() -> None:
    started = time.perf_counter()
    artifacts = ROOT / "artifacts"
    artifact = joblib.load(artifacts / "model.joblib")
    model = artifact["pipeline"]
    test = np.loadtxt(ROOT / "data" / "mnist_test.csv", delimiter=",", skiprows=1, dtype=np.uint8)
    y = test[:, 0]
    images = test[:, 1:].astype(np.float32) / 255.0

    rng = np.random.default_rng(2026)
    # Five copies per test digit gives a stable estimate across drawing geometry.
    naive_predictions = []
    improved_predictions = []
    naive_confidences = []
    improved_confidences = []
    truth = []
    for _ in range(5):
        for index in range(len(images)):
            canvas = make_pseudo_canvas(images[index].reshape(28, 28), rng)
            naive = naive_downscale(canvas).reshape(1, -1)
            normalized = preprocess_canvas(canvas).image.reshape(1, -1)
            naive_prob = model.predict_proba(naive)[0]
            improved_prob = model.predict_proba(normalized)[0]
            naive_predictions.append(int(np.argmax(naive_prob)))
            improved_predictions.append(int(np.argmax(improved_prob)))
            naive_confidences.append(float(np.max(naive_prob)))
            improved_confidences.append(float(np.max(improved_prob)))
            truth.append(int(y[index]))

    truth_array = np.asarray(truth)
    naive_predictions = np.asarray(naive_predictions)
    improved_predictions = np.asarray(improved_predictions)
    naive_accuracy = float(np.mean(naive_predictions == truth_array))
    improved_accuracy = float(np.mean(improved_predictions == truth_array))
    result = {
        "simulated_drawings": int(len(truth)),
        "copies_per_test_digit": 5,
        "simulation": {
            "canvas_px": 320,
            "digit_side_px": "random uniform 115-235",
            "rotation_degrees": "-14 to +14",
            "center_jitter_px": "-35 to +35",
            "seed": 2026,
        },
        "naive_resize_accuracy": naive_accuracy,
        "normalized_pipeline_accuracy": improved_accuracy,
        "absolute_improvement_points": (improved_accuracy - naive_accuracy) * 100,
        "relative_error_reduction_pct": (
            (1 - (1 - improved_accuracy) / (1 - naive_accuracy)) * 100
            if naive_accuracy < 1
            else 0.0
        ),
        "naive_mean_confidence": float(np.mean(naive_confidences)),
        "normalized_mean_confidence": float(np.mean(improved_confidences)),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
    metrics_path = artifacts / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["robustness"] = result
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
