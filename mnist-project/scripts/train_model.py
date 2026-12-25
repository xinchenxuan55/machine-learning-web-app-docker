"""Train the improved MNIST MLP and save an auditable artifact."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import joblib
import numpy as np
from scipy.ndimage import rotate, shift
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, log_loss
from sklearn.neural_network import MLPClassifier

ROOT = Path(__file__).resolve().parents[1]


def load_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    array = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.uint8)
    if array.shape[1] != 785:
        raise ValueError(f"Expected 785 columns in {path}, found {array.shape[1]}")
    return array[:, 1:].astype(np.float32) / 255.0, array[:, 0].astype(np.int64)


def load_dataset(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load either the compact course CSV pair or the canonical MNIST npz."""
    if path.suffix.lower() == ".npz":
        source = np.load(path)
        return (
            source["x_train"].reshape(-1, 784).astype(np.float32) / 255.0,
            source["y_train"].astype(np.int64),
            source["x_test"].reshape(-1, 784).astype(np.float32) / 255.0,
            source["y_test"].astype(np.int64),
        )
    raise ValueError("Dataset must be the canonical mnist.npz file")


def augment_digits(
    images: np.ndarray,
    labels: np.ndarray,
    *,
    copies_per_sample: int = 2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Create small rotations and translations to mimic freehand variation."""
    rng = np.random.default_rng(seed)
    augmented_images = []
    augmented_labels = []
    for index in range(len(images)):
        image = images[index].reshape(28, 28)
        for _ in range(copies_per_sample):
            angle = float(rng.uniform(-12.0, 12.0))
            delta_y = float(rng.uniform(-1.6, 1.6))
            delta_x = float(rng.uniform(-1.6, 1.6))
            transformed = rotate(
                image,
                angle,
                reshape=False,
                order=1,
                mode="constant",
                cval=0.0,
                prefilter=False,
            )
            transformed = shift(
                transformed,
                (delta_y, delta_x),
                order=1,
                mode="constant",
                cval=0.0,
                prefilter=False,
            )
            augmented_images.append(np.clip(transformed, 0.0, 1.0).ravel())
            augmented_labels.append(labels[index])
    return np.asarray(augmented_images, dtype=np.float32), np.asarray(
        augmented_labels, dtype=np.int64
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data" / "mnist.npz")
    parser.add_argument("--artifact", type=Path, default=ROOT / "artifacts" / "model.joblib")
    parser.add_argument("--augment-samples", type=int, default=10_000)
    parser.add_argument("--hidden", default="384,192")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    started = time.perf_counter()
    print("[1/4] Loading canonical MNIST 60k/10k dataset...")
    X_train, y_train, X_test, y_test = load_dataset(args.dataset)
    print(f"      train={X_train.shape}, test={X_test.shape}")

    augment_count = min(max(args.augment_samples, 0), len(X_train))
    if augment_count:
        print(f"[2/4] Creating {augment_count * 2:,} geometry-augmented digits...")
        X_aug, y_aug = augment_digits(X_train[:augment_count], y_train[:augment_count])
        X_fit = np.vstack([X_train, X_aug])
        y_fit = np.concatenate([y_train, y_aug])
    else:
        print("[2/4] Augmentation disabled.")
        X_fit, y_fit = X_train, y_train

    hidden_layers = tuple(int(value) for value in args.hidden.split(",") if value)
    print(f"[3/4] Training MLP hidden={hidden_layers} on {len(X_fit):,} rows...")
    model = MLPClassifier(
        hidden_layer_sizes=hidden_layers,
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=192,
        learning_rate_init=1e-3,
        max_iter=args.epochs,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=5,
        random_state=args.seed,
        verbose=True,
    )
    model.fit(X_fit, y_fit)

    print("[4/4] Evaluating and saving artifact...")
    probabilities = model.predict_proba(X_test)
    predictions = model.predict(X_test)
    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0,
    )
    metrics = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_type": "MLPClassifier",
        "architecture": [784, *hidden_layers, 10],
        "training": {
            "original_rows": int(len(X_train)),
            "augmented_rows": int(augment_count * 2),
            "fit_rows": int(len(X_fit)),
            "augmentation": "random rotation +/-12 degrees and translation +/-1.6 px",
            "epochs_requested": args.epochs,
            "epochs_completed": int(model.n_iter_),
            "seed": args.seed,
        },
        "test": {
            "rows": int(len(X_test)),
            "accuracy": float(accuracy_score(y_test, predictions)),
            "macro_f1": float(report["macro avg"]["f1-score"]),
            "weighted_f1": float(report["weighted avg"]["f1-score"]),
            "log_loss": float(log_loss(y_test, probabilities, labels=list(range(10)))),
            "per_class_recall": {
                str(digit): float(report[str(digit)]["recall"])
                for digit in range(10)
            },
            "confusion_matrix": confusion_matrix(
                y_test, predictions, labels=list(range(10))
            ).tolist(),
        },
        "robustness": {},
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
    args.artifact.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": model,
            "version": "mnist-mlp-augmented-v1",
            "training": metrics["training"],
        },
        args.artifact,
        compress=3,
    )
    (args.artifact.parent / "metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )
    print(
        f"Done in {metrics['elapsed_seconds']}s | "
        f"test accuracy={metrics['test']['accuracy']:.4%} | "
        f"macro F1={metrics['test']['macro_f1']:.4f}"
    )


if __name__ == "__main__":
    main()
