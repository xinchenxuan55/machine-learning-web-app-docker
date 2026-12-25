"""Train and evaluate the UFO shape classifier."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, top_k_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ufo_app.preprocessing import (
    CATEGORICAL_COLUMNS,
    FEATURE_COLUMNS,
    NUMERIC_COLUMNS,
    TARGET_COLUMN,
    clean_sightings,
)


def main() -> None:
    started = time.perf_counter()
    raw_path = ROOT / "data" / "raw" / "ufo-sightings.csv"
    print("[1/4] Cleaning 80k public UFO sightings...")
    frame, audit = clean_sightings(raw_path)
    processed = ROOT / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    frame.to_csv(processed / "ufo_clean.csv", index=False)

    X = frame[FEATURE_COLUMNS]
    y = frame[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
    print(f"      rows={len(frame):,}, train={len(X_train):,}, test={len(X_test):,}")
    print(f"[2/4] Building preprocessing for {len(y.unique())} shape classes...")
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    max_categories=24,
                    sparse_output=False,
                ),
            ),
        ]
    )
    numeric = Pipeline([("impute", SimpleImputer(strategy="median"))])
    preprocess = ColumnTransformer(
        [
            ("categorical", categorical, CATEGORICAL_COLUMNS),
            ("numeric", numeric, NUMERIC_COLUMNS),
        ],
        remainder="drop",
        sparse_threshold=0,
    )
    classifier = HistGradientBoostingClassifier(
        max_iter=140,
        learning_rate=0.075,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=8,
        random_state=42,
    )
    pipeline = Pipeline([("preprocess", preprocess), ("classifier", classifier)])
    print("[3/4] Training gradient-boosted tree model...")
    pipeline.fit(X_train, y_train)

    print("[4/4] Evaluating and saving artifacts...")
    probabilities = pipeline.predict_proba(X_test)
    classes = pipeline.named_steps["classifier"].classes_
    predictions = classes[np.argmax(probabilities, axis=1)]
    labels = list(classes)
    report = classification_report(y_test, predictions, output_dict=True, zero_division=0)
    metrics = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_type": "HistGradientBoostingClassifier",
        "target": "UFO shape",
        "audit": audit,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "features": FEATURE_COLUMNS,
        "classes": labels,
        "accuracy_top1": float(accuracy_score(y_test, predictions)),
        "accuracy_top3": float(
            top_k_accuracy_score(
                y_test,
                probabilities,
                k=3,
                labels=labels,
            )
        ),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "majority_baseline": float(y_test.value_counts(normalize=True).iloc[0]),
        "class_counts": frame["shape"].value_counts().to_dict(),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
    artifacts = ROOT / "artifacts"
    artifacts.mkdir(exist_ok=True)
    joblib.dump(
        {
            "pipeline": pipeline,
            "version": "ufo-hgb-v1",
            "metrics": metrics,
        },
        artifacts / "ufo_model.joblib",
        compress=3,
    )
    (artifacts / "metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )
    print(
        f"Done in {metrics['elapsed_seconds']}s | top-1={metrics['accuracy_top1']:.2%} | "
        f"top-3={metrics['accuracy_top3']:.2%} | majority baseline={metrics['majority_baseline']:.2%}"
    )


if __name__ == "__main__":
    main()
