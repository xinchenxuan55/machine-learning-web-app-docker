"""Cleaning shared by model training and the local frontend."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "country",
    "region",
    "season",
    "year",
    "month",
    "hour",
    "latitude",
    "longitude",
    "encounter_seconds",
]
CATEGORICAL_COLUMNS = ["country", "region", "season"]
NUMERIC_COLUMNS = ["year", "month", "hour", "latitude", "longitude", "encounter_seconds"]
TARGET_COLUMN = "shape"


def clean_sightings(source: str | Path | pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Return selected, normalized columns and a compact cleaning audit."""
    if isinstance(source, pd.DataFrame):
        raw = source.copy()
    else:
        raw = pd.read_csv(
            source,
            usecols=[
                "Date_time",
                "Year",
                "Month",
                "Hour",
                "Season",
                "Country",
                "Region",
                "latitude",
                "longitude",
                "UFO_shape",
                "length_of_encounter_seconds",
            ],
            low_memory=False,
        )
    raw_rows = len(raw)
    frame = pd.DataFrame(
        {
            "observed_at": pd.to_datetime(raw["Date_time"], errors="coerce"),
            "year": pd.to_numeric(raw["Year"], errors="coerce"),
            "month": pd.to_numeric(raw["Month"], errors="coerce"),
            "hour": pd.to_numeric(raw["Hour"], errors="coerce"),
            "season": raw["Season"].fillna("Unknown").astype(str).str.strip().str.title(),
            "country": raw["Country"].fillna("Unknown").astype(str).str.strip(),
            "region": raw["Region"].fillna("Unknown").astype(str).str.strip(),
            "latitude": pd.to_numeric(raw["latitude"], errors="coerce"),
            "longitude": pd.to_numeric(raw["longitude"], errors="coerce"),
            "shape": raw["UFO_shape"].fillna("Unknown").astype(str).str.strip().str.title(),
            "encounter_seconds": pd.to_numeric(
                raw["length_of_encounter_seconds"], errors="coerce"
            ),
        }
    )
    valid_year = frame["year"].between(1900, 2014)
    valid_hour = frame["hour"].isna() | frame["hour"].between(0, 23)
    valid_month = frame["month"].isna() | frame["month"].between(1, 12)
    frame = frame.loc[valid_year & valid_hour & valid_month].copy()

    # Extreme encounter entries are data-entry artefacts. Clip at seven days
    # rather than letting one value dominate a tree split; retain missingness.
    frame["encounter_seconds"] = frame["encounter_seconds"].clip(lower=0, upper=7 * 86400)
    for column in NUMERIC_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    for column in CATEGORICAL_COLUMNS + [TARGET_COLUMN]:
        frame[column] = frame[column].replace({"": "Unknown"}).fillna("Unknown")
    # Extremely rare labels cannot support stratified evaluation or reliable
    # predictions. Group shapes with fewer than 30 sightings into Other.
    shape_counts = frame[TARGET_COLUMN].value_counts()
    rare_shapes = sorted(shape_counts[shape_counts < 30].index.tolist())
    frame.loc[frame[TARGET_COLUMN].isin(rare_shapes), TARGET_COLUMN] = "Other"
    frame = frame.drop(columns=["observed_at"])
    audit = {
        "raw_rows": int(raw_rows),
        "valid_year_rows": int(len(frame)),
        "dropped_year_rows": int(raw_rows - len(frame)),
        "missing_hour_rows": int(frame["hour"].isna().sum()),
        "missing_region_rows": int(frame["region"].eq("Unknown").sum()),
        "unique_shapes": int(frame["shape"].nunique()),
        "rare_shape_labels_merged_to_other": rare_shapes,
        "unique_countries": int(frame["country"].nunique()),
        "year_min": int(frame["year"].min()),
        "year_max": int(frame["year"].max()),
    }
    return frame.reset_index(drop=True), audit
