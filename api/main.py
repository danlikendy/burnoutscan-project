import os
from functools import lru_cache

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

app = FastAPI(title="BurnoutScan synthetic integration checks")


@lru_cache(maxsize=1)
def get_model():
    path = os.getenv("BURNOUTSCAN_MODEL")
    if not path:
        raise HTTPException(503, "No trusted model configured")
    try:
        model = joblib.load(path)
    except (OSError, ValueError, ImportError, EOFError) as exc:
        raise HTTPException(503, "Model unavailable") from exc
    if list(getattr(model, "classes_", [])) not in ([0, 1], [1, 0]):
        raise HTTPException(503, "Expected binary labels 0 and 1")
    if list(getattr(model, "feature_names_in_", FEATURES)) != FEATURES:
        raise HTTPException(503, "Model feature order mismatch")
    if getattr(model, "n_features_in_", len(FEATURES)) != len(FEATURES):
        raise HTTPException(503, "Model feature count mismatch")
    return model


FEATURES = [
    "avg_sent",
    "median_sent",
    "max_sent",
    "std_sent",
    "active_days_x",
    "night_ratio",
    "weekend_ratio",
    "avg_msgs_per_day",
    "unique_recipients",
]


class InputFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    avg_sent: float = Field(ge=0, allow_inf_nan=False)
    median_sent: float = Field(ge=0, allow_inf_nan=False)
    max_sent: float = Field(ge=0, allow_inf_nan=False)
    std_sent: float = Field(ge=0, allow_inf_nan=False)
    active_days_x: int = Field(ge=0, le=2147483647)
    night_ratio: float = Field(ge=0, le=1, allow_inf_nan=False)
    weekend_ratio: float = Field(ge=0, le=1, allow_inf_nan=False)
    avg_msgs_per_day: float = Field(ge=0, allow_inf_nan=False)
    unique_recipients: int = Field(ge=0, le=2147483647)


def score(rows):
    model = get_model()
    features = np.array([[getattr(row, key) for key in FEATURES] for row in rows])
    positive = list(model.classes_).index(1)
    try:
        scores = np.asarray(model.predict_proba(features), dtype=float)
    except (ValueError, TypeError, AttributeError, OverflowError) as exc:
        raise HTTPException(503, "Incompatible model") from exc
    if (
        scores.shape != (len(rows), 2)
        or not np.isfinite(scores).all()
        or (scores < 0).any()
        or (scores > 1).any()
        or not np.allclose(scores.sum(axis=1), 1)
    ):
        raise HTTPException(503, "Invalid score matrix")
    return [
        {"prediction": int(p > 0.5), "probability": float(p)}
        for p in scores[:, positive]
    ]


@app.post("/predict")
def predict_risk(data: InputFeatures):
    return score([data])[0]


@app.post("/bulk_predict")
def bulk_predict(data: list[InputFeatures]):
    if not 1 <= len(data) <= 1000:
        raise HTTPException(422, "Expected 1 to 1000 records")
    return score(data)
