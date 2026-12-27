import os
from functools import lru_cache

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI()


@lru_cache(maxsize=1)
def get_model():
    path = os.getenv("BURNOUTSCAN_MODEL")
    if not path:
        raise HTTPException(503, "No trusted model configured")
    try:
        model = joblib.load(path)
    except (OSError, ValueError, ImportError, EOFError) as exc:
        raise HTTPException(503, "Model unavailable") from exc
    if set(model.classes_) != {0, 1}:
        raise HTTPException(503, "Expected binary labels 0 and 1")
    return model


FEATURES = [
    "avg_sent", "median_sent", "max_sent", "std_sent",
    "active_days_x", "night_ratio", "weekend_ratio",
    "avg_msgs_per_day", "unique_recipients"
]

class InputFeatures(BaseModel):
    avg_sent: float = Field(ge=0, allow_inf_nan=False)
    median_sent: float = Field(ge=0, allow_inf_nan=False)
    max_sent: float = Field(ge=0, allow_inf_nan=False)
    std_sent: float = Field(ge=0, allow_inf_nan=False)
    active_days_x: int = Field(ge=0)
    night_ratio: float = Field(ge=0, le=1, allow_inf_nan=False)
    weekend_ratio: float = Field(ge=0, le=1, allow_inf_nan=False)
    avg_msgs_per_day: float = Field(ge=0, allow_inf_nan=False)
    unique_recipients: int = Field(ge=0)


def score(rows):
    model = get_model()
    features = np.array([[getattr(row, key) for key in FEATURES] for row in rows])
    positive = list(model.classes_).index(1)
    return [
        {"prediction": "риск" if p > 0.5 else "норма", "probability": round(float(p), 3)}
        for p in model.predict_proba(features)[:, positive]
    ]


@app.post("/predict")
def predict_risk(data: InputFeatures):
    return score([data])[0]


@app.post("/bulk_predict")
def bulk_predict(data: list[InputFeatures]):
    if not 1 <= len(data) <= 1000:
        raise HTTPException(422, "Expected 1 to 1000 records")
    return score(data)
