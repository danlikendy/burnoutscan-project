from unittest.mock import Mock

import numpy as np
from fastapi.testclient import TestClient

from api import main

client = TestClient(main.app)
row = {'avg_sent': 0, 'median_sent': 0, 'max_sent': 0, 'std_sent': 0, 'active_days_x': 0, 'night_ratio': 0, 'weekend_ratio': 0, 'avg_msgs_per_day': 0, 'unique_recipients': 0}


def test_missing_model(monkeypatch):
    monkeypatch.delenv("BURNOUTSCAN_MODEL", raising=False)
    main.get_model.cache_clear()
    assert client.post("/predict", json=row).status_code == 503


def test_invalid_features():
    invalid = dict(row, night_ratio=1.1)
    assert client.post("/predict", json=invalid).status_code == 422


def test_positive_column(monkeypatch):
    model = Mock(classes_=[1, 0])
    model.predict_proba.return_value = np.array([[0.8, 0.2]])
    model.predict.return_value = [1]
    monkeypatch.setattr(main, "get_model", lambda: model)
    result = client.post("/predict", json=row).json()
    assert result["probability"] == 0.8

    assert client.post("/bulk_predict", json=[row]).json() == [result]


def test_batch_bounds():
    for batch in ([], [row] * 1001):
        assert client.post("/bulk_predict", json=batch).status_code == 422
