import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.datasets import fetch_california_housing


def test_artifacts_exist():
    assert Path("artifacts/model.joblib").exists()
    assert Path("artifacts/metrics.json").exists()


def test_predictions_shape_and_values():
    model = joblib.load("artifacts/model.joblib")
    X = fetch_california_housing(as_frame=True).data.head(10)
    preds = model.predict(X)
    assert preds.shape == (10,)
    assert not np.isnan(preds).any()


def test_minimum_r2_threshold():
    metrics = json.loads(Path("artifacts/metrics.json").read_text(encoding="utf-8"))
    assert metrics["r2"] >= 0.75, f"R2 trop faible : {metrics['r2']}"
