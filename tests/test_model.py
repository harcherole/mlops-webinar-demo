import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.datasets import load_diabetes


def test_artifacts_exist():
    assert Path("artifacts/model.joblib").exists(), "Le modèle est manquant."
    assert Path("artifacts/metrics.json").exists(), "Les métriques sont manquantes."


def test_model_prediction_shape_and_validity():
    model = joblib.load("artifacts/model.joblib")
    X = load_diabetes(as_frame=True).data.head(5)
    preds = model.predict(X)
    assert preds.shape == (5,)
    assert not np.isnan(preds).any()


def test_minimum_r2_threshold():
    metrics = json.loads(Path("artifacts/metrics.json").read_text(encoding="utf-8"))
    assert metrics["r2"] > 0.30, f"Performance insuffisante : R2={metrics['r2']}"
    