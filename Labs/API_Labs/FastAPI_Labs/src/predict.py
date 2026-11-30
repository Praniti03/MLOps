"""
Model loading and prediction.

The original lab called joblib.load() inside predict_data(), so the model file
was read from disk on EVERY request. ModelService loads it once (at app startup)
and keeps it in memory; reload() swaps in a newly trained model without a restart.
"""
import json
import os
import threading

import joblib
import numpy as np

from data import CLASS_NAMES

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL_DIR = os.path.join(LAB_DIR, "model")


class ModelNotLoadedError(RuntimeError):
    pass


class ModelService:
    def __init__(self, model_dir=None):
        self.model_dir = model_dir or os.environ.get("MODEL_DIR", DEFAULT_MODEL_DIR)
        self.model = None
        self.metadata = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self):
        return self.model is not None

    def load(self):
        """Load model + metadata from disk. Raises FileNotFoundError if not trained yet."""
        model = joblib.load(os.path.join(self.model_dir, "cancer_model.pkl"))
        meta_path = os.path.join(self.model_dir, "metadata.json")
        metadata = {"version": "unknown"}
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                metadata = json.load(f)
        with self._lock:  # swap atomically so requests never see a half-loaded model
            self.model, self.metadata = model, metadata
        return metadata

    def try_load(self):
        try:
            self.load()
            return True
        except FileNotFoundError:
            return False

    def predict(self, rows, threshold=0.5):
        """
        rows: list of 10-value lists (FEATURE_NAMES order).
        threshold: report "malignant" when P(malignant) >= threshold.
        """
        if not self.is_loaded:
            raise ModelNotLoadedError("Model is not loaded. Run `python src/train.py`, then POST /v1/model/reload.")
        with self._lock:
            model, version = self.model, self.metadata.get("version", "unknown")
        X = np.asarray(rows, dtype=float)
        probabilities = model.predict_proba(X)
        results = []
        for probs in probabilities:
            p_malignant = float(probs[0])
            class_id = 0 if p_malignant >= threshold else 1
            results.append({
                "class_id": class_id,
                "diagnosis": CLASS_NAMES[class_id],
                "malignant_probability": round(p_malignant, 4),
                "confidence": round(float(probs[class_id]), 4),
                "probabilities": {name: round(float(p), 4) for name, p in zip(CLASS_NAMES, probs)},
            })
        return results, version


def predict_data(X):
    """Original lab function, kept for backward compatibility (loads from disk each call)."""
    service = ModelService()
    service.load()
    return np.array([r["class_id"] for r in service.predict(X)[0]])
