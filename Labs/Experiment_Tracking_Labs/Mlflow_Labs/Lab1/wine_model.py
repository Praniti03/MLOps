"""
Custom MLflow pyfunc model.

Wraps a scikit-learn pipeline and adds what a plain sklearn model does not do:
  * checks that all 11 feature columns are present (clear error otherwise)
  * clips predictions to the valid quality range 3-9
  * an INFERENCE PARAMETER `output`:
        "score" (default) -> continuous quality score, e.g. 5.62
        "class"           -> rounded quality class, e.g. 6
The sklearn pipeline is stored as a separate MLflow artifact and loaded in load_context.
"""
import joblib
import numpy as np
import pandas as pd
import mlflow.pyfunc

FEATURES = [
    "fixed acidity", "volatile acidity", "citric acid", "residual sugar", "chlorides",
    "free sulfur dioxide", "total sulfur dioxide", "density", "pH", "sulphates", "alcohol",
]
MIN_QUALITY, MAX_QUALITY = 3, 9


class WineQualityModel(mlflow.pyfunc.PythonModel):
    def __init__(self, pipeline=None):
        # `pipeline` is only used in tests. When MLflow loads the model,
        # load_context reads the pipeline from the logged artifact instead.
        self.pipeline = pipeline

    def load_context(self, context):
        self.pipeline = joblib.load(context.artifacts["sklearn_pipeline"])

    def predict(self, context, model_input, params=None):
        params = params or {}
        if not isinstance(model_input, pd.DataFrame):
            model_input = pd.DataFrame(model_input, columns=FEATURES)
        missing = [c for c in FEATURES if c not in model_input.columns]
        if missing:
            raise ValueError(f"Missing feature columns: {missing}")

        scores = np.clip(self.pipeline.predict(model_input[FEATURES].astype(float)),
                         MIN_QUALITY, MAX_QUALITY)
        output = params.get("output", "score")
        if output == "class":
            return pd.Series(np.rint(scores).astype(int), name="quality_class")
        if output == "score":
            return pd.Series(np.round(scores, 4), name="quality_score")
        raise ValueError("params.output must be 'score' or 'class'")
