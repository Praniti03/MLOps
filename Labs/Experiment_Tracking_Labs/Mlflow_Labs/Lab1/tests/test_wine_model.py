"""Tests for the custom pyfunc model and data split (no tracking server needed)."""
import os
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import config  # noqa: E402
from wine_model import FEATURES, WineQualityModel  # noqa: E402


@pytest.fixture(scope="module")
def model_and_data():
    train, test = config.load_splits()
    pipe = Pipeline([("scaler", StandardScaler()),
                     ("model", RandomForestRegressor(n_estimators=20, random_state=0))])
    pipe.fit(train[FEATURES], train[config.TARGET])
    return WineQualityModel(pipe), test


def test_split_is_reproducible():
    a, _ = config.load_splits()
    b, _ = config.load_splits()
    assert a.equals(b)
    assert len(a) + len(config.load_splits()[1]) == 1599


def test_score_output_is_clipped(model_and_data):
    model, test = model_and_data
    scores = model.predict(None, test[FEATURES])
    assert scores.name == "quality_score"
    assert scores.between(3, 9).all()


def test_class_output_is_integer(model_and_data):
    model, test = model_and_data
    classes = model.predict(None, test[FEATURES], params={"output": "class"})
    assert classes.dtype.kind == "i"
    assert set(classes.unique()) <= set(range(3, 10))


def test_extreme_input_is_clipped():
    class Wild:
        def predict(self, X):
            return np.array([-5.0, 42.0])
    out = WineQualityModel(Wild()).predict(None, pd.DataFrame([[0.0] * 11] * 2, columns=FEATURES))
    assert list(out) == [3.0, 9.0]


def test_missing_column_raises(model_and_data):
    model, test = model_and_data
    with pytest.raises(ValueError, match="Missing feature columns"):
        model.predict(None, test[FEATURES].drop(columns=["alcohol"]))


def test_bad_output_param_raises(model_and_data):
    model, test = model_and_data
    with pytest.raises(ValueError, match="score' or 'class"):
        model.predict(None, test[FEATURES], params={"output": "banana"})
