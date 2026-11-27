"""Shared settings and data loading for the modified MLflow lab."""
import os

import pandas as pd
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "data", "winequality-red.csv")

# The scripts log to an MLflow TRACKING SERVER (started with `mlflow server`).
# Override with the MLFLOW_TRACKING_URI environment variable if needed.
DEFAULT_TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "wine-quality-server"
MODEL_NAME = "WineQualityPyfunc"
TARGET = "quality"
RANDOM_STATE = 42


def tracking_uri():
    return os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)


def load_splits():
    """Same 80/20 split every time (fixed seed), so every model is judged on the same test rows."""
    data = pd.read_csv(DATA_PATH)
    train, test = train_test_split(data, test_size=0.2, random_state=RANDOM_STATE)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def features(df):
    return df.drop(columns=[TARGET])
