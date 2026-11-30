"""
Train a Decision Tree on the Breast Cancer data and save:
  model/cancer_model.pkl   the trained model
  model/metadata.json      version, accuracy and training details, served by GET /v1/model/info

Run from the lab folder or from src/:
  python src/train.py
  python src/train.py --max-depth 1      # train a different version, then hot-reload it
"""
import argparse
import json
import os
from datetime import datetime, timezone

import joblib
import sklearn
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier

from data import CLASS_NAMES, FEATURE_NAMES, load_data, split_data

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL_DIR = os.path.join(LAB_DIR, "model")


def fit_model(X_train, y_train, max_depth=4):
    """Train a Decision Tree Classifier (depth 4 scored best of depths 1-5 on this split)."""
    dt_classifier = DecisionTreeClassifier(max_depth=max_depth, random_state=12)
    dt_classifier.fit(X_train, y_train)
    return dt_classifier


def train_and_save(model_dir=DEFAULT_MODEL_DIR, max_depth=4):
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    model = fit_model(X_train, y_train, max_depth=max_depth)
    accuracy = float(accuracy_score(y_test, model.predict(X_test)))

    trained_at = datetime.now(timezone.utc)
    metadata = {
        "model_type": "DecisionTreeClassifier",
        "dataset": "breast_cancer_wisconsin (10 mean features)",
        "version": trained_at.strftime("%Y%m%d-%H%M%S"),
        "trained_at": trained_at.isoformat(timespec="seconds"),
        "max_depth": max_depth,
        "test_accuracy": round(accuracy, 4),
        "features": FEATURE_NAMES,
        "classes": CLASS_NAMES,
        "sklearn_version": sklearn.__version__,
    }
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(model, os.path.join(model_dir, "cancer_model.pkl"))
    with open(os.path.join(model_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--model-dir", default=os.environ.get("MODEL_DIR", DEFAULT_MODEL_DIR))
    args = parser.parse_args()
    meta = train_and_save(args.model_dir, args.max_depth)
    print(f"Trained DecisionTree (max_depth={meta['max_depth']}), "
          f"test accuracy {meta['test_accuracy']:.4f}, version {meta['version']}")
    print(f"Saved to {args.model_dir}")
