"""
Train ONE model configuration and register it as the @challenger.

Meant to be launched as an MLflow Project entry point:
  mlflow run . -e train --env-manager local -P model_type=random_forest -P n_estimators=300

It can also be run directly:
  python train.py --model-type elasticnet --alpha 0.05
"""
import argparse
import os
import tempfile

import joblib
import mlflow
import numpy as np
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
from wine_model import FEATURES, WineQualityModel


def build_pipeline(args):
    if args.model_type == "elasticnet":
        model = ElasticNet(alpha=args.alpha, l1_ratio=args.l1_ratio, random_state=config.RANDOM_STATE)
        params = {"alpha": args.alpha, "l1_ratio": args.l1_ratio}
    elif args.model_type == "random_forest":
        model = RandomForestRegressor(n_estimators=args.n_estimators, max_depth=args.max_depth,
                                      random_state=config.RANDOM_STATE, n_jobs=-1)
        params = {"n_estimators": args.n_estimators, "max_depth": args.max_depth}
    elif args.model_type == "gradient_boosting":
        model = GradientBoostingRegressor(n_estimators=args.n_estimators, max_depth=args.max_depth,
                                          learning_rate=args.learning_rate, random_state=config.RANDOM_STATE)
        params = {"n_estimators": args.n_estimators, "max_depth": args.max_depth,
                  "learning_rate": args.learning_rate}
    else:
        raise ValueError(f"Unknown model_type {args.model_type}")
    return Pipeline([("scaler", StandardScaler()), ("model", model)]), params


def regression_metrics(y_true, y_pred, prefix):
    return {
        f"{prefix}_rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        f"{prefix}_mae": float(mean_absolute_error(y_true, y_pred)),
        f"{prefix}_r2": float(r2_score(y_true, y_pred)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-type", default="random_forest",
                        choices=["elasticnet", "random_forest", "gradient_boosting"])
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--l1-ratio", type=float, default=0.5)
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--max-depth", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    args = parser.parse_args()

    mlflow.set_tracking_uri(config.tracking_uri())
    # When launched with `mlflow run`, MLflow Projects already created the run
    # (MLFLOW_RUN_ID is set) in the experiment chosen with --experiment-name.
    if "MLFLOW_RUN_ID" not in os.environ:
        mlflow.set_experiment(config.EXPERIMENT_NAME)

    train, test = config.load_splits()
    X_train, y_train = config.features(train), train[config.TARGET]
    X_test, y_test = config.features(test), test[config.TARGET]

    pipeline, params = build_pipeline(args)

    with mlflow.start_run() as run:
        mlflow.set_tags({"model_type": args.model_type, "stage": "training",
                         "mlflow.runName": f"train-{args.model_type}"})
        mlflow.log_params({"model_type": args.model_type, **params})
        mlflow.log_input(mlflow.data.from_pandas(train, targets=config.TARGET, name="wine-red-train"),
                         context="training")

        pipeline.fit(X_train, y_train)
        metrics = {**regression_metrics(y_train, pipeline.predict(X_train), "train"),
                   **regression_metrics(y_test, pipeline.predict(X_test), "test")}
        mlflow.log_metrics(metrics)

        # Package the pipeline inside the custom pyfunc model
        wrapper = WineQualityModel(pipeline)
        example = X_test[FEATURES].head(3)
        signature = infer_signature(example, wrapper.predict(None, example), params={"output": "score"})
        with tempfile.TemporaryDirectory() as tmp:
            pipeline_path = os.path.join(tmp, "pipeline.joblib")
            joblib.dump(pipeline, pipeline_path)
            mlflow.pyfunc.log_model(
                artifact_path="model",
                python_model=WineQualityModel(),
                artifacts={"sklearn_pipeline": pipeline_path},
                code_paths=["wine_model.py"],
                signature=signature,
                input_example=example,
            )

        # Register a new version and point the @challenger alias at it
        version = mlflow.register_model(f"runs:/{run.info.run_id}/model", config.MODEL_NAME)
        client = MlflowClient()
        client.set_model_version_tag(config.MODEL_NAME, version.version, "model_type", args.model_type)
        client.set_model_version_tag(config.MODEL_NAME, version.version, "validation_status", "pending")
        client.set_registered_model_alias(config.MODEL_NAME, "challenger", version.version)
        mlflow.set_tag("registered_version", version.version)

    print(f"\nTrained {args.model_type} {params}")
    print(f"  train_rmse={metrics['train_rmse']:.4f}  test_rmse={metrics['test_rmse']:.4f}  "
          f"test_r2={metrics['test_r2']:.4f}")
    print(f"Registered {config.MODEL_NAME} version {version.version} -> @challenger")
    print("Next: run the promotion check (mlflow run . -e promote --env-manager local)")


if __name__ == "__main__":
    main()
