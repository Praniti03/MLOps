"""
Champion / challenger promotion check.

  1. Loads the @challenger and (if it exists) the @champion from the Model Registry.
  2. Runs mlflow.evaluate on BOTH models with the same held-out test set,
     each in its own nested run under one "promotion-check" parent run.
  3. Promotes the challenger to @champion only if its RMSE is lower than the
     champion's by at least --min-improvement. Otherwise the champion is kept.
  4. Records the decision as tags and as the model version's description.

Run as an MLflow Project entry point:
  mlflow run . -e promote --env-manager local -P min_improvement=0.01
"""
import argparse
import os
from datetime import datetime, timezone

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

import config


def get_alias(client, alias):
    try:
        return client.get_model_version_by_alias(config.MODEL_NAME, alias)
    except MlflowException:
        return None


def evaluate_version(version, eval_df, label):
    """Evaluate one registered model version in a nested run; return its metrics."""
    uri = f"models:/{config.MODEL_NAME}/{version.version}"
    with mlflow.start_run(run_name=f"evaluate-{label}-v{version.version}", nested=True):
        mlflow.set_tags({"role": label, "model_version": version.version})
        result = mlflow.evaluate(
            model=uri,
            data=eval_df,
            targets=config.TARGET,
            model_type="regressor",
            evaluators="default",
            evaluator_config={"log_model_explainability": False},
        )
    return {
        "rmse": result.metrics["root_mean_squared_error"],
        "mae": result.metrics["mean_absolute_error"],
        "r2": result.metrics["r2_score"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-improvement", type=float, default=0.005,
                        help="Challenger RMSE must be at least this much lower than the champion's")
    args = parser.parse_args()

    mlflow.set_tracking_uri(config.tracking_uri())
    if "MLFLOW_RUN_ID" not in os.environ:
        mlflow.set_experiment(config.EXPERIMENT_NAME)
    client = MlflowClient()

    challenger = get_alias(client, "challenger")
    if challenger is None:
        raise SystemExit("No @challenger found. Train a model first.")
    champion = get_alias(client, "champion")

    _, test = config.load_splits()
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    with mlflow.start_run() as parent:
        mlflow.set_tags({"stage": "promotion", "mlflow.runName": "promotion-check",
                         "challenger_version": challenger.version,
                         "champion_version": champion.version if champion else "none"})
        mlflow.log_param("min_improvement", args.min_improvement)

        chal = evaluate_version(challenger, test, "challenger")
        mlflow.log_metrics({f"challenger_{k}": v for k, v in chal.items()})

        if champion is None:
            promote, reason = True, "no existing champion"
        elif champion.version == challenger.version:
            promote, reason = False, "challenger is already the champion"
        else:
            champ = evaluate_version(champion, test, "champion")
            mlflow.log_metrics({f"champion_{k}": v for k, v in champ.items()})
            improvement = champ["rmse"] - chal["rmse"]
            mlflow.log_metric("rmse_improvement", improvement)
            promote = improvement >= args.min_improvement
            reason = (f"RMSE {chal['rmse']:.4f} vs champion {champ['rmse']:.4f} "
                      f"(improvement {improvement:+.4f}, required {args.min_improvement})")

        decision = "promoted" if promote else "rejected"
        mlflow.set_tag("decision", decision)
        mlflow.set_tag("reason", reason)

        client.set_model_version_tag(config.MODEL_NAME, challenger.version, "validation_status", decision)
        client.update_model_version(
            config.MODEL_NAME, challenger.version,
            description=f"{decision.upper()} on {now}: {reason}. Promotion-check run {parent.info.run_id}.",
        )
        if promote:
            client.set_registered_model_alias(config.MODEL_NAME, "champion", challenger.version)

    print("\nPromotion check")
    print(f"  challenger: v{challenger.version}  rmse={chal['rmse']:.4f}  r2={chal['r2']:.4f}")
    if champion is not None and champion.version != challenger.version:
        print(f"  champion:   v{champion.version}  rmse={champ['rmse']:.4f}  r2={champ['r2']:.4f}")
    print(f"  decision:   {decision.upper()} ({reason})")
    final = get_alias(client, "champion")
    print(f"  @champion is now v{final.version}" if final else "  no @champion yet")


if __name__ == "__main__":
    main()
