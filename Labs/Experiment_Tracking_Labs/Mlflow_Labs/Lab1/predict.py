"""
Use the current @champion.

  python predict.py                                   # load from the registry
  python predict.py --output class                    # rounded quality class instead of a score
  python predict.py --url http://127.0.0.1:5001/invocations   # call the REST server instead
"""
import argparse
import json
import urllib.request

import mlflow
import pandas as pd

import config
from wine_model import FEATURES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", choices=["score", "class"], default="score")
    parser.add_argument("--url", help="REST endpoint from `mlflow models serve`")
    parser.add_argument("--rows", type=int, default=5)
    args = parser.parse_args()

    _, test = config.load_splits()
    sample = test.head(args.rows)
    X = sample[FEATURES]

    if args.url:
        body = {"dataframe_split": X.to_dict(orient="split"), "params": {"output": args.output}}
        body["dataframe_split"].pop("index", None)
        req = urllib.request.Request(args.url, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req) as resp:
            preds = json.loads(resp.read())["predictions"]
        # The server returns named outputs as [{"quality_score": 5.31}, ...]; keep just the values
        preds = [next(iter(p.values())) if isinstance(p, dict) else p for p in preds]
        source = args.url
    else:
        mlflow.set_tracking_uri(config.tracking_uri())
        uri = f"models:/{config.MODEL_NAME}@champion"
        model = mlflow.pyfunc.load_model(uri)
        preds = list(model.predict(X, params={"output": args.output}))
        source = uri

    out = pd.DataFrame({"actual_quality": sample[config.TARGET].values,
                        f"predicted_{args.output}": preds})
    print(f"Predictions from {source}:")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
