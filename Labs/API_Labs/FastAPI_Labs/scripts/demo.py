"""
Call every endpoint of the RUNNING server and print the results.

  python scripts/demo.py                       # server at http://127.0.0.1:8000
  python scripts/demo.py --api-key secret123   # if the server was started with API_KEY set
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from schemas import EXAMPLE_BENIGN, EXAMPLE_MALIGNANT  # noqa: E402

# Dataset row 31: truly malignant, P(malignant) = 0.8333 with the depth-4 tree
BORDERLINE = {
    "mean_radius": 11.84, "mean_texture": 18.7, "mean_perimeter": 77.93, "mean_area": 440.6,
    "mean_smoothness": 0.1109, "mean_compactness": 0.1516, "mean_concavity": 0.1218,
    "mean_concave_points": 0.05182, "mean_symmetry": 0.2301, "mean_fractal_dimension": 0.07799,
}


def call(base, method, path, body=None, api_key=None):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["X-API-Key"] = api_key
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req) as resp:
            status, payload, hdrs = resp.status, json.loads(resp.read()), resp.headers
    except urllib.error.HTTPError as e:
        status, payload, hdrs = e.code, json.loads(e.read()), e.headers
    print(f"\n{method} {path} -> {status}   (X-Request-ID={hdrs.get('X-Request-ID')}, "
          f"X-Process-Time-ms={hdrs.get('X-Process-Time-ms')})")
    print(json.dumps(payload, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    parser.add_argument("--api-key")
    a = parser.parse_args()
    call(a.base, "GET", "/ready")
    call(a.base, "POST", "/v1/predict", EXAMPLE_MALIGNANT, a.api_key)
    call(a.base, "POST", "/v1/predict/batch", {"instances": [EXAMPLE_MALIGNANT, EXAMPLE_BENIGN]}, a.api_key)
    call(a.base, "POST", "/v1/predict", BORDERLINE, a.api_key)
    call(a.base, "POST", "/v1/predict?threshold=0.9", BORDERLINE, a.api_key)
    call(a.base, "POST", "/v1/predict", {**EXAMPLE_MALIGNANT, "mean_radius": -5}, a.api_key)
    call(a.base, "GET", "/v1/model/info", None, a.api_key)
    call(a.base, "POST", "/predict", EXAMPLE_MALIGNANT)


if __name__ == "__main__":
    main()
