# FastAPI Lab (Modified): A Production-Style Tumour Classification API

The original lab trains a Decision Tree on the **Iris** dataset and serves it with FastAPI: `GET /` returns `{"status": "healthy"}` and `POST /predict` returns a class number such as `{"response": 0}`.

This version serves a Decision Tree trained on the **Breast Cancer Wisconsin (Diagnostic)** dataset (built into scikit-learn), and changes **the API layer itself**: how the model is loaded, how requests are validated, which endpoints exist, how errors and security are handled, and how the API is tested.

> For learning only. The model and API are a demo and are not medical advice.

---

## 1. What I changed

### Problems in the original API

| Original behaviour | Why it matters |
|---|---|
| `predict_data()` calls `joblib.load()` **on every request** | Every prediction re-reads the model file from disk: slow, and a half-written file during retraining would break requests. |
| The request model accepts **any float** | Negative or absurd measurements return a prediction instead of an error. |
| Response is only `{"response": 0}` | Callers must know what 0 means, and get no probability. |
| One prediction per request, no model info, no readiness check | Typical serving needs (batching, "which model is live?", "is the service ready?") are missing. |
| A failure in `predict` becomes a generic **500** | Callers can't tell bad input from a missing model. |
| README says `uvicorn app:main --reload` | Backwards. The correct command is `uvicorn main:app --reload`. |

### API changes (the core of the lab)

| # | FastAPI feature | What it does | File |
|---|---|---|---|
| 1 | **Lifespan handler** | Loads the model **once when the server starts** and keeps it in memory (`app.state`). If no model exists yet, the server still starts and reports that it is not ready. | `main.py`, `predict.py` |
| 2 | **Liveness and readiness** | `GET /health` (process is up) and `GET /ready` (**503** until a model is loaded, then **200** with the model version). The original `GET /` is unchanged. | `main.py` |
| 3 | **Pydantic `Field` constraints and examples** | All 10 measurements are required and range-checked (for example `0 < mean_radius <= 50`). Bad values get a **422** that names the field. A real tumour sample is pre-filled in `/docs`. | `schemas.py` |
| 4 | **Validated query parameter** | `?threshold=` (0 to 1, default 0.5) sets how high P(malignant) must be before the API answers "malignant". It is declared once with `Annotated[float, Query(ge=0, le=1)]` and reused by both predict endpoints; `?threshold=1.5` returns **422**. | `main.py` |
| 5 | **Rich response models** | Diagnosis, class ID, malignant probability, confidence, both class probabilities, the threshold used and the model version. | `schemas.py` |
| 6 | **Versioned router** (`APIRouter(prefix="/v1")`) | `POST /v1/predict`, `POST /v1/predict/batch` (1–100 samples, with a malignant count), `GET /v1/model/info` and `POST /v1/model/reload`. | `main.py` |
| 7 | **Hot model reload** | After retraining, `POST /v1/model/reload` swaps in the new model **without restarting the server** (thread-safe swap). | `main.py`, `predict.py` |
| 8 | **Model metadata** | `train.py` writes `metadata.json` (version, training time, accuracy, depth, dataset, library version), served by `/v1/model/info` and included in every prediction. | `train.py` |
| 9 | **Dependency injection** (`Depends`) | Endpoints receive the model service through a dependency. The `/v1` router has an **optional API-key** dependency: if `API_KEY` is set, requests need a matching `X-API-Key` header (**401** otherwise). Health endpoints stay open. | `main.py` |
| 10 | **Middleware** | Every response gets an `X-Request-ID` and an `X-Process-Time-ms` header, and every request is logged with method, path, status and time. | `main.py` |
| 11 | **Custom exception handlers** | Validation errors and "model not loaded" return one consistent JSON format (`error`, `message`, `details`, `request_id`), with **503** for a missing model instead of a generic 500. | `main.py` |
| 12 | **Backward compatibility** | The original-style `POST /predict` still returns `{"response": <id>}`, but is marked **deprecated** in the docs. | `main.py` |
| 13 | **Automated tests** | 9 tests with FastAPI's `TestClient` cover every endpoint, validation, the threshold, the 503 path, hot reload, the legacy endpoint and the API key. | `tests/test_api.py` |
| 14 | **Path fix** | The original used `../model/iris_model.pkl`, which only worked when run from `src/`. Paths are now resolved from the file location. | `train.py`, `predict.py` |

### Data and model changes (supporting)

| | Original | This version |
|---|---|---|
| Dataset | Iris: 150 flowers, 4 features, 3 species | **Breast Cancer Wisconsin**: 569 tumour samples, the **10 "mean" measurements**, 2 classes (212 malignant, 357 benign) |
| Task | 3-class | **Binary**, with an adjustable decision threshold |
| Split | 70/30, `random_state=12` | Same, plus **stratified** because the classes are imbalanced |
| Model | Decision Tree, `max_depth=3` | Decision Tree, **`max_depth=4`** (best of depths 1–5 on this split: 0.883, 0.901, 0.912, **0.918**, 0.906) |
| Saved files | `model/iris_model.pkl` | `model/cancer_model.pkl` + `model/metadata.json` |

---

## 2. What to install

| Tool | Version I used | Install |
|------|----------------|---------|
| Python | **3.12** (tested with 3.12.2; 3.10–3.12 work) | https://www.python.org/downloads/ (Windows: tick **"Add python.exe to PATH"**) |
| Git | 2.42+ | https://git-scm.com |
| Python packages | `fastapi==0.115.6`, `pydantic==2.10.3`, `uvicorn==0.32.1`, `scikit-learn==1.5.1`, `numpy==1.26.4`, `httpx==0.27.2`, `pytest==8.3.3` | from `requirements.txt` |

No Docker, cloud account or downloads are needed (the dataset ships with scikit-learn). `httpx` is only used by FastAPI's `TestClient` in the tests.

---

## 3. Setup

```bash
git clone https://github.com/Praniti03/MLOps.git
cd MLOps/Labs/API_Labs/FastAPI_Labs
```
**Windows (PowerShell or Command Prompt):**
```powershell
python -m venv fastapi_env
fastapi_env\Scripts\activate
pip install -r requirements.txt
```
**Mac/Linux:**
```bash
python3 -m venv fastapi_env
source fastapi_env/bin/activate
pip install -r requirements.txt
```
Your prompt starts with `(fastapi_env)` when the environment is active.

---

## 4. Run the lab

### Step 1: Run the tests
From the `FastAPI_Labs` folder:
```bash
python -m pytest -v
```
Expected: **`9 passed`**.

### Step 2: Train the model
```bash
python src/train.py
```
Expected:
```
Trained DecisionTree (max_depth=4), test accuracy 0.9181, version 20261130-021032
Saved to ...\FastAPI_Labs\model
```
(The version is the training timestamp, so yours will differ.)

### Step 3: Start the API (Terminal 1)
```bash
cd src
uvicorn main:app --reload
```
The log shows `Model loaded: version ...` and `Uvicorn running on http://127.0.0.1:8000`. Leave it running.

### Step 4: Try it in the browser
Open **http://127.0.0.1:8000/docs**. Endpoints are grouped as **health**, **v1** and **legacy** (the old-style `/predict` is shown as deprecated). Open `POST /v1/predict` → **Try it out** → a malignant sample is pre-filled → **Execute**. You can also type a `threshold` value.

### Step 5: Call every endpoint from a script (Terminal 2)
Open a second terminal, go to `FastAPI_Labs`, activate the environment, then:
```bash
python scripts/demo.py
```
It prints each status code, response body and the `X-Request-ID` / `X-Process-Time-ms` headers.

**Expected results:**

| Call | Status | Response |
|---|---|---|
| `GET /ready` | 200 | `{"status": "ready", "model_loaded": true, "model_version": "..."}` |
| `POST /v1/predict` (malignant sample) | 200 | `diagnosis: "malignant"`, `malignant_probability: 1.0` |
| `POST /v1/predict/batch` (malignant + benign) | 200 | `count: 2`, `malignant_count: 1`, diagnoses `malignant`, `benign` (benign P(malignant) = 0.0049) |
| `POST /v1/predict` (borderline sample, default threshold 0.5) | 200 | `malignant_probability: 0.8333` → **malignant** |
| `POST /v1/predict?threshold=0.9` (same sample) | 200 | same probability → **benign**. This tumour really is malignant, which shows why a screening service would *lower* the threshold, not raise it |
| `POST /v1/predict` with `mean_radius: -5` | **422** | `{"error": "validation_error", "details": [{"field": "mean_radius", "message": "Input should be greater than 0"}], ...}` |
| `GET /v1/model/info` | 200 | `dataset`, `version`, `test_accuracy: 0.9181`, `max_depth: 4`, ... |
| `POST /predict` (legacy) | 200 | `{"response": 0}` (0 = malignant) |

### Step 6: Hot-reload a new model without restarting
In Terminal 2, train a much simpler tree (depth 1), then tell the running server to load it:
```bash
python src/train.py --max-depth 1
```
PowerShell:
```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/model/reload
```
(or `POST /v1/model/reload` → **Execute** in `/docs`). The response shows `previous_version`, `current_version` and `test_accuracy: 0.883`. Run `python scripts/demo.py` again: the malignant sample's probability is now **0.8839** (it was 1.0) and `/v1/model/info` shows `max_depth: 1`. The server never restarted.

Put the better model back:
```bash
python src/train.py
```
then call `POST /v1/model/reload` again.

### Step 7: Readiness when no model exists
Stop the server (**Ctrl+C**), rename the `model` folder to `model_backup`, and start the server again. `GET /ready` returns **503** `{"status": "not_ready"}` and `POST /v1/predict` returns **503** `{"error": "model_not_loaded", ...}`. Rename the folder back and call `POST /v1/model/reload`; `/ready` returns 200 again.

### Step 8: Turn on the API key
Stop the server, set the key in that terminal, and start it again:

| Shell | Command |
|-------|---------|
| PowerShell | `$env:API_KEY = "secret123"` |
| Command Prompt | `set API_KEY=secret123` |
| Mac/Linux | `export API_KEY=secret123` |

Then `uvicorn main:app --reload` (from `src/`), and in Terminal 2:
```bash
python scripts/demo.py                       # /v1 calls return 401
python scripts/demo.py --api-key secret123   # /v1 calls return 200 again
```
`/health`, `/ready` and the legacy `/predict` stay open. To turn the key off, run `Remove-Item Env:API_KEY` (PowerShell) or close the terminal.

Stop the server with **Ctrl+C**.

---

## 5. What a successful run looks like

| Check | Expected |
|---|---|
| `python -m pytest -v` | **9 passed** |
| `python src/train.py` | test accuracy **0.9181** |
| `/docs` | `health`, `v1` and `legacy` sections, with `/predict` marked deprecated |
| `/v1/predict` | diagnosis, probabilities, threshold and model version, plus `X-Request-ID` and `X-Process-Time-ms` headers |
| Threshold | the borderline sample flips from malignant (0.5) to benign (0.9); `threshold=1.5` gives 422 |
| Invalid input | **422** naming the bad field |
| Hot reload to depth 1 | accuracy 0.883, malignant probability drops from 1.0 to 0.8839, no restart |
| No model | `/ready` and `/v1/predict` return **503** |
| API key on | `/v1/*` returns **401** without the header, 200 with it |

### Results from my run

| Step | Result |
|---|---|
| Tests | **9 passed** in 14.3 s |
| Training | Decision Tree, depth 4, test accuracy **0.9181** (version `20261130-022033`) |
| Server start | `Model loaded: version 20261130-022033`, logged once by the lifespan handler |
| Malignant / benign samples | malignant P = **1.0** / benign P(malignant) = **0.0049**; batch `malignant_count: 1` |
| Threshold | borderline sample P = **0.8333** → malignant at 0.5, **benign at 0.9** |
| Invalid input (`mean_radius: -5`) | **422**, `field: "mean_radius"`, `"Input should be greater than 0"` |
| Request tracing | the ID `ab92fcc251eb` in a response header matches the server log line `POST /v1/predict -> 200 (3.67 ms) id=ab92fcc251eb` |
| Hot reload to depth 1 | `previous_version 20261130-022033` → `current_version 20261130-023325`, accuracy **0.883**, malignant P **1.0 → 0.8839**, no restart; reloaded back to depth 4 (0.9181) the same way |
| No model | server still starts (`WARNING No model found`); `/ready` and all predictions return **503**; invalid input still returns **422**, because FastAPI validates the body before the endpoint runs |
| API key on | every `/v1` call → **401** without `X-API-Key`; **200** with `--api-key secret123`; `/ready` and legacy `/predict` stay open |

### Screenshots

The course repo's original `assets/docs.png` and `assets/api_response.png` are kept unchanged; my screenshots use different names.

| Description | Screenshot |
|---|---|
| Tests: 9 passed | ![tests](assets/tests.png) |
| Swagger docs: health, v1 and deprecated legacy sections | ![docs](assets/swagger_docs.png) |
| `/v1/predict` in the docs: diagnosis, probabilities, model version and the middleware headers | ![predict](assets/predict_docs.png) |
| `demo.py` (1/2): ready, predict, batch | ![demo](assets/demo.png) |
| `demo.py` (2/2): same sample at threshold 0.5 vs 0.9, 422, model info, legacy | ![demo2](assets/demo2.png) |
| Server log: model loaded once at startup, every request with ID and time | ![log](assets/server_log.png) |
| Hot reload: new version swapped in without a restart | ![reload](assets/reload.png) |
| No model: server warning at startup | ![notready log](assets/not_ready_log.png) |
| No model: 503 from `/ready` and the prediction endpoints | ![notready](assets/not_ready.png) |
| API key on: 401 without the header | ![apikey](assets/api_key.png) |
| API key on: 200 with the header | ![apikey ok](assets/api_key_ok.png) |

---

## 6. Project structure

```
FastAPI_Labs/
├── src/
│   ├── data.py          # Breast Cancer data (10 mean features), stratified split
│   ├── train.py         # Decision Tree; writes cancer_model.pkl + metadata.json; --max-depth option
│   ├── predict.py       # ModelService: load once, thread-safe reload, probabilities, threshold
│   ├── schemas.py       # NEW: Pydantic models with Field constraints and examples
│   └── main.py          # lifespan, middleware, exception handlers, /v1 router, legacy route
├── tests/test_api.py    # NEW: 9 TestClient tests
├── scripts/demo.py      # NEW: calls every endpoint of the running server
├── model/               # cancer_model.pkl + metadata.json (written by train.py)
├── assets/              # screenshots (plus the original docs.png and api_response.png)
├── requirements.txt     # pinned versions
└── README.md
```
The original `model/iris_model.pkl` from the course repo is no longer used and can be deleted.

---

## 7. Troubleshooting

| Problem | Fix |
|---------|-----|
| `Error loading ASGI app. Could not import module "main"` | Run uvicorn from the `src/` folder, or from the lab folder with `uvicorn main:app --app-dir src`. (The original README's `uvicorn app:main` is wrong.) |
| `/ready` returns 503 | No model in `model/`. Run `python src/train.py`, then `POST /v1/model/reload` (or restart the server). |
| `/v1/...` returns 401 | `API_KEY` is set in the server's terminal. Send `X-API-Key`, or remove the variable and restart. |
| `ModuleNotFoundError: fastapi` | Activate the environment (`fastapi_env\Scripts\activate` or `source fastapi_env/bin/activate`). |
| `[WinError 10048]` / address already in use | Another server is on port 8000. Stop it, or use `uvicorn main:app --reload --port 8001` and `python scripts/demo.py --base http://127.0.0.1:8001`. |
| `curl` errors in PowerShell | Use `Invoke-RestMethod`, `curl.exe`, or the `/docs` page. |
