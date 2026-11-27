# MLflow Lab 1 (Modified): Tracking Server, MLflow Projects, a Custom pyfunc Model and Champion/Challenger Promotion

This lab predicts red-wine quality (score 3–9) from 11 physicochemical measurements, using the same dataset as the original lab (`winequality-red.csv`, 1,599 wines).

**"Original lab"** means the files that came in this folder: `course_notes.pdf`, `linear_regression.py` / `.ipynb`, `starter.ipynb`, `serving.ipynb` and `serving.py`. They are kept **unchanged** for reference. My work is in the new files listed in section 7.

---

## 1. What I changed

The original lab logs runs to the local `./mlruns` folder, launches training with `python linear_regression.py <alpha> <l1_ratio>`, logs a plain scikit-learn model, never actually uses the Model Registry (the registration branch is skipped on the file store), and loads a model by copying its run path from the UI.

My version changes **how MLflow is used**, using four MLflow components:

| # | MLflow component | Original lab | My version | File |
|---|------------------|--------------|------------|------|
| 1 | **Tracking server** | Default local `./mlruns` file store. The course notes describe a remote tracking server as an option but never use one. | A real **`mlflow server`** with a SQLite backend store and an **artifact proxy** (`--artifacts-destination`). All scripts log over HTTP to `http://127.0.0.1:5000`, the way a team would share one server. | `config.py` |
| 2 | **MLflow Projects** | Training is started with `python linear_regression.py 0.5 0.5` (positional arguments). | An **`MLproject`** file with two **entry points** (`train`, `promote`) and **typed parameters**. Runs are launched with `mlflow run . -e train -P model_type=... -P ...`, so every run records exactly how it was started. | `MLproject` |
| 3 | **Custom `pyfunc` model** | `mlflow.sklearn.log_model(lr, "model")`, a plain sklearn model. | A **`mlflow.pyfunc.PythonModel`** subclass that wraps the sklearn pipeline (stored as a separate **artifact**), **validates the input columns**, **clips predictions to 3–9**, and supports an **inference parameter** `output` (`score` or `class`) that is part of the **model signature**. The class is shipped with the model via `code_paths`. | `wine_model.py`, `train.py` |
| 4 | **Model Registry with two aliases** | Not demonstrated (skipped on the file store). The model is loaded by run path. | Every training run registers a **new version** and points the **`@challenger`** alias at it. A separate **promotion step** decides whether it becomes **`@champion`**. Versions get tags (`model_type`, `validation_status`) and a **description** recording the decision and the reason. | `train.py`, `promote.py` |
| 5 | **`mlflow.evaluate`** | Metrics are computed by hand, and models are compared by eye in the UI. | The promotion step runs **`mlflow.evaluate`** on **both** the champion and the challenger with the **same held-out test set**, each in a **nested run** under one `promotion-check` parent run. | `promote.py` |
| 6 | **Promotion gate with a margin** | none | The challenger is promoted only if its test RMSE is lower than the champion's by at least **`min_improvement`** (a Project parameter, default 0.005). A model that is better by only a tiny amount does not replace production. | `promote.py` |
| 7 | **Dataset logging** | none | The training data is logged with `mlflow.log_input`, so each run shows which data it used. | `train.py` |
| 8 | **Serving by alias with params** | Served by a hard-coded run path. | `mlflow models serve -m "models:/WineQualityPyfunc@champion"`. Requests can include `"params": {"output": "class"}`. | `predict.py` |
| 9 | **Tests** | none | 6 tests for the pyfunc model's behaviour and the data split. | `tests/test_wine_model.py` |

Supporting changes: three model types (ElasticNet, Random Forest, Gradient Boosting) each inside a `StandardScaler` pipeline; a fixed-seed 80/20 split so every model is judged on the same 320 test wines; the dataset is read from the local `data/` folder (copied from the course's `Mlflow_Labs/Lab2/data`) instead of being downloaded each run; and pinned package versions.

---

## 2. What to install

| Tool | Version I used | Install |
|------|----------------|---------|
| Python | **3.12** (tested with 3.12.2; 3.10–3.12 work) | https://www.python.org/downloads/ (Windows: tick **"Add python.exe to PATH"**) |
| Git | 2.42+ | https://git-scm.com |
| Python packages | `mlflow==2.17.2`, `sqlalchemy==2.0.36`, `scikit-learn==1.5.2`, `pandas==2.2.3`, `numpy==1.26.4`, `pytest==8.3.3` | from `requirements.txt` (step 3) |

No Docker and no cloud account are needed. Everything runs on your machine.

`sqlalchemy` is pinned on purpose: MLflow 2.17 does not work with SQLAlchemy 2.1, which pip would otherwise install.

---

## 3. Setup

```bash
git clone https://github.com/Praniti03/MLOps.git
cd MLOps/Labs/Experiment_Tracking_Labs/Mlflow_Labs/Lab1
```

**Windows (PowerShell or Command Prompt):**
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
**Mac/Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Your prompt starts with `(.venv)` when the environment is active. Run every command below from this `Lab1` folder.

Run the tests (no server needed):
```bash
python -m pytest -v
```
Expected: **`6 passed`**.

---

## 4. Run the lab

You will use **two terminals** (three for serving). In each new terminal: `cd` into `Lab1` and activate the venv.

### Step 1: Start the tracking server (Terminal 1)

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts --host 127.0.0.1 --port 5000
```
Leave it running. It creates `mlflow.db` (runs and registry) and `mlartifacts/` (models and files). Open **http://127.0.0.1:5000** to see the UI.

### Step 2: Point Terminal 2 at the server

Open a second terminal, `cd` into `Lab1`, activate the venv, then set the tracking URI. **The command depends on your shell:**

| Shell | Command |
|-------|---------|
| Windows **PowerShell** (prompt starts with `PS`) | `$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"` |
| Windows **Command Prompt** | `set MLFLOW_TRACKING_URI=http://127.0.0.1:5000` |
| Mac/Linux | `export MLFLOW_TRACKING_URI=http://127.0.0.1:5000` |

Check it with `echo $env:MLFLOW_TRACKING_URI` (PowerShell) or `echo %MLFLOW_TRACKING_URI%` (Command Prompt). In PowerShell, `set NAME=value` does **not** set an environment variable, so runs would silently go to a local `mlruns/` folder instead of the server.

### Step 3: Four releases through the promotion gate (Terminal 2)

Each release is two Project runs: `train` (registers a new version as `@challenger`) and `promote` (decides whether it becomes `@champion`). The **results are from my run** and are reproducible because the split and models use fixed seeds.

| Release | Commands | Result from my run |
|---|---|---|
| **1** ElasticNet | `mlflow run . -e train --env-manager local --experiment-name wine-quality-server -P model_type=elasticnet -P alpha=0.1`<br>`mlflow run . -e promote --env-manager local --experiment-name wine-quality-server` | v1, test RMSE **0.6441**, R² 0.3651 → **PROMOTED** (no champion yet) |
| **2** Random Forest | `mlflow run . -e train --env-manager local --experiment-name wine-quality-server -P model_type=random_forest -P n_estimators=200 -P max_depth=10`<br>then the same promote command | v2, RMSE **0.5673** vs 0.6441 (improvement +0.0768) → **PROMOTED** |
| **3** weak ElasticNet | `mlflow run . -e train --env-manager local --experiment-name wine-quality-server -P model_type=elasticnet -P alpha=1.0`<br>then the same promote command | v3, RMSE **0.8107**, R² **−0.0056** (no better than guessing the mean) → **REJECTED**, champion stays v2 |
| **4** bigger Random Forest | `mlflow run . -e train --env-manager local --experiment-name wine-quality-server -P model_type=random_forest -P n_estimators=300 -P max_depth=15`<br>`mlflow run . -e promote --env-manager local --experiment-name wine-quality-server -P min_improvement=0.02` | v4, RMSE **0.5570** vs 0.5673, improvement +0.0103 < 0.02 → **REJECTED** |
| **4** again | `mlflow run . -e promote --env-manager local --experiment-name wine-quality-server` (default margin 0.005) | improvement +0.0103 ≥ 0.005 → **PROMOTED**, `@champion` is v4 |

Release 4 shows the margin gate: the same challenger is rejected or promoted depending only on the `min_improvement` Project parameter.

A `train` run ends with:
```
Trained random_forest {'n_estimators': 200, 'max_depth': 10}
  train_rmse=0.2470  test_rmse=0.5673  test_r2=0.5075
Registered WineQualityPyfunc version 2 -> @challenger
```
A `promote` run ends with:
```
Promotion check
  challenger: v2  rmse=0.5673  r2=0.5075
  champion:   v1  rmse=0.6441  r2=0.3651
  decision:   PROMOTED (RMSE 0.5673 vs champion 0.6441 (improvement +0.0768, required 0.005))
  @champion is now v2
```

MLflow also prints its own `INFO` lines (`View run ... at: http://127.0.0.1:5000/...`, `=== Run (ID '...') succeeded ===`) and two harmless warnings: a hint about **integer columns** in the schema (the `quality` column is a whole number) and a scikit-learn **`FutureWarning` about `squared`** from inside MLflow's evaluator.

### Step 4: Explore the results in the UI

Open **http://127.0.0.1:5000**:
- **Experiments → wine-quality-server:** the `train-...` runs show params, train/test metrics, the **Datasets** section, and the logged model (`MLmodel` shows the pyfunc flavor, the signature with the `output` param, and `code/wine_model.py`). Each run's **Source** shows it was started by an MLflow Project entry point.
- Each **promotion-check** run expands into nested `evaluate-challenger-vN` / `evaluate-champion-vN` runs with the metrics from `mlflow.evaluate`, plus `decision` and `reason` tags.
- **Models → WineQualityPyfunc:** versions 1–4 with their `model_type` and `validation_status` tags, a description explaining each decision, and the **`@champion`** and **`@challenger`** aliases.

### Step 5: Predict with the champion (Terminal 2)

```bash
python predict.py
python predict.py --output class
```
Output from my run (the v4 champion, first 5 test wines):
```
Predictions from models:/WineQualityPyfunc@champion:
 actual_quality  predicted_score
              6           5.3112
              5           5.1642
              6           5.4742
              5           5.1837
              6           5.9860
```
With `--output class` the same model returns `5, 5, 5, 5, 6`. The model is found by **alias**, so it always uses the current champion.

### Step 6: Serve the champion as a REST API (Terminal 3)

Open a third terminal, `cd` to `Lab1`, activate the venv, set `MLFLOW_TRACKING_URI` as in Step 2, then:
```bash
mlflow models serve -m "models:/WineQualityPyfunc@champion" --env-manager local -h 127.0.0.1 -p 5001
```
When it is ready, call it from Terminal 2:
```bash
python predict.py --url http://127.0.0.1:5001/invocations
python predict.py --url http://127.0.0.1:5001/invocations --output class
```
The predictions are **identical** to Step 5 (`5.3112, 5.1642, ...` and `5, 5, 5, 5, 6`), now coming from the REST server. The `--output class` call sends `"params": {"output": "class"}` in the request body.

With **curl** from Windows Command Prompt (in PowerShell type `curl.exe` instead of `curl`):
```cmd
curl -X POST http://127.0.0.1:5001/invocations -H "Content-Type: application/json" -d "{\"dataframe_split\": {\"columns\": [\"fixed acidity\",\"volatile acidity\",\"citric acid\",\"residual sugar\",\"chlorides\",\"free sulfur dioxide\",\"total sulfur dioxide\",\"density\",\"pH\",\"sulphates\",\"alcohol\"], \"data\": [[7.4,0.7,0.0,1.9,0.076,11.0,34.0,0.9978,3.51,0.56,9.4]]}, \"params\": {\"output\": \"class\"}}"
```
Stop each server with **Ctrl+C**.

### Start over (optional)
Stop the tracking server, then delete `mlflow.db` and `mlartifacts/`:
- PowerShell: `Remove-Item -Recurse -Force mlflow.db, mlartifacts`
- Command Prompt: `del mlflow.db` and `rmdir /s /q mlartifacts`
- Mac/Linux: `rm -rf mlflow.db mlartifacts`

---

## 5. What a successful run looks like

| Check | Expected |
|---|---|
| `python -m pytest -v` | **6 passed** |
| After release 1 | `@champion` → v1 (RMSE 0.6441) |
| After release 2 | `@champion` → v2 (RMSE 0.5673) |
| After release 3 | v3 **rejected** (RMSE 0.8107), `@champion` still v2 |
| After release 4 with `min_improvement=0.02` | v4 **rejected** (improvement 0.0103 < 0.02) |
| After release 4 with the default margin | `@champion` → v4 (RMSE 0.5570) |
| Model Registry | 4 versions; `validation_status` tags promoted / promoted / rejected / promoted; aliases `@champion` and `@challenger` on v4 |
| `predict.py` and the REST server | identical predictions: `5.3112, 5.1642, 5.4742, 5.1837, 5.9860` (class: `5, 5, 5, 5, 6`) |

### Screenshots

| Description | Screenshot |
|---|---|
| Tests: 6 passed | ![tests](assets/tests.png) |
| Tracking server running | ![server](assets/server.png) |
| Project run: train + register as challenger | ![train](assets/project_train.png) |
| Promotion: promoted (release 2) | ![promoted](assets/promote_promoted.png) |
| Promotion: rejected (release 3) | ![rejected](assets/promote_rejected.png) |
| Experiment runs in the UI (train runs and promotion checks with nested evaluation runs) | ![runs](assets/ui_runs.png) |
| Registered model: versions, tags and aliases | ![registry](assets/ui_registry.png) |
| Version description recording the decision | ![description](assets/ui_version.png) |
| Predictions: score and class | ![predict](assets/predict.png) |
| REST serving | ![serve](assets/serve.png) |

---

## 6. Troubleshooting

| Problem | Fix |
|---------|-----|
| `Connection refused` / `Max retries exceeded ... 5000` | The tracking server (Terminal 1) isn't running, or `MLFLOW_TRACKING_URI` isn't set in this terminal. |
| `No @challenger found` | Run a `train` entry point before `promote`. |
| `RESOURCE_DOES_NOT_EXIST: ... WineQualityPyfunc` when serving | Set `MLFLOW_TRACKING_URI` in Terminal 3 and make sure at least one version was promoted. |
| `ModuleNotFoundError: mlflow` | Activate the venv: `.venv\Scripts\activate` (Windows) or `source .venv/bin/activate`. |
| `pip install` fails | Use Python 3.10–3.12; recreate `.venv` with that version. |
| Port 5000 or 5001 already in use | Use another port, e.g. `--port 5050`, and update `MLFLOW_TRACKING_URI` / `--url` to match. (On macOS, AirPlay uses port 5000.) |
| `cannot import name 'FallbackAsyncAdaptedQueuePool' from 'sqlalchemy.pool'` | SQLAlchemy 2.1 is too new for MLflow 2.17. Run `pip install "sqlalchemy==2.0.36"` (already pinned in `requirements.txt`). |
| Runs don't appear in the UI / a `mlruns/` folder appears | `MLFLOW_TRACKING_URI` isn't set in this terminal. In PowerShell use `$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"` (not `set`). Delete the stray `mlruns/` folder and rerun. |
| PowerShell prints many "is not recognized" errors | Text was pasted into the terminal (right-click pastes in PowerShell). Nothing was run; type `cls` and enter the command again. |
| A `promotion-check` run shows **Failed** in the UI | It is left over from an attempt that stopped with an error. It doesn't affect later runs; you can tick it and click **Delete**. |
| Version numbers differ from this README | You have versions from earlier attempts. Use "Start over" and repeat Step 3. |

---

## 7. Project structure

```
Lab1/
├── MLproject               # NEW: MLflow Project with `train` and `promote` entry points
├── config.py               # NEW: tracking server URI, names, data loading and fixed split
├── wine_model.py           # NEW: custom pyfunc model (validation, clipping, `output` param)
├── train.py                # NEW: train one config, log pyfunc model, register as @challenger
├── promote.py              # NEW: mlflow.evaluate champion vs challenger, promotion gate
├── predict.py              # NEW: predict via the registry alias or the REST server
├── tests/test_wine_model.py# NEW: 6 tests
├── data/winequality-red.csv# same dataset as the original lab, stored locally
├── requirements.txt        # pinned versions (replaces the original unpinned list)
├── .gitignore              # ignores .venv/, mlflow.db, mlartifacts/
├── assets/                 # screenshots
│
├── course_notes.pdf                # original lab, unchanged
├── linear_regression.py / .ipynb   # original lab, unchanged
├── starter.ipynb, serving.ipynb, serving.py
└── tracking-basics.png, autologging-intro.png
```
