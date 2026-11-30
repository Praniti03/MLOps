"""
Breast-cancer tumour classification API (modified FastAPI lab).

Run from the src/ folder:
    uvicorn main:app --reload
Docs: http://127.0.0.1:8000/docs
"""
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Query, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from predict import ModelNotLoadedError, ModelService
from schemas import (BatchRequest, BatchResponse, LegacyResponse, ModelInfo, PredictResponse,
                     TumorFeatures)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("tumor-api")


# ---------------------------------------------------------------------------
# Lifespan: load the model ONCE when the server starts
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    service = ModelService()
    if service.try_load():
        log.info("Model loaded: version %s", service.metadata.get("version"))
    else:
        log.warning("No model found in %s. /ready will return 503 until you train and reload.",
                    service.model_dir)
    app.state.model_service = service
    yield
    log.info("Shutting down")


app = FastAPI(
    title="Tumour Classification API",
    version="2.0.0",
    description="Modified FastAPI lab on the Breast Cancer Wisconsin dataset: validated inputs, "
                "adjustable decision threshold, batch predictions, model metadata, readiness checks, "
                "hot reload, request tracing and optional API-key auth. For learning only, not medical advice.",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Middleware: request ID + response time on every response
# ---------------------------------------------------------------------------
@app.middleware("http")
async def add_request_context(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID", uuid.uuid4().hex[:12])
    request.state.request_id = request_id
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-ms"] = f"{elapsed_ms:.2f}"
    log.info("%s %s -> %s (%.2f ms) id=%s", request.method, request.url.path,
             response.status_code, elapsed_ms, request_id)
    return response


# ---------------------------------------------------------------------------
# Exception handlers: one consistent error format
# ---------------------------------------------------------------------------
def error_body(request: Request, error: str, message: str, details=None):
    body = {"error": error, "message": message,
            "request_id": getattr(request.state, "request_id", None)}
    if details is not None:
        body["details"] = details
    return body


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    details = [{"field": ".".join(str(p) for p in e["loc"] if p != "body"), "message": e["msg"]}
               for e in exc.errors()]
    return JSONResponse(status_code=422,
                        content=error_body(request, "validation_error", "Invalid request body", details))


@app.exception_handler(ModelNotLoadedError)
async def model_not_loaded_handler(request: Request, exc: ModelNotLoadedError):
    return JSONResponse(status_code=503,
                        content=error_body(request, "model_not_loaded", str(exc)))


# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------
def get_model_service(request: Request) -> ModelService:
    return request.app.state.model_service


def require_api_key(x_api_key: str | None = Header(default=None)):
    """If the API_KEY environment variable is set, callers must send a matching X-API-Key header."""
    expected = os.environ.get("API_KEY")
    if expected and x_api_key != expected:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED,
                            detail="Missing or invalid X-API-Key header")


# ---------------------------------------------------------------------------
# Health endpoints (no auth)
# ---------------------------------------------------------------------------
@app.get("/", tags=["health"])
async def health_ping():
    """Original lab endpoint, unchanged."""
    return {"status": "healthy"}


@app.get("/health", tags=["health"])
async def liveness():
    """Liveness: the server process is up."""
    return {"status": "alive"}


@app.get("/ready", tags=["health"])
async def readiness(service: ModelService = Depends(get_model_service)):
    """Readiness: 200 only when a model is loaded and predictions can be served."""
    if not service.is_loaded:
        return JSONResponse(status_code=503, content={"status": "not_ready", "model_loaded": False})
    return {"status": "ready", "model_loaded": True, "model_version": service.metadata.get("version")}


# ---------------------------------------------------------------------------
# Version 1 API
# ---------------------------------------------------------------------------
v1 = APIRouter(prefix="/v1", tags=["v1"], dependencies=[Depends(require_api_key)])


# Reusable, validated query parameter: ?threshold=0.3
Threshold = Annotated[float, Query(ge=0.0, le=1.0,
                                   description="Report 'malignant' when P(malignant) >= threshold. "
                                               "Lower it to catch more cancers at the cost of more false alarms.")]


@v1.post("/predict", response_model=PredictResponse)
async def predict_one(features: TumorFeatures, threshold: Threshold = 0.5,
                      service: ModelService = Depends(get_model_service)):
    """Classify one tumour sample, with the malignancy probability."""
    results, version = service.predict([features.as_row()], threshold)
    return {"prediction": results[0], "threshold": threshold, "model_version": version}


@v1.post("/predict/batch", response_model=BatchResponse)
async def predict_batch(batch: BatchRequest, threshold: Threshold = 0.5,
                        service: ModelService = Depends(get_model_service)):
    """Classify up to 100 tumour samples in one request."""
    results, version = service.predict([item.as_row() for item in batch.instances], threshold)
    return {"count": len(results), "malignant_count": sum(r["class_id"] == 0 for r in results),
            "threshold": threshold, "predictions": results, "model_version": version}


@v1.get("/model/info", response_model=ModelInfo)
async def model_info(service: ModelService = Depends(get_model_service)):
    """Metadata of the model currently being served."""
    if not service.is_loaded:
        raise ModelNotLoadedError("Model is not loaded.")
    return service.metadata


@v1.post("/model/reload")
async def reload_model(service: ModelService = Depends(get_model_service)):
    """Load the latest trained model from disk without restarting the server."""
    old = service.metadata.get("version") if service.is_loaded else None
    try:
        new_meta = service.load()
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="No trained model found. Run `python src/train.py` first.")
    return {"reloaded": True, "previous_version": old, "current_version": new_meta.get("version"),
            "test_accuracy": new_meta.get("test_accuracy")}


app.include_router(v1)


# ---------------------------------------------------------------------------
# Original endpoint, kept for backward compatibility
# ---------------------------------------------------------------------------
@app.post("/predict", response_model=LegacyResponse, deprecated=True, tags=["legacy"])
async def predict_legacy(features: TumorFeatures, service: ModelService = Depends(get_model_service)):
    """Original lab endpoint shape: {"response": <class id>} (0 = malignant, 1 = benign).
    Use /v1/predict instead."""
    results, _ = service.predict([features.as_row()])
    return LegacyResponse(response=results[0]["class_id"])
