# model-api: serves predictions and forwards inputs to drift-evaluator
import math
import os
import time
from contextlib import asynccontextmanager
from datetime import UTC, datetime

import httpx
import pandas as pd
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from app.forward import forward_to_evaluator
from app.loader import load_model, make_s3
from app.logging_json import log, setup_logging

setup_logging()

FEATURES = [f"f{i}" for i in range(10)]

MODEL_ENV = [
    "MODEL_URI",
    "MODEL_RUN_ID",
    "S3_ENDPOINT",
    "S3_ACCESS_KEY",
    "S3_SECRET_KEY",
]

# empty means forwarding is off
EVALUATOR_URL = os.environ.get("EVALUATOR_URL", "")

EVALUATOR_TIMEOUT = 0.3

DECISION_THRESHOLD = 0.5

REQUEST_COUNT = Counter(
    "model_api_http_requests_total",
    "Total HTTP requests",
    ["method", "endpoint", "status"],
)

REQUEST_LATENCY = Histogram(
    "model_api_http_request_duration_seconds",
    "HTTP request duration in seconds",
    ["method", "endpoint"],
)


# create http client and load the model, stay up on failure
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.http = httpx.AsyncClient(timeout=EVALUATOR_TIMEOUT)

    missing = [name for name in MODEL_ENV if not os.environ.get(name)]
    if missing:
        log("ERROR", "model_load_failed", error=f"missing env: {missing}")
    else:
        model_uri = os.environ["MODEL_URI"]
        try:
            s3 = make_s3(
                os.environ["S3_ENDPOINT"],
                os.environ["S3_ACCESS_KEY"],
                os.environ["S3_SECRET_KEY"],
            )
            model = load_model(s3, model_uri)
            app.state.run_id = os.environ["MODEL_RUN_ID"]
            app.state.model_uri = model_uri
            app.state.loaded_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            # set last: /ready is 503 until the model is here
            app.state.model = model
            log("INFO", "model_loaded", run_id=app.state.run_id, model_uri=model_uri)
        except Exception as e:  # noqa: BLE001
            log("ERROR", "model_load_failed", model_uri=model_uri, error=str(e))

    log("INFO", "evaluator_forwarding", enabled=bool(EVALUATOR_URL), url=EVALUATOR_URL)

    yield

    await app.state.http.aclose()


app = FastAPI(title="model-api", lifespan=lifespan)

app.state.model = None
app.state.run_id = None
app.state.model_uri = None
app.state.loaded_at = None
app.state.http = None


@app.middleware("http")
async def track_requests(request: Request, call_next):
    if request.url.path == "/metrics":
        return await call_next(request)

    started = time.perf_counter()
    status = 500

    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route = request.scope.get("route")
        endpoint = route.path if route else "unmatched"

        REQUEST_COUNT.labels(
            method=request.method,
            endpoint=endpoint,
            status=str(status),
        ).inc()

        REQUEST_LATENCY.labels(
            method=request.method,
            endpoint=endpoint,
        ).observe(time.perf_counter() - started)


# accept exactly 10 features
class PredictRequest(BaseModel):
    features: list[float] = Field(min_length=10, max_length=10)


# return class, probability and run_id
class PredictResponse(BaseModel):
    prediction: int
    proba: float
    run_id: str


# report liveness
@app.get("/health")
def health():
    return {"status": "ok"}


# report readiness, 200 only with a loaded model
@app.get("/ready")
def ready():
    if app.state.model is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    return {"status": "ready"}


# report which model is serving
@app.get("/model-info")
def model_info():
    if app.state.model is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    return {
        "run_id": app.state.run_id,
        "model_uri": app.state.model_uri,
        "loaded_at": app.state.loaded_at,
    }


@app.get("/metrics")
def metrics():
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )


# predict and forward the input to the evaluator
@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, background_tasks: BackgroundTasks):
    if app.state.model is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    # python json accepts NaN and Infinity, the model fails on them
    if not all(math.isfinite(x) for x in req.features):
        raise HTTPException(status_code=422, detail="features must be finite numbers")

    started = time.perf_counter()
    X = pd.DataFrame([req.features], columns=FEATURES)
    proba = float(app.state.model.predict_proba(X)[0][1])
    prediction = int(proba >= DECISION_THRESHOLD)
    log(
        "INFO",
        "predict_ok",
        run_id=app.state.run_id,
        n_features=len(req.features),
        latency_ms=round((time.perf_counter() - started) * 1000, 2),
    )

    background_tasks.add_task(
        forward_to_evaluator, app.state.http, EVALUATOR_URL, req.features
    )

    return PredictResponse(prediction=prediction, proba=proba, run_id=app.state.run_id)
