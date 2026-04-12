# src/api/main.py
import time
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
import mlflow

from src.api.models import (
    PredictRequest, PredictResponse,
    BatchPredictRequest, BatchPredictResponse,
    ModelInfoResponse, ModelVersion
)
from src.api.predictor import ModelPredictor, MODEL_REGISTRY
from src.api.limiter import rate_limiter
from src.data.loader import load_imdb_raw
from src.data.preprocessor import create_splits, clean_text_for_tfidf


# ── Startup / Shutdown ───────────────────────────────────────────────────────

predictor: ModelPredictor = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load models once at startup, release at shutdown.
    The lifespan context manager is FastAPI's modern replacement for
    @app.on_event("startup") — cleaner and handles exceptions better.
    """
    global predictor

    # Get MLflow run IDs
    client = mlflow.tracking.MlflowClient()
    experiment = client.get_experiment_by_name("sentiment-analysis")
    if experiment is None:
        raise RuntimeError("MLflow experiment 'sentiment-analysis' not found. Run train_all.py first.")

    runs = client.search_runs(experiment.experiment_id, order_by=["start_time ASC"])
    run_map = {r.data.tags.get("mlflow.runName"): r.info.run_id for r in runs}

    required = ["tfidf_lr_baseline", "bilstm", "distilbert_finetune"]
    for name in required:
        if name not in run_map:
            raise RuntimeError(f"MLflow run '{name}' not found. Run train_all.py first.")

    run_ids = {
        "baseline": run_map["tfidf_lr_baseline"],
        "lstm":     run_map["bilstm"],
        "bert":     run_map["distilbert_finetune"],
    }

    # Rebuild LSTM vocab — must match training exactly
    print("Rebuilding LSTM vocabulary...")
    train_df, test_df = load_imdb_raw()
    train_df, _, _ = create_splits(train_df, test_df)
    lstm_train_texts = [clean_text_for_tfidf(t) for t in train_df["text"]]

    predictor = ModelPredictor(run_ids, lstm_train_texts)
    print("All models ready. API is live.")

    yield  # API runs here

    print("Shutting down.")


# ── App ──────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Sentiment Analysis API",
    description="Multi-model sentiment analysis: TF-IDF+LR, BiLSTM, DistilBERT",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Rate limit dependency ────────────────────────────────────────────────────

def check_rate_limit(request: Request):
    rate_limiter.check(request)


# ── Routes ───────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": predictor is not None}


@app.get("/models", response_model=list[ModelInfoResponse])
def list_models():
    """List all available model versions with their performance metrics."""
    return [
        ModelInfoResponse(version=v, **info)
        for v, info in MODEL_REGISTRY.items()
    ]


@app.get("/models/{version}", response_model=ModelInfoResponse)
def get_model_info(version: ModelVersion):
    """Get info for a specific model version."""
    info = MODEL_REGISTRY.get(version.value)
    if not info:
        raise HTTPException(status_code=404, detail=f"Model '{version}' not found")
    return ModelInfoResponse(version=version.value, **info)


@app.post("/predict", response_model=PredictResponse, dependencies=[Depends(check_rate_limit)])
def predict(request: PredictRequest):
    """Single text sentiment prediction."""
    if predictor is None:
        raise HTTPException(status_code=503, detail="Models not loaded yet")

    start = time.perf_counter()
    sentiments, confidences = predictor.predict([request.text], request.model_version.value)
    elapsed_ms = (time.perf_counter() - start) * 1000

    return PredictResponse(
        text=request.text,
        sentiment=sentiments[0],
        confidence=round(confidences[0], 4),
        model_version=request.model_version.value,
        inference_time_ms=round(elapsed_ms, 2)
    )


@app.post("/predict/batch", response_model=BatchPredictResponse, dependencies=[Depends(check_rate_limit)])
def predict_batch(request: BatchPredictRequest):
    """
    Batch prediction — up to 32 texts in one request.
    Much more efficient than 32 individual /predict calls because:
    - Single tokenization pass for all texts
    - Single GPU kernel launch
    - No HTTP overhead per sample
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Models not loaded yet")

    if len(request.texts) == 0:
        raise HTTPException(status_code=400, detail="texts list cannot be empty")

    start = time.perf_counter()
    sentiments, confidences = predictor.predict(request.texts, request.model_version.value)
    total_ms = (time.perf_counter() - start) * 1000

    results = [
        PredictResponse(
            text=text,
            sentiment=sentiment,
            confidence=round(confidence, 4),
            model_version=request.model_version.value,
            inference_time_ms=round(total_ms / len(request.texts), 2)
        )
        for text, sentiment, confidence in zip(request.texts, sentiments, confidences)
    ]

    return BatchPredictResponse(
        results=results,
        total_inference_time_ms=round(total_ms, 2),
        model_version=request.model_version.value
    )