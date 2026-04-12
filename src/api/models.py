from pydantic import BaseModel, Field
from typing import List, Optional
from enum import Enum


class ModelVersion(str, Enum):
    baseline = "baseline"
    lstm     = "lstm"
    bert     = "bert"


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10000)
    model_version: ModelVersion = ModelVersion.bert

    model_config = {"json_schema_extra": {
        "example": {
            "text": "This movie was absolutely fantastic, I loved every minute of it!",
            "model_version": "bert"
        }
    }}


class PredictResponse(BaseModel):
    text: str
    sentiment: str            # "positive" or "negative"
    confidence: float         # probability of predicted class
    model_version: str
    inference_time_ms: float


class BatchPredictRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1, max_length=32)  # max 32 per batch
    model_version: ModelVersion = ModelVersion.bert


class BatchPredictResponse(BaseModel):
    results: List[PredictResponse]
    total_inference_time_ms: float
    model_version: str


class ModelInfoResponse(BaseModel):
    version: str
    test_accuracy: float
    test_auc: float
    description: str