import torch
import numpy as np
import mlflow.sklearn
import mlflow.pytorch
from transformers import DistilBertTokenizerFast
from src.models.lstm import Vocabulary, BiLSTMClassifier, LSTMDataset
from src.data.preprocessor import clean_text, clean_text_for_tfidf, IMDbDataset
from torch.utils.data import DataLoader
from typing import List, Tuple
import time


# Model metadata for the /models endpoint
MODEL_REGISTRY = {
    "baseline": {
        "test_accuracy": 0.8988,
        "test_auc": 0.9625,
        "description": "TF-IDF (50k features, bigrams) + Logistic Regression. Fast, interpretable, length-invariant."
    },
    "lstm": {
        "test_accuracy": 0.8427,
        "test_auc": 0.9170,
        "description": "Bidirectional 2-layer LSTM with learned embeddings. Struggles on reviews >200 words."
    },
    "bert": {
        "test_accuracy": 0.9156,
        "test_auc": 0.9732,
        "description": "DistilBERT fine-tuned on IMDb for 3 epochs. Best overall, especially on short-medium reviews."
    }
}


class ModelPredictor:
    """
    Loads all 3 models once at startup and holds them in memory.
    Why load all at startup rather than lazily?
    - Lazy loading means the first request to each model is slow (seconds).
    - For a demo/production API, cold start latency is unacceptable.
    - With 3 models, total memory is manageable (~1.5GB GPU for BERT alone).
    """

    def __init__(self, mlflow_run_ids: dict, lstm_train_texts: List[str]):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading models on {self.device}...")

        # Load baseline
        self.baseline = mlflow.sklearn.load_model(f"runs:/{mlflow_run_ids['baseline']}/model")
        print("  ✓ TF-IDF + LR loaded")

        # Load LSTM + rebuild vocab
        self.lstm_vocab = Vocabulary(min_freq=2)
        self.lstm_vocab.build(lstm_train_texts)
        self.lstm_model = mlflow.pytorch.load_model(f"runs:/{mlflow_run_ids['lstm']}/model")
        self.lstm_model = self.lstm_model.to(self.device)
        self.lstm_model.eval()
        print("  ✓ BiLSTM loaded")

        # Load DistilBERT
        self.bert_model = mlflow.pytorch.load_model(f"runs:/{mlflow_run_ids['bert']}/model")
        self.bert_model = self.bert_model.to(self.device)
        self.bert_model.eval()
        self.tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
        print("  ✓ DistilBERT loaded")

    def predict_baseline(self, texts: List[str]) -> Tuple[List[str], List[float]]:
        cleaned = [clean_text_for_tfidf(t) for t in texts]
        preds = self.baseline.predict(cleaned)
        probs = self.baseline.predict_proba(cleaned)
        confidences = [probs[i][pred] for i, pred in enumerate(preds)]
        sentiments = ["positive" if p == 1 else "negative" for p in preds]
        return sentiments, confidences

    def predict_lstm(self, texts: List[str]) -> Tuple[List[str], List[float]]:
        cleaned = [clean_text_for_tfidf(t) for t in texts]
        dataset = LSTMDataset(cleaned, [0] * len(cleaned), self.lstm_vocab)
        loader = DataLoader(dataset, batch_size=len(texts), shuffle=False)
        inputs, _ = next(iter(loader))
        inputs = inputs.to(self.device)
        with torch.no_grad():
            logits = self.lstm_model(inputs)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = probs.argmax(axis=1)
        confidences = [probs[i][pred] for i, pred in enumerate(preds)]
        sentiments = ["positive" if p == 1 else "negative" for p in preds]
        return sentiments, confidences

    def predict_bert(self, texts: List[str]) -> Tuple[List[str], List[float]]:
        cleaned = [clean_text(t) for t in texts]
        encoding = self.tokenizer(
            cleaned,
            truncation=True,
            padding="max_length",
            max_length=256,
            return_tensors="pt"
        )
        input_ids      = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)
        with torch.no_grad():
            outputs = self.bert_model(input_ids=input_ids, attention_mask=attention_mask)
            probs = torch.softmax(outputs.logits, dim=1).cpu().numpy()
        preds = probs.argmax(axis=1)
        confidences = [float(probs[i][pred]) for i, pred in enumerate(preds)]
        sentiments = ["positive" if p == 1 else "negative" for p in preds]
        return sentiments, confidences

    def predict(self, texts: List[str], model_version: str) -> Tuple[List[str], List[float]]:
        if model_version == "baseline":
            return self.predict_baseline(texts)
        elif model_version == "lstm":
            return self.predict_lstm(texts)
        elif model_version == "bert":
            return self.predict_bert(texts)
        else:
            raise ValueError(f"Unknown model version: {model_version}")