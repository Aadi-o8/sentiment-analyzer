import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.pipeline import Pipeline
from typing import Tuple, Dict
import time


def build_tfidf_pipeline() -> Pipeline:

    return Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=50000,
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True,
            strip_accents="unicode",
            analyzer="word",
            token_pattern=r"\w{2,}" 
        )),
        ("lr", LogisticRegression(
            C=1.0,
            max_iter=1000,
            solver="saga",
            n_jobs=-1, 
            random_state=42
        ))
    ])


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "report": classification_report(y_true, y_pred, target_names=["negative", "positive"])
    }


def train_baseline(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame
) -> Tuple[Pipeline, Dict]:

    from src.data.preprocessor import clean_text_for_tfidf

    print("\n" + "="*50)
    print("Training Baseline: TF-IDF + Logistic Regression")
    print("="*50)

    train_texts = [clean_text_for_tfidf(t) for t in train_df["text"]]
    val_texts   = [clean_text_for_tfidf(t) for t in val_df["text"]]
    test_texts  = [clean_text_for_tfidf(t) for t in test_df["text"]]

    train_labels = train_df["label"].values
    val_labels   = val_df["label"].values
    test_labels  = test_df["label"].values

    pipeline = build_tfidf_pipeline()

    with mlflow.start_run(run_name="tfidf_lr_baseline"):
        mlflow.log_params({
            "model_type": "tfidf_lr",
            "tfidf_max_features": 50000,
            "tfidf_ngram_range": "1,2",
            "tfidf_sublinear_tf": True,
            "lr_C": 1.0,
            "lr_solver": "saga",
            "train_size": len(train_df),
            "val_size": len(val_df),
        })

        # Train
        start = time.time()
        pipeline.fit(train_texts, train_labels)
        train_time = time.time() - start
        mlflow.log_metric("train_time_seconds", train_time)
        print(f"Training done in {train_time:.1f}s")

        # Val metrics
        val_pred = pipeline.predict(val_texts)
        val_prob = pipeline.predict_proba(val_texts)[:, 1]
        val_metrics = compute_metrics(val_labels, val_pred, val_prob)

        mlflow.log_metrics({
            "val_accuracy": val_metrics["accuracy"],
            "val_roc_auc": val_metrics["roc_auc"],
        })
        print(f"Val Accuracy: {val_metrics['accuracy']:.4f} | Val AUC: {val_metrics['roc_auc']:.4f}")
        print(val_metrics["report"])

        test_pred = pipeline.predict(test_texts)
        test_prob = pipeline.predict_proba(test_texts)[:, 1]
        test_metrics = compute_metrics(test_labels, test_pred, test_prob)

        mlflow.log_metrics({
            "test_accuracy": test_metrics["accuracy"],
            "test_roc_auc": test_metrics["roc_auc"],
        })
        print(f"Test Accuracy: {test_metrics['accuracy']:.4f} | Test AUC: {test_metrics['roc_auc']:.4f}")

        mlflow.sklearn.log_model(pipeline, artifact_path="model")
        print("Model saved to MLflow.")

    return pipeline, test_metrics