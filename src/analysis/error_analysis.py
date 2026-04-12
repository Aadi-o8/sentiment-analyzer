# src/analysis/error_analysis.py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.pipeline import Pipeline
from scipy import stats
from typing import Dict, List, Tuple
import json


# ── Confidence Intervals ─────────────────────────────────────────────────────

def bootstrap_confidence_interval(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    random_state: int = 42
) -> Tuple[float, float, float]:
    """
    Why bootstrap instead of normal approximation?

    Normal approximation (p ± 1.96*sqrt(p(1-p)/n)) assumes the sampling
    distribution is normal. For accuracy near 0.9 with n=25000 that's
    roughly true, but bootstrap makes no distributional assumptions and
    works for ANY metric (AUC, F1, etc.) not just accuracy.

    Procedure:
    1. Resample test set WITH replacement 1000 times
    2. Compute metric on each resample
    3. Take 2.5th and 97.5th percentiles → 95% CI

    Returns: (point_estimate, lower_bound, upper_bound)
    """
    rng = np.random.RandomState(random_state)
    n = len(y_true)
    bootstrap_scores = []

    for _ in range(n_bootstrap):
        indices = rng.randint(0, n, size=n)
        score = metric_fn(y_true[indices], y_pred[indices])
        bootstrap_scores.append(score)

    bootstrap_scores = np.array(bootstrap_scores)
    lower = np.percentile(bootstrap_scores, (1 - ci) / 2 * 100)
    upper = np.percentile(bootstrap_scores, (1 + ci) / 2 * 100)
    point = metric_fn(y_true, y_pred)

    return point, lower, upper


def mcnemar_test(
    y_true: np.ndarray,
    preds_a: np.ndarray,
    preds_b: np.ndarray,
    model_a_name: str,
    model_b_name: str
) -> Dict:
    """
    McNemar's test: are two models' errors statistically different?

    Why not a t-test?
    A t-test compares means of independent samples. Model predictions on
    the same test set are NOT independent — they see the same examples.
    McNemar's test is designed for paired nominal data (correct/incorrect).

    Contingency table:
                        Model B correct | Model B wrong
    Model A correct  |       a          |      b
    Model A wrong    |       c          |      d

    We only care about b and c (where models DISAGREE).
    If b ≈ c, the models make the same errors → no significant difference.
    Test statistic: (|b - c| - 1)^2 / (b + c) ~ chi-squared(1)

    p < 0.05 → the difference in errors is statistically significant.
    """
    # Cases where models disagree
    a_right_b_wrong = np.sum((preds_a == y_true) & (preds_b != y_true))  # b
    a_wrong_b_right = np.sum((preds_a != y_true) & (preds_b == y_true))  # c

    # McNemar's statistic with continuity correction
    b, c = a_right_b_wrong, a_wrong_b_right
    if b + c == 0:
        return {"statistic": 0, "p_value": 1.0, "significant": False}

    statistic = (abs(b - c) - 1) ** 2 / (b + c)
    p_value = 1 - stats.chi2.cdf(statistic, df=1)

    return {
        "comparison": f"{model_a_name} vs {model_b_name}",
        "a_right_b_wrong": int(b),
        "a_wrong_b_right": int(c),
        "statistic": round(statistic, 4),
        "p_value": round(p_value, 6),
        "significant": p_value < 0.05
    }


# ── Prediction Collectors ────────────────────────────────────────────────────

def get_bert_predictions(
    model,
    test_df: pd.DataFrame,
    batch_size: int = 32,
    max_length: int = 256
) -> Tuple[np.ndarray, np.ndarray]:
    """Returns (predictions, probabilities) for the test set."""
    from transformers import DistilBertTokenizerFast
    from src.data.preprocessor import IMDbDataset, clean_text

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

    texts = [clean_text(t) for t in test_df["text"]]
    dataset = IMDbDataset(texts, test_df["label"].tolist(), tokenizer, max_length)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    model.eval()
    all_preds, all_probs = [], []
    with torch.no_grad():
        for batch in loader:
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = outputs.logits.argmax(dim=1).cpu().numpy()
            probs = torch.softmax(outputs.logits, dim=1)[:, 1].cpu().numpy()
            all_preds.extend(preds)
            all_probs.extend(probs)

    return np.array(all_preds), np.array(all_probs)


def get_lstm_predictions(
    model,
    test_df: pd.DataFrame,
    vocab,
    batch_size: int = 64
) -> Tuple[np.ndarray, np.ndarray]:
    from src.data.preprocessor import clean_text_for_tfidf
    from src.models.lstm import LSTMDataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    texts = [clean_text_for_tfidf(t) for t in test_df["text"]]
    dataset = LSTMDataset(texts, test_df["label"].tolist(), vocab)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    model.eval()
    all_preds, all_probs = [], []
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            logits = model(inputs)
            preds = logits.argmax(dim=1).cpu().numpy()
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            all_preds.extend(preds)
            all_probs.extend(probs)

    return np.array(all_preds), np.array(all_probs)


# ── Error Analysis ───────────────────────────────────────────────────────────

def analyze_errors(
    test_df: pd.DataFrame,
    predictions: np.ndarray,
    probabilities: np.ndarray,
    model_name: str,
    n_examples: int = 10
) -> Dict:
    """
    Three things we care about:
    1. High confidence wrong predictions — model is confidently wrong, worst case
    2. Review length vs accuracy — does the model fail on short/long reviews?
    3. Common patterns in errors — any systematic bias?
    """
    df = test_df.copy()
    df["prediction"] = predictions
    df["probability"] = probabilities
    df["correct"] = (df["prediction"] == df["label"]).astype(int)
    df["text_length"] = df["text"].str.split().str.len()
    df["confidence"] = df["probability"].apply(lambda p: max(p, 1 - p))

    errors = df[df["correct"] == 0].copy()

    # High confidence errors (model most wrong)
    high_conf_errors = errors.nlargest(n_examples, "confidence")[
        ["text", "label", "prediction", "confidence"]
    ]

    # Accuracy by review length bucket
    df["length_bucket"] = pd.cut(
        df["text_length"],
        bins=[0, 50, 100, 200, 500, 10000],
        labels=["<50", "50-100", "100-200", "200-500", ">500"]
    )
    length_acc = df.groupby("length_bucket", observed=True)["correct"].agg(["mean", "count"])
    length_acc.columns = ["accuracy", "count"]

    # Overall stats
    overall_acc = df["correct"].mean()
    false_positives = len(errors[errors["label"] == 0])  # predicted pos, actually neg
    false_negatives = len(errors[errors["label"] == 1])  # predicted neg, actually pos

    results = {
        "model": model_name,
        "overall_accuracy": round(overall_acc, 4),
        "total_errors": len(errors),
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "fp_fn_ratio": round(false_positives / max(false_negatives, 1), 3),
        "accuracy_by_length": length_acc.to_dict(),
        "high_confidence_errors": high_conf_errors.to_dict("records")
    }

    return results


# ── Full Analysis Runner ─────────────────────────────────────────────────────

def run_full_analysis(
    test_df: pd.DataFrame,
    baseline_model: Pipeline,
    lstm_model,
    bert_model,
    lstm_vocab,
) -> None:
    from sklearn.metrics import accuracy_score
    from src.data.preprocessor import clean_text_for_tfidf

    print("\n" + "="*50)
    print("ERROR ANALYSIS + STATISTICAL COMPARISON")
    print("="*50)

    y_true = test_df["label"].values

    # Collect all predictions
    print("\nCollecting predictions...")
    baseline_preds = baseline_model.predict(
        [clean_text_for_tfidf(t) for t in test_df["text"]]
    )
    baseline_probs = baseline_model.predict_proba(
        [clean_text_for_tfidf(t) for t in test_df["text"]]
    )[:, 1]

    lstm_preds, lstm_probs = get_lstm_predictions(lstm_model, test_df, lstm_vocab)
    bert_preds, bert_probs = get_bert_predictions(bert_model, test_df)

    # ── Confidence Intervals ──
    print("\n--- 95% Bootstrap Confidence Intervals (n=1000) ---")
    for name, preds in [("TF-IDF+LR", baseline_preds), ("BiLSTM", lstm_preds), ("DistilBERT", bert_preds)]:
        point, lower, upper = bootstrap_confidence_interval(
            y_true, preds, accuracy_score
        )
        print(f"{name:15s}: {point:.4f}  [{lower:.4f}, {upper:.4f}]")

    # ── McNemar's Tests ──
    print("\n--- McNemar's Test (statistical significance of differences) ---")
    comparisons = [
        (baseline_preds, bert_preds, "TF-IDF+LR", "DistilBERT"),
        (lstm_preds, bert_preds, "BiLSTM", "DistilBERT"),
        (baseline_preds, lstm_preds, "TF-IDF+LR", "BiLSTM"),
    ]
    for preds_a, preds_b, name_a, name_b in comparisons:
        result = mcnemar_test(y_true, preds_a, preds_b, name_a, name_b)
        sig = "✓ SIGNIFICANT" if result["significant"] else "✗ not significant"
        print(f"{name_a} vs {name_b}: p={result['p_value']} → {sig}")

    # ── Per-model Error Analysis ──
    print("\n--- Error Analysis by Review Length ---")
    for name, preds, probs in [
        ("TF-IDF+LR", baseline_preds, baseline_probs),
        ("BiLSTM", lstm_preds, lstm_probs),
        ("DistilBERT", bert_preds, bert_probs),
    ]:
        analysis = analyze_errors(test_df, preds, probs, name)
        print(f"\n{name}:")
        print(f"  Total errors: {analysis['total_errors']} | FP: {analysis['false_positives']} | FN: {analysis['false_negatives']}")
        print(f"  Accuracy by length:")
        for bucket, vals in analysis["accuracy_by_length"]["accuracy"].items():
            count = analysis["accuracy_by_length"]["count"][bucket]
            print(f"    {bucket:>8} words: {vals:.4f}  (n={count})")

    print("\nAnalysis complete.")

