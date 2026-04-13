# tests/test_data.py
import pytest
import pandas as pd
import torch
from src.data.preprocessor import (
    clean_text,
    clean_text_for_tfidf,
    create_splits,
    IMDbDataset
)
from transformers import DistilBertTokenizerFast


# ── clean_text ───────────────────────────────────────────────────────────────

def test_clean_text_removes_html():
    raw = "Great film!<br />Really loved it.<br/>"
    cleaned = clean_text(raw)
    assert "<br" not in cleaned
    assert "Great film!" in cleaned


def test_clean_text_normalizes_whitespace():
    raw = "good    movie   with   lots   of   spaces"
    cleaned = clean_text(raw)
    assert "  " not in cleaned


def test_clean_text_preserves_punctuation():
    # BERT needs punctuation so we must not strip it in light cleaning
    raw = "Wasn't good, but wasn't terrible either."
    cleaned = clean_text(raw)
    assert "," in cleaned
    assert "." in cleaned


def test_clean_text_for_tfidf_lowercases():
    raw = "GREAT Movie LOVED It"
    cleaned = clean_text_for_tfidf(raw)
    assert cleaned == cleaned.lower()


def test_clean_text_for_tfidf_removes_punctuation():
    raw = "great! movie. loved, it;"
    cleaned = clean_text_for_tfidf(raw)
    assert "!" not in cleaned
    assert "." not in cleaned


def test_clean_text_for_tfidf_removes_html():
    raw = "Great film!<br />Loved it."
    cleaned = clean_text_for_tfidf(raw)
    assert "<br" not in cleaned


# ── create_splits ────────────────────────────────────────────────────────────

@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "text": [f"review {i}" for i in range(100)],
        "label": [i % 2 for i in range(100)]  # perfectly balanced
    })


def test_create_splits_sizes(sample_df):
    test_df = pd.DataFrame({
        "text": [f"test review {i}" for i in range(50)],
        "label": [i % 2 for i in range(50)]
    })
    train, val, test = create_splits(sample_df, test_df, val_size=0.1)
    assert len(train) == 90
    assert len(val) == 10
    assert len(test) == 50


def test_create_splits_no_overlap(sample_df):
    test_df = pd.DataFrame({
        "text": [f"test review {i}" for i in range(50)],
        "label": [i % 2 for i in range(50)]
    })
    train, val, _ = create_splits(sample_df, test_df, val_size=0.1)
    train_texts = set(train["text"])
    val_texts = set(val["text"])
    assert len(train_texts & val_texts) == 0  # no overlap


def test_create_splits_label_balance(sample_df):
    test_df = pd.DataFrame({
        "text": [f"test review {i}" for i in range(50)],
        "label": [i % 2 for i in range(50)]
    })
    train, val, _ = create_splits(sample_df, test_df, val_size=0.1)
    # stratify should preserve ~50/50 balance
    val_balance = val["label"].value_counts(normalize=True)
    assert abs(val_balance[0] - 0.5) < 0.1


# ── IMDbDataset ──────────────────────────────────────────────────────────────

@pytest.fixture
def tokenizer():
    return DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")


def test_imdb_dataset_length(tokenizer):
    texts  = ["great movie", "terrible film", "it was okay"]
    labels = [1, 0, 1]
    ds = IMDbDataset(texts, labels, tokenizer, max_length=64)
    assert len(ds) == 3


def test_imdb_dataset_output_shapes(tokenizer):
    texts  = ["great movie", "terrible film"]
    labels = [1, 0]
    ds = IMDbDataset(texts, labels, tokenizer, max_length=64)
    item = ds[0]
    assert item["input_ids"].shape == torch.Size([64])
    assert item["attention_mask"].shape == torch.Size([64])
    assert item["labels"].shape == torch.Size([])


def test_imdb_dataset_label_values(tokenizer):
    texts  = ["great movie", "terrible film"]
    labels = [1, 0]
    ds = IMDbDataset(texts, labels, tokenizer, max_length=64)
    assert ds[0]["labels"].item() == 1
    assert ds[1]["labels"].item() == 0