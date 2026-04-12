import re
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from transformers import DistilBertTokenizerFast
from typing import Tuple, Dict, List
import torch
from torch.utils.data import Dataset


def clean_text(text: str) -> str:

    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_text_for_tfidf(text: str) -> str:

    text = clean_text(text)
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def create_splits(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    val_size: float = 0.1,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:

    train_split, val_split = train_test_split(
        train_df,
        test_size=val_size,
        random_state=random_state,
        stratify=train_df["label"]
    )

    train_split = train_split.reset_index(drop=True)
    val_split = val_split.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    print(f"Split sizes → Train: {len(train_split)} | Val: {len(val_split)} | Test: {len(test_df)}")
    return train_split, val_split, test_df


class IMDbDataset(Dataset):

    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_length: int = 256):
        self.texts = texts
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        encoding = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": self.labels[idx]
        }


def prepare_bert_datasets(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    max_length: int = 256
) -> Tuple[IMDbDataset, IMDbDataset, IMDbDataset]:

    tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
    train_texts = [clean_text(t) for t in train_df["text"].tolist()]
    val_texts   = [clean_text(t) for t in val_df["text"].tolist()]
    test_texts  = [clean_text(t) for t in test_df["text"].tolist()]

    train_dataset = IMDbDataset(train_texts, train_df["label"].tolist(), tokenizer, max_length)
    val_dataset   = IMDbDataset(val_texts,   val_df["label"].tolist(),   tokenizer, max_length)
    test_dataset  = IMDbDataset(test_texts,  test_df["label"].tolist(),  tokenizer, max_length)

    return train_dataset, val_dataset, test_dataset