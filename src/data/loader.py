# src/data/loader.py
from datasets import load_dataset
from typing import Tuple
import pandas as pd


def load_imdb_raw() -> Tuple[pd.DataFrame, pd.DataFrame]:
    # """
    # Load IMDb dataset from HuggingFace Hub.
    # Returns (train_df, test_df) as pandas DataFrames.
    
    # IMDb structure:
    #   - 25,000 train samples (12,500 pos, 12,500 neg)
    #   - 25,000 test samples  (12,500 pos, 12,500 neg)
    #   - label: 0 = negative, 1 = positive
    # """
    print("Loading IMDb dataset from HuggingFace...")
    dataset = load_dataset("imdb")

    train_df = pd.DataFrame({
        "text": dataset["train"]["text"],
        "label": dataset["train"]["label"]
    })
    test_df = pd.DataFrame({
        "text": dataset["test"]["text"],
        "label": dataset["test"]["label"]
    })

    print(f"Train size: {len(train_df)} | Test size: {len(test_df)}")
    print(f"Label distribution (train):\n{train_df['label'].value_counts()}")

    return train_df, test_df