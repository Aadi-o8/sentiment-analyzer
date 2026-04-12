import torch
import torch.nn as nn
import mlflow
import mlflow.pytorch
import numpy as np
from torch.utils.data import DataLoader, Dataset
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import accuracy_score, roc_auc_score
from typing import Tuple, Dict
import time
import pandas as pd


class Vocabulary:

    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"

    def __init__(self, min_freq: int = 2):
        self.min_freq = min_freq
        self.word2idx = {self.PAD_TOKEN: 0, self.UNK_TOKEN: 1}
        self.idx2word = {0: self.PAD_TOKEN, 1: self.UNK_TOKEN}

    def build(self, texts: list[str]):
        from collections import Counter
        counter = Counter()
        for text in texts:
            counter.update(text.lower().split())

        for word, freq in counter.items():
            if freq >= self.min_freq and word not in self.word2idx:
                idx = len(self.word2idx)
                self.word2idx[word] = idx
                self.idx2word[idx] = word

        print(f"Vocabulary size: {len(self.word2idx)}")

    def encode(self, text: str, max_length: int = 256) -> list[int]:
        tokens = text.lower().split()[:max_length]
        ids = [self.word2idx.get(t, 1) for t in tokens]  # 1 = UNK
        ids += [0] * (max_length - len(ids))
        return ids

    def __len__(self):
        return len(self.word2idx)

class LSTMDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], vocab: Vocabulary, max_length: int = 256):
        self.inputs = torch.tensor(
            [vocab.encode(t, max_length) for t in texts], dtype=torch.long
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.inputs[idx], self.labels[idx]

class BiLSTMClassifier(nn.Module):

    def __init__(self, vocab_size: int, embed_dim: int = 128,
                 hidden_size: int = 256, num_layers: int = 2,
                 dropout: float = 0.3, num_classes: int = 2):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(2 * hidden_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embedded = self.dropout(self.embedding(x))
        output, (hidden, _) = self.lstm(embedded)
        forward_hidden  = hidden[-2, :, :]
        backward_hidden = hidden[-1, :, :] 
        combined = torch.cat([forward_hidden, backward_hidden], dim=1)
        return self.classifier(self.dropout(combined))


def train_lstm(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    epochs: int = 5,
    batch_size: int = 64,
    lr: float = 1e-3
) -> Tuple[BiLSTMClassifier, Dict]:

    from src.data.preprocessor import clean_text_for_tfidf

    print("\n" + "="*50)
    print("Training: Bidirectional LSTM")
    print("="*50)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_texts = [clean_text_for_tfidf(t) for t in train_df["text"]]
    val_texts   = [clean_text_for_tfidf(t) for t in val_df["text"]]
    test_texts  = [clean_text_for_tfidf(t) for t in test_df["text"]]

    vocab = Vocabulary(min_freq=2)
    vocab.build(train_texts)

    train_ds = LSTMDataset(train_texts, train_df["label"].tolist(), vocab)
    val_ds   = LSTMDataset(val_texts,   val_df["label"].tolist(),   vocab)
    test_ds  = LSTMDataset(test_texts,  test_df["label"].tolist(),  vocab)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    model = BiLSTMClassifier(vocab_size=len(vocab)).to(device)
    optimizer = Adam(model.parameters(), lr=lr)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    criterion = nn.CrossEntropyLoss()

    with mlflow.start_run(run_name="bilstm"):
        mlflow.log_params({
            "model_type": "bilstm",
            "vocab_size": len(vocab),
            "embed_dim": 128,
            "hidden_size": 256,
            "num_layers": 2,
            "dropout": 0.3,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "train_size": len(train_df),
        })

        best_val_acc = 0.0
        best_model_state = None

        for epoch in range(epochs):
            # ── Train ──
            model.train()
            total_loss, correct, total = 0.0, 0, 0
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()
                logits = model(inputs)
                loss = criterion(logits, labels)
                loss.backward()
                # Gradient clipping to prevent exploding gradients
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                total_loss += loss.item() * labels.size(0)
                correct += (logits.argmax(dim=1) == labels).sum().item()
                total += labels.size(0)

            train_loss = total_loss / total
            train_acc  = correct / total

            # ── Validate ──
            model.eval()
            val_loss, val_correct, val_total = 0.0, 0, 0
            all_probs = []
            with torch.no_grad():
                for inputs, labels in val_loader:
                    inputs, labels = inputs.to(device), labels.to(device)
                    logits = model(inputs)
                    loss = criterion(logits, labels)
                    val_loss += loss.item() * labels.size(0)
                    val_correct += (logits.argmax(dim=1) == labels).sum().item()
                    val_total += labels.size(0)
                    probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
                    all_probs.extend(probs)

            val_loss_avg = val_loss / val_total
            val_acc      = val_correct / val_total
            scheduler.step(val_loss_avg)

            # Save best model weights (based on val accuracy)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

            mlflow.log_metrics({
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "val_loss": val_loss_avg,
                "val_accuracy": val_acc,
            }, step=epoch)

            print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | Val Loss: {val_loss_avg:.4f} | Val Acc: {val_acc:.4f}")

        # ── Test with best model ──
        model.load_state_dict(best_model_state)
        model.eval()
        all_preds, all_labels, all_probs = [], [], []
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs = inputs.to(device)
                logits = model(inputs)
                preds = logits.argmax(dim=1).cpu().numpy()
                probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(labels.numpy())
                all_probs.extend(probs)

        test_acc = accuracy_score(all_labels, all_preds)
        test_auc = roc_auc_score(all_labels, all_probs)
        mlflow.log_metrics({"test_accuracy": test_acc, "test_roc_auc": test_auc})
        mlflow.pytorch.log_model(model, artifact_path="model")

        print(f"\nBest Val Acc: {best_val_acc:.4f} | Test Acc: {test_acc:.4f} | Test AUC: {test_auc:.4f}")

    return model, {"test_accuracy": test_acc, "test_roc_auc": test_auc}, vocab