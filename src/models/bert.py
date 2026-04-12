import torch
import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import (
    DistilBertForSequenceClassification,
    DistilBertTokenizerFast,
    get_linear_schedule_with_warmup
)
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
from typing import Tuple, Dict
import time

def train_distilbert(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    epochs: int = 3,
    batch_size: int = 32,
    lr: float = 2e-5,
    warmup_ratio: float = 0.1,
    max_length: int = 256
) -> Tuple[DistilBertForSequenceClassification, Dict]:

    from src.data.preprocessor import IMDbDataset, clean_text

    print("\n" + "="*50)
    print("Training: DistilBERT Fine-tuning")
    print("="*50)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

    train_texts = [clean_text(t) for t in train_df["text"]]
    val_texts   = [clean_text(t) for t in val_df["text"]]
    test_texts  = [clean_text(t) for t in test_df["text"]]

    train_ds = IMDbDataset(train_texts, train_df["label"].tolist(), tokenizer, max_length)
    val_ds   = IMDbDataset(val_texts,   val_df["label"].tolist(),   tokenizer, max_length)
    test_ds  = IMDbDataset(test_texts,  test_df["label"].tolist(),  tokenizer, max_length)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=2
    ).to(device)

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    total_steps = len(train_loader) * epochs
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )

    with mlflow.start_run(run_name="distilbert_finetune"):
        mlflow.log_params({
            "model_type": "distilbert-base-uncased",
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "warmup_ratio": warmup_ratio,
            "max_length": max_length,
            "weight_decay": 0.01,
            "total_steps": total_steps,
            "warmup_steps": warmup_steps,
            "train_size": len(train_df),
        })

        best_val_acc = 0.0
        best_model_state = None

        for epoch in range(epochs):
            # ── Train ──
            model.train()
            total_loss, correct, total = 0.0, 0, 0
            for batch in train_loader:
                input_ids      = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels         = batch["labels"].to(device)

                optimizer.zero_grad()
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss
                logits = outputs.logits

                loss.backward()
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()  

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
                for batch in val_loader:
                    input_ids      = batch["input_ids"].to(device)
                    attention_mask = batch["attention_mask"].to(device)
                    labels         = batch["labels"].to(device)

                    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                    val_loss += outputs.loss.item() * labels.size(0)
                    val_correct += (outputs.logits.argmax(dim=1) == labels).sum().item()
                    val_total += labels.size(0)
                    probs = torch.softmax(outputs.logits, dim=1)[:, 1].cpu().numpy()
                    all_probs.extend(probs)

            val_loss_avg = val_loss / val_total
            val_acc      = val_correct / val_total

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

        # ── Test ──
        model.load_state_dict(best_model_state)
        model.eval()
        all_preds, all_labels, all_probs = [], [], []
        with torch.no_grad():
            for batch in test_loader:
                input_ids      = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)

                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                preds = outputs.logits.argmax(dim=1).cpu().numpy()
                probs = torch.softmax(outputs.logits, dim=1)[:, 1].cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(batch["labels"].numpy())
                all_probs.extend(probs)

        test_acc = accuracy_score(all_labels, all_preds)
        test_auc = roc_auc_score(all_labels, all_probs)
        print(classification_report(all_labels, all_preds, target_names=["negative", "positive"]))

        mlflow.log_metrics({"test_accuracy": test_acc, "test_roc_auc": test_auc})
        mlflow.pytorch.log_model(model, artifact_path="model")

        print(f"\nBest Val Acc: {best_val_acc:.4f} | Test Acc: {test_acc:.4f} | Test AUC: {test_auc:.4f}")

    return model, {"test_accuracy": test_acc, "test_roc_auc": test_auc}