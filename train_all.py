import mlflow
from src.data.loader import load_imdb_raw
from src.data.preprocessor import create_splits
from src.models.baseline import train_baseline
from src.models.lstm import train_lstm
from src.models.bert import train_distilbert

mlflow.set_experiment("sentiment-analysis")

train_df, test_df = load_imdb_raw()
train_df, val_df, test_df = create_splits(train_df, test_df)

results = {}

# 1. Baseline
baseline_model, baseline_metrics = train_baseline(train_df, val_df, test_df)
results["TF-IDF + LR"] = baseline_metrics

# 2. BiLSTM
lstm_model, lstm_metrics = train_lstm(train_df, val_df, test_df)
results["BiLSTM"] = lstm_metrics

# 3. DistilBERT
bert_model, bert_metrics = train_distilbert(train_df, val_df, test_df)
results["DistilBERT"] = bert_metrics

# Summary
print("\n" + "="*50)
print("FINAL RESULTS COMPARISON")
print("="*50)
for model_name, metrics in results.items():
    print(f"{model_name:20s} | Acc: {metrics['test_accuracy']:.4f} | AUC: {metrics['test_roc_auc']:.4f}")