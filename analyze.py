# analyze.py
import mlflow
import mlflow.sklearn
import mlflow.pytorch
import pandas as pd
from src.data.loader import load_imdb_raw
from src.data.preprocessor import create_splits
from src.models.lstm import BiLSTMClassifier, Vocabulary
from src.data.preprocessor import clean_text_for_tfidf
from src.analysis.error_analysis import run_full_analysis

# Reload data with same splits
train_df, test_df = load_imdb_raw()
train_df, val_df, test_df = create_splits(train_df, test_df)

# Load models from MLflow
client = mlflow.tracking.MlflowClient()
experiment = client.get_experiment_by_name("sentiment-analysis")
runs = client.search_runs(experiment.experiment_id, order_by=["start_time ASC"])

# Map run names to run IDs
run_map = {r.data.tags.get("mlflow.runName"): r.info.run_id for r in runs}
print("Found runs:", list(run_map.keys()))

baseline_model = mlflow.sklearn.load_model(f"runs:/{run_map['tfidf_lr_baseline']}/model")
lstm_model     = mlflow.pytorch.load_model(f"runs:/{run_map['bilstm']}/model")
bert_model     = mlflow.pytorch.load_model(f"runs:/{run_map['distilbert_finetune']}/model")

# Rebuild vocab (must match training — same data, same random_state)
train_texts = [clean_text_for_tfidf(t) for t in train_df["text"]]
lstm_vocab = Vocabulary(min_freq=2)
lstm_vocab.build(train_texts)

run_full_analysis(test_df, baseline_model, lstm_model, bert_model, lstm_vocab)