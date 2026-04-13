# Sentiment Analysis with Transformers

A production-grade sentiment analysis system that trains and compares three approaches — TF-IDF + Logistic Regression, Bidirectional LSTM, and DistilBERT fine-tuning — on the IMDb movie review dataset. Includes MLflow experiment tracking, a multi-model REST API with rate limiting, and a CI/CD pipeline via GitHub Actions.

---

## Results

| Model | Test Accuracy | Test AUC | 95% Confidence Interval |
|---|---|---|---|
| TF-IDF + Logistic Regression | 89.88% | 96.25% | [89.51%, 90.25%] |
| Bidirectional LSTM | 84.27% | 91.70% | [83.84%, 84.75%] |
| DistilBERT (fine-tuned) | **91.56%** | **97.32%** | [91.21%, 91.90%] |

All differences between models are statistically significant (McNemar's test, p < 0.001, n=25,000).

---

## Key Findings

**TF-IDF + Logistic Regression is length-invariant.** Accuracy holds steady at approximately 90% regardless of review length, because the model treats text as a bag of n-grams with no sequential processing. It captures explicit sentiment vocabulary ("masterpiece", "terrible", "waste of time") effectively and remains a strong, fast baseline.

**Bidirectional LSTM degrades significantly on long reviews.** Accuracy falls from 89% on reviews under 50 words to 76% on reviews over 500 words. This is the vanishing gradient problem in practice: the hidden state loses information from early tokens over long sequences, making it difficult to relate sentiment cues at the start of a review to conclusions at the end.

**DistilBERT peaks at medium review length.** Accuracy reaches 93.7% on reviews between 100 and 200 words, where the model's attention mechanism can relate distant tokens without truncation. Performance drops to 83.3% on reviews over 500 words because inputs are truncated at 256 tokens, discarding the second half of longer reviews. Increasing `max_length` would narrow this gap at the cost of memory and inference speed.

**The margin between TF-IDF+LR and DistilBERT is smaller than expected (~1.7%).** IMDb reviews contain highly explicit sentiment language that n-gram models capture well. DistilBERT's advantage is more pronounced on datasets with implicit or context-dependent sentiment.

---

## Dataset

[IMDb Large Movie Review Dataset](https://huggingface.co/datasets/imdb) via HuggingFace Datasets.

- 25,000 training samples (12,500 positive, 12,500 negative)
- 25,000 test samples (12,500 positive, 12,500 negative)
- Training set is further split: 22,500 train / 2,500 validation (stratified, `random_state=42`)
- Test set is held out until final evaluation only

---

## Quickstart

### Prerequisites

- Python 3.12
- CUDA-capable GPU recommended (tested on NVIDIA RTX 4050, WSL2)
- Git

### Installation

```bash
git clone https://github.com/YOUR_USERNAME/sentiment-analysis.git
cd sentiment-analysis
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

### Train all models

```bash
python train_all.py
```

Trains TF-IDF+LR (~12 seconds), BiLSTM (~4 minutes), and DistilBERT (~25 minutes) sequentially on GPU. All runs are logged to MLflow automatically. Error analysis and statistical comparison are printed at the end.

Approximate GPU memory usage:
- BiLSTM: ~800MB VRAM
- DistilBERT: ~4.5GB VRAM (batch_size=32, max_length=256)

### View experiment results

```bash
mlflow ui --host 0.0.0.0 --port 5000
```

Open `http://localhost:5000` to compare all runs, metrics, and logged artifacts.

### Start the API

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

All three models are loaded into memory at startup. Interactive API documentation is available at `http://localhost:8000/docs`.

### Run tests

```bash
pytest tests/ -v
```

Tests use mocked predictors and run on CPU. No GPU required. Expected runtime under 30 seconds.

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Returns API and model loading status |
| GET | `/models` | Lists all model versions with accuracy, AUC, and descriptions |
| GET | `/models/{version}` | Returns info for a specific model version (`baseline`, `lstm`, `bert`) |
| POST | `/predict` | Single text prediction |
| POST | `/predict/batch` | Batch prediction, up to 32 texts per request |

### Single prediction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "An absolute masterpiece of modern cinema.", "model_version": "bert"}'
```

```json
{
  "text": "An absolute masterpiece of modern cinema.",
  "sentiment": "positive",
  "confidence": 0.9991,
  "model_version": "bert",
  "inference_time_ms": 18.43
}
```

### Batch prediction

```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"texts": ["Loved it.", "Complete waste of time.", "It was decent."], "model_version": "bert"}'
```

```json
{
  "results": [
    {"text": "Loved it.", "sentiment": "positive", "confidence": 0.9973, "model_version": "bert", "inference_time_ms": 7.21},
    {"text": "Complete waste of time.", "sentiment": "negative", "confidence": 0.9988, "model_version": "bert", "inference_time_ms": 7.21},
    {"text": "It was decent.", "sentiment": "positive", "confidence": 0.7142, "model_version": "bert", "inference_time_ms": 7.21}
  ],
  "total_inference_time_ms": 21.63,
  "model_version": "bert"
}
```

Batch requests are significantly more efficient than repeated single requests: a single tokenization pass, a single GPU kernel launch, and no per-sample HTTP overhead.

### Rate limiting

60 requests per minute per IP address, enforced via a sliding window. Exceeding the limit returns HTTP 429 with a `retry_after_seconds` value in the response body.

---

## Model Details

### TF-IDF + Logistic Regression

- Vocabulary: top 50,000 features by term frequency
- N-gram range: unigrams and bigrams
- Sublinear TF scaling (`log(1 + tf)`) to reduce the weight of high-frequency terms
- Solver: SAGA (efficient for large sparse feature matrices)
- Training time: ~12 seconds (CPU)

### Bidirectional LSTM

- Embedding: 128-dimensional, learned from scratch
- Architecture: 2-layer bidirectional LSTM, hidden size 256 per direction
- Dropout: 0.3 between layers and before the classifier
- Gradient clipping: max norm 1.0
- Optimizer: Adam with learning rate 1e-3
- Scheduler: ReduceLROnPlateau (factor 0.5, patience 2 epochs)
- Training time: ~4 minutes (RTX 4050)

### DistilBERT

- Base model: `distilbert-base-uncased` (66M parameters, 6 transformer layers)
- Fine-tuned for 3 epochs on the IMDb training split
- Optimizer: AdamW with weight decay 0.01
- Learning rate: 2e-5 with linear warmup over the first 10% of training steps
- Max sequence length: 256 tokens
- Batch size: 32
- Training time: ~25 minutes (RTX 4050, 6GB VRAM)

---

## CI/CD

Every push to `main` or `dev` and every pull request targeting `main` triggers a GitHub Actions workflow that installs dependencies and runs the full test suite on Ubuntu (CPU). Tests are designed to be infrastructure-independent — all model inference is mocked so no GPU is required in CI.

Badge status is visible in the Actions tab of the repository.

---

## Tech Stack

| Component | Library / Tool |
|---|---|
| Models | scikit-learn, PyTorch, HuggingFace Transformers |
| Experiment tracking | MLflow |
| API | FastAPI, Uvicorn |
| Testing | pytest |
| CI/CD | GitHub Actions |
| Dataset | HuggingFace Datasets (IMDb) |

---

## Hardware

All training was performed on an NVIDIA GeForce RTX 4050 Laptop GPU (6GB VRAM) running under WSL2 on Windows 11.

---

## License

MIT