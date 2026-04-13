# tests/test_models.py
import pytest
import torch
import numpy as np
from src.models.lstm import BiLSTMClassifier, Vocabulary


# ── Vocabulary ───────────────────────────────────────────────────────────────

def test_vocabulary_builds_correctly():
    vocab = Vocabulary(min_freq=1)
    vocab.build(["great movie", "terrible movie", "great film"])
    assert "great" in vocab.word2idx
    assert "movie" in vocab.word2idx
    assert len(vocab) > 2


def test_vocabulary_unknown_token():
    vocab = Vocabulary(min_freq=1)
    vocab.build(["great movie"])
    encoded = vocab.encode("great unknown_word_xyz")
    # unknown_word_xyz should map to UNK index (1)
    assert encoded[1] == 1


def test_vocabulary_respects_min_freq():
    vocab = Vocabulary(min_freq=2)
    # "rare" appears once, "common" appears twice
    vocab.build(["common word", "common rare"])
    assert "common" in vocab.word2idx
    assert "rare" not in vocab.word2idx


def test_vocabulary_encode_pads_to_max_length():
    vocab = Vocabulary(min_freq=1)
    vocab.build(["great movie"])
    encoded = vocab.encode("great", max_length=10)
    assert len(encoded) == 10
    # Trailing values should be PAD (0)
    assert encoded[-1] == 0


def test_vocabulary_encode_truncates():
    vocab = Vocabulary(min_freq=1)
    vocab.build(["a b c d e f g h i j"])
    encoded = vocab.encode("a b c d e f g h i j", max_length=5)
    assert len(encoded) == 5


# ── BiLSTMClassifier ─────────────────────────────────────────────────────────

@pytest.fixture
def small_lstm():
    return BiLSTMClassifier(vocab_size=100, embed_dim=16, hidden_size=32, num_layers=2)


def test_lstm_output_shape(small_lstm):
    x = torch.randint(0, 100, (8, 50))  # batch=8, seq_len=50
    logits = small_lstm(x)
    assert logits.shape == torch.Size([8, 2])


def test_lstm_output_is_logits_not_probs(small_lstm):
    # Logits are unbounded — if we accidentally applied softmax inside
    # the model, values would be in [0,1] and sum to 1
    x = torch.randint(0, 100, (4, 50))
    logits = small_lstm(x)
    row_sums = logits.sum(dim=1)
    # Logits should NOT sum to 1.0
    assert not torch.allclose(row_sums, torch.ones(4), atol=1e-3)


def test_lstm_eval_mode_deterministic(small_lstm):
    small_lstm.eval()
    x = torch.randint(0, 100, (2, 30))
    with torch.no_grad():
        out1 = small_lstm(x)
        out2 = small_lstm(x)
    assert torch.allclose(out1, out2)


def test_lstm_train_mode_nondeterministic(small_lstm):
    small_lstm.train()
    x = torch.randint(0, 100, (16, 30))
    out1 = small_lstm(x)
    out2 = small_lstm(x)
    # With dropout, outputs should differ (extremely unlikely to be equal)
    assert not torch.allclose(out1, out2)