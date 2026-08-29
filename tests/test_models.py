"""
test_models.py
==============
Unit tests for model classes and data pipeline.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

# Make src module accessible
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from models import (
    LSTMModel,
    GRUModel,
    BiLSTMModel,
    TransformerModel,
    MODEL_REGISTRY,
    get_model,
)


# ═══════════════════════════════════════════════════════════════════
# Test Constants
# ═══════════════════════════════════════════════════════════════════

BATCH_SIZE = 16
SEQ_LEN = 20
INPUT_DIM_SINGLE = 1
INPUT_DIM_MULTI = 10
HIDDEN_DIM = 32
NUM_LAYERS = 2
OUTPUT_DIM = 1
DROPOUT = 0.2


# ═══════════════════════════════════════════════════════════════════
# Helper Functions
# ═══════════════════════════════════════════════════════════════════

def _make_dummy_input(input_dim: int = INPUT_DIM_SINGLE) -> torch.Tensor:
    """Creates a dummy input tensor for testing."""
    return torch.randn(BATCH_SIZE, SEQ_LEN, input_dim)


# ═══════════════════════════════════════════════════════════════════
# LSTM Tests
# ═══════════════════════════════════════════════════════════════════

class TestLSTMModel:
    """LSTMModel unit tests."""

    def test_output_shape_single_feature(self):
        """Output shape should be correct with single feature input."""
        model = LSTMModel(input_dim=1, hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS)
        out = model(_make_dummy_input(1))
        assert out.shape == (BATCH_SIZE, OUTPUT_DIM)

    def test_output_shape_multi_feature(self):
        """Output shape should be correct with multi-feature input."""
        model = LSTMModel(input_dim=INPUT_DIM_MULTI, hidden_dim=HIDDEN_DIM)
        out = model(_make_dummy_input(INPUT_DIM_MULTI))
        assert out.shape == (BATCH_SIZE, OUTPUT_DIM)

    def test_gradient_flow(self):
        """Gradients should flow during backpropagation."""
        model = LSTMModel(input_dim=1)
        x = _make_dummy_input(1)
        out = model(x)
        loss = out.sum()
        loss.backward()

        for name, param in model.named_parameters():
            assert param.grad is not None, f"{name} gradient is None"
            assert not torch.all(param.grad == 0), f"{name} gradient is zero"

    def test_batch_size_one(self):
        """Single sample batch should work."""
        model = LSTMModel(input_dim=1)
        x = torch.randn(1, SEQ_LEN, 1)
        out = model(x)
        assert out.shape == (1, OUTPUT_DIM)

    def test_different_sequence_length(self):
        """Should work with different sequence lengths."""
        model = LSTMModel(input_dim=1)
        for seq_len in [5, 10, 50, 100]:
            x = torch.randn(BATCH_SIZE, seq_len, 1)
            out = model(x)
            assert out.shape == (BATCH_SIZE, OUTPUT_DIM)


# ═══════════════════════════════════════════════════════════════════
# GRU Tests
# ═══════════════════════════════════════════════════════════════════

class TestGRUModel:
    """GRUModel unit tests."""

    def test_output_shape(self):
        model = GRUModel(input_dim=1, hidden_dim=HIDDEN_DIM)
        out = model(_make_dummy_input(1))
        assert out.shape == (BATCH_SIZE, OUTPUT_DIM)

    def test_output_shape_multi_feature(self):
        model = GRUModel(input_dim=INPUT_DIM_MULTI)
        out = model(_make_dummy_input(INPUT_DIM_MULTI))
        assert out.shape == (BATCH_SIZE, OUTPUT_DIM)

    def test_gradient_flow(self):
        model = GRUModel(input_dim=1)
        x = _make_dummy_input(1)
        loss = model(x).sum()
        loss.backward()
        for name, param in model.named_parameters():
            assert param.grad is not None, f"{name} gradient is None"

    def test_fewer_params_than_lstm(self):
        """GRU should have fewer parameters than LSTM."""
        lstm = LSTMModel(input_dim=1, hidden_dim=HIDDEN_DIM)
        gru = GRUModel(input_dim=1, hidden_dim=HIDDEN_DIM)
        lstm_params = sum(p.numel() for p in lstm.parameters())
        gru_params = sum(p.numel() for p in gru.parameters())
        assert gru_params < lstm_params


# ═══════════════════════════════════════════════════════════════════
# BiLSTM Tests
# ═══════════════════════════════════════════════════════════════════

class TestBiLSTMModel:
    """BiLSTMModel unit tests."""

    def test_output_shape(self):
        model = BiLSTMModel(input_dim=1, hidden_dim=HIDDEN_DIM)
        out = model(_make_dummy_input(1))
        assert out.shape == (BATCH_SIZE, OUTPUT_DIM)

    def test_more_params_than_lstm(self):
        """BiLSTM should have more parameters than unidirectional LSTM."""
        lstm = LSTMModel(input_dim=1, hidden_dim=HIDDEN_DIM)
        bilstm = BiLSTMModel(input_dim=1, hidden_dim=HIDDEN_DIM)
        lstm_params = sum(p.numel() for p in lstm.parameters())
        bilstm_params = sum(p.numel() for p in bilstm.parameters())
        assert bilstm_params > lstm_params

    def test_gradient_flow(self):
        model = BiLSTMModel(input_dim=1)
        x = _make_dummy_input(1)
        loss = model(x).sum()
        loss.backward()
        for name, param in model.named_parameters():
            assert param.grad is not None, f"{name} gradient is None"


# ═══════════════════════════════════════════════════════════════════
# Transformer Tests
# ═══════════════════════════════════════════════════════════════════

class TestTransformerModel:
    """TransformerModel unit tests."""

    def test_output_shape(self):
        model = TransformerModel(input_dim=1, d_model=64, n_heads=4)
        out = model(_make_dummy_input(1))
        assert out.shape == (BATCH_SIZE, OUTPUT_DIM)

    def test_output_shape_multi_feature(self):
        model = TransformerModel(input_dim=INPUT_DIM_MULTI, d_model=64, n_heads=4)
        out = model(_make_dummy_input(INPUT_DIM_MULTI))
        assert out.shape == (BATCH_SIZE, OUTPUT_DIM)

    def test_gradient_flow(self):
        model = TransformerModel(input_dim=1, d_model=64, n_heads=4)
        x = _make_dummy_input(1)
        loss = model(x).sum()
        loss.backward()
        for name, param in model.named_parameters():
            assert param.grad is not None, f"{name} gradient is None"

    def test_different_seq_lengths(self):
        """Transformer should support different sequence lengths."""
        model = TransformerModel(input_dim=1, d_model=64, n_heads=4, max_len=200)
        for seq_len in [5, 20, 50, 100]:
            x = torch.randn(BATCH_SIZE, seq_len, 1)
            out = model(x)
            assert out.shape == (BATCH_SIZE, OUTPUT_DIM)


# ═══════════════════════════════════════════════════════════════════
# Model Registry Tests
# ═══════════════════════════════════════════════════════════════════

class TestModelRegistry:
    """MODEL_REGISTRY and get_model tests."""

    def test_registry_contains_all_models(self):
        expected = {"lstm", "gru", "bilstm", "transformer"}
        assert set(MODEL_REGISTRY.keys()) == expected

    def test_get_model_returns_correct_type(self):
        for name, cls in MODEL_REGISTRY.items():
            if name == "transformer":
                model = get_model(name, input_dim=1, d_model=64, n_heads=4)
            else:
                model = get_model(name, input_dim=1)
            assert isinstance(model, cls)
            assert isinstance(model, nn.Module)

    def test_get_model_invalid_name(self):
        with pytest.raises((KeyError, ValueError)):
            get_model("nonexistent_model")


# ═══════════════════════════════════════════════════════════════════
# Determinism Test
# ═══════════════════════════════════════════════════════════════════

class TestDeterminism:
    """Reproducibility test with seed."""

    def test_reproducibility(self):
        """Same seed should produce same result."""
        torch.manual_seed(42)
        x1 = _make_dummy_input(1)
        model1 = LSTMModel(input_dim=1, hidden_dim=HIDDEN_DIM)
        out1 = model1(x1)

        torch.manual_seed(42)
        x2 = _make_dummy_input(1)
        model2 = LSTMModel(input_dim=1, hidden_dim=HIDDEN_DIM)
        out2 = model2(x2)

        assert torch.allclose(out1, out2, atol=1e-6)


# ═══════════════════════════════════════════════════════════════════
# Dropout / Eval Mode Test
# ═══════════════════════════════════════════════════════════════════

class TestDropoutBehavior:
    """Different behavior of Dropout in train/eval modes."""

    def test_eval_mode_deterministic(self):
        """Same input should produce same output in eval mode."""
        model = LSTMModel(input_dim=1, dropout=0.5)
        model.eval()
        x = _make_dummy_input(1)

        with torch.no_grad():
            out1 = model(x)
            out2 = model(x)

        assert torch.allclose(out1, out2)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
