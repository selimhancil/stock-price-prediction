"""
test_models.py
==============
Model sınıfları ve veri pipeline'ı için birim testleri.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

# src modülünü erişilebilir yap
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
# Test Sabitleri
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
# Yardımcı Fonksiyonlar
# ═══════════════════════════════════════════════════════════════════

def _make_dummy_input(input_dim: int = INPUT_DIM_SINGLE) -> torch.Tensor:
    """Test için dummy girdi tensörü oluşturur."""
    return torch.randn(BATCH_SIZE, SEQ_LEN, input_dim)


# ═══════════════════════════════════════════════════════════════════
# LSTM Testleri
# ═══════════════════════════════════════════════════════════════════

class TestLSTMModel:
    """LSTMModel birim testleri."""

    def test_output_shape_single_feature(self):
        """Tek özellikli girdi ile çıktı şekli doğru olmalı."""
        model = LSTMModel(input_dim=1, hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS)
        out = model(_make_dummy_input(1))
        assert out.shape == (BATCH_SIZE, OUTPUT_DIM)

    def test_output_shape_multi_feature(self):
        """Çoklu özellikli girdi ile çıktı şekli doğru olmalı."""
        model = LSTMModel(input_dim=INPUT_DIM_MULTI, hidden_dim=HIDDEN_DIM)
        out = model(_make_dummy_input(INPUT_DIM_MULTI))
        assert out.shape == (BATCH_SIZE, OUTPUT_DIM)

    def test_gradient_flow(self):
        """Geri yayılım sırasında gradyanlar akmalı."""
        model = LSTMModel(input_dim=1)
        x = _make_dummy_input(1)
        out = model(x)
        loss = out.sum()
        loss.backward()

        for name, param in model.named_parameters():
            assert param.grad is not None, f"{name} gradyanı None"
            assert not torch.all(param.grad == 0), f"{name} gradyanı sıfır"

    def test_batch_size_one(self):
        """Tek örnekli batch çalışmalı."""
        model = LSTMModel(input_dim=1)
        x = torch.randn(1, SEQ_LEN, 1)
        out = model(x)
        assert out.shape == (1, OUTPUT_DIM)

    def test_different_sequence_length(self):
        """Farklı sekans uzunlukları ile çalışmalı."""
        model = LSTMModel(input_dim=1)
        for seq_len in [5, 10, 50, 100]:
            x = torch.randn(BATCH_SIZE, seq_len, 1)
            out = model(x)
            assert out.shape == (BATCH_SIZE, OUTPUT_DIM)


# ═══════════════════════════════════════════════════════════════════
# GRU Testleri
# ═══════════════════════════════════════════════════════════════════

class TestGRUModel:
    """GRUModel birim testleri."""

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
            assert param.grad is not None, f"{name} gradyanı None"

    def test_fewer_params_than_lstm(self):
        """GRU, LSTM'den daha az parametreye sahip olmalı."""
        lstm = LSTMModel(input_dim=1, hidden_dim=HIDDEN_DIM)
        gru = GRUModel(input_dim=1, hidden_dim=HIDDEN_DIM)
        lstm_params = sum(p.numel() for p in lstm.parameters())
        gru_params = sum(p.numel() for p in gru.parameters())
        assert gru_params < lstm_params


# ═══════════════════════════════════════════════════════════════════
# BiLSTM Testleri
# ═══════════════════════════════════════════════════════════════════

class TestBiLSTMModel:
    """BiLSTMModel birim testleri."""

    def test_output_shape(self):
        model = BiLSTMModel(input_dim=1, hidden_dim=HIDDEN_DIM)
        out = model(_make_dummy_input(1))
        assert out.shape == (BATCH_SIZE, OUTPUT_DIM)

    def test_more_params_than_lstm(self):
        """BiLSTM, tek yönlü LSTM'den daha fazla parametreye sahip olmalı."""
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
            assert param.grad is not None, f"{name} gradyanı None"


# ═══════════════════════════════════════════════════════════════════
# Transformer Testleri
# ═══════════════════════════════════════════════════════════════════

class TestTransformerModel:
    """TransformerModel birim testleri."""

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
            assert param.grad is not None, f"{name} gradyanı None"

    def test_different_seq_lengths(self):
        """Transformer farklı sekans uzunluklarını desteklemeli."""
        model = TransformerModel(input_dim=1, d_model=64, n_heads=4, max_len=200)
        for seq_len in [5, 20, 50, 100]:
            x = torch.randn(BATCH_SIZE, seq_len, 1)
            out = model(x)
            assert out.shape == (BATCH_SIZE, OUTPUT_DIM)


# ═══════════════════════════════════════════════════════════════════
# Model Registry Testleri
# ═══════════════════════════════════════════════════════════════════

class TestModelRegistry:
    """MODEL_REGISTRY ve get_model testleri."""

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
# Determinizm Testi
# ═══════════════════════════════════════════════════════════════════

class TestDeterminism:
    """Seed ile tekrarlanabilirlik testi."""

    def test_reproducibility(self):
        """Aynı seed ile aynı sonuç üretilmeli."""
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
# Dropout / Eval Mode Testi
# ═══════════════════════════════════════════════════════════════════

class TestDropoutBehavior:
    """Dropout'un train/eval modlarında farklı davranışı."""

    def test_eval_mode_deterministic(self):
        """Eval modunda aynı girdi aynı çıktıyı üretmeli."""
        model = LSTMModel(input_dim=1, dropout=0.5)
        model.eval()
        x = _make_dummy_input(1)

        with torch.no_grad():
            out1 = model(x)
            out2 = model(x)

        assert torch.allclose(out1, out2)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
