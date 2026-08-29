"""
Stock Price Prediction Models using PyTorch.

This module contains various neural network architectures for time series forecasting,
including LSTM, GRU, BiLSTM, and Transformer models.
"""

import torch
import torch.nn as nn
from typing import Dict, Type, Any

class LSTMModel(nn.Module):
    """
    Long Short-Term Memory (LSTM) model for time series prediction.

    Parameters
    ----------
    input_dim : int, optional
        Number of input features per timestep. Default is 1.
    hidden_dim : int, optional
        Number of hidden units in the LSTM layers. Default is 32.
    num_layers : int, optional
        Number of LSTM layers. Default is 2.
    output_dim : int, optional
        Dimension of the output. Default is 1.
    dropout : float, optional
        Dropout probability. Default is 0.2.
    """
    def __init__(self, input_dim: int = 1, hidden_dim: int = 32, num_layers: int = 2, output_dim: int = 1, dropout: float = 0.2):
        super(LSTMModel, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # LSTM katmanı (batch_first=True ile batch boyutu ilk sırada)
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        
        # Dropout ve tam bağlı katman
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the LSTM model.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, seq_len, input_dim).

        Returns
        -------
        torch.Tensor
            Output tensor of shape (batch_size, output_dim).
        """
        batch_size = x.size(0)
        device = x.device
        
        # Başlangıç gizli ve hücre durumlarını sıfır olarak başlat
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim).to(device)
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim).to(device)
        
        # LSTM ileri geçiş
        out, _ = self.lstm(x, (h0, c0))
        
        # Son zaman adımındaki çıktıyı al
        out = out[:, -1, :]
        
        # Dropout ve çıktı katmanı
        out = self.dropout(out)
        out = self.fc(out)
        
        return out


class GRUModel(nn.Module):
    """
    Gated Recurrent Unit (GRU) model for time series prediction.

    Parameters
    ----------
    input_dim : int, optional
        Number of input features per timestep. Default is 1.
    hidden_dim : int, optional
        Number of hidden units in the GRU layers. Default is 32.
    num_layers : int, optional
        Number of GRU layers. Default is 2.
    output_dim : int, optional
        Dimension of the output. Default is 1.
    dropout : float, optional
        Dropout probability. Default is 0.2.
    """
    def __init__(self, input_dim: int = 1, hidden_dim: int = 32, num_layers: int = 2, output_dim: int = 1, dropout: float = 0.2):
        super(GRUModel, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # GRU katmanı
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        
        # Dropout ve tam bağlı katman
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the GRU model.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, seq_len, input_dim).

        Returns
        -------
        torch.Tensor
            Output tensor of shape (batch_size, output_dim).
        """
        batch_size = x.size(0)
        device = x.device
        
        # Başlangıç gizli durumunu sıfır olarak başlat
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim).to(device)
        
        # GRU ileri geçiş
        out, _ = self.gru(x, h0)
        
        # Son zaman adımını al
        out = out[:, -1, :]
        
        # Dropout ve çıktı
        out = self.dropout(out)
        out = self.fc(out)
        
        return out


class BiLSTMModel(nn.Module):
    """
    Bidirectional Long Short-Term Memory (BiLSTM) model.

    Parameters
    ----------
    input_dim : int, optional
        Number of input features per timestep. Default is 1.
    hidden_dim : int, optional
        Number of hidden units in each direction. Default is 32.
    num_layers : int, optional
        Number of LSTM layers. Default is 2.
    output_dim : int, optional
        Dimension of the output. Default is 1.
    dropout : float, optional
        Dropout probability. Default is 0.2.
    """
    def __init__(self, input_dim: int = 1, hidden_dim: int = 32, num_layers: int = 2, output_dim: int = 1, dropout: float = 0.2):
        super(BiLSTMModel, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # İki yönlü LSTM (bidirectional=True)
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0.0, bidirectional=True)
        
        # Çıktı boyutu iki katına çıkar (ileri ve geri yönler için)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the BiLSTM model.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, seq_len, input_dim).

        Returns
        -------
        torch.Tensor
            Output tensor of shape (batch_size, output_dim).
        """
        batch_size = x.size(0)
        device = x.device
        
        # Yön sayısı 2 olduğu için h0 ve c0 boyutlarını ayarla
        h0 = torch.zeros(self.num_layers * 2, batch_size, self.hidden_dim).to(device)
        c0 = torch.zeros(self.num_layers * 2, batch_size, self.hidden_dim).to(device)
        
        # LSTM ileri geçiş
        out, _ = self.lstm(x, (h0, c0))
        
        # Son zaman adımını al
        out = out[:, -1, :]
        
        out = self.dropout(out)
        out = self.fc(out)
        
        return out


class TransformerModel(nn.Module):
    """
    Transformer-based model for time series forecasting.

    Parameters
    ----------
    input_dim : int, optional
        Number of input features. Default is 1.
    d_model : int, optional
        Dimension of the transformer representation. Default is 64.
    n_heads : int, optional
        Number of attention heads. Default is 4.
    num_layers : int, optional
        Number of transformer encoder layers. Default is 2.
    output_dim : int, optional
        Dimension of the output. Default is 1.
    dropout : float, optional
        Dropout probability. Default is 0.2.
    max_len : int, optional
        Maximum sequence length for positional encoding. Default is 500.
    """
    def __init__(self, input_dim: int = 1, d_model: int = 64, n_heads: int = 4, num_layers: int = 2, output_dim: int = 1, dropout: float = 0.2, max_len: int = 500):
        super(TransformerModel, self).__init__()
        
        # Girdi projeksiyonu: Giriş boyutunu d_model'e eşle
        self.input_proj = nn.Linear(input_dim, d_model)
        
        # Öğrenilebilir konumsal kodlama (Positional Encoding)
        self.pos_encoder = nn.Parameter(torch.randn(1, max_len, d_model))
        
        # Transformer Encoder Katmanı (batch_first=True gerekli)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4, dropout=dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the Transformer model.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, seq_len, input_dim).

        Returns
        -------
        torch.Tensor
            Output tensor of shape (batch_size, output_dim).
        """
        seq_len = x.size(1)
        
        # Girdiyi yansıt
        x = self.input_proj(x)
        
        # Konumsal kodlamayı ekle (ilgili dizi uzunluğu kadar)
        x = x + self.pos_encoder[:, :seq_len, :]
        
        # Transformer üzerinden geçir
        x = self.transformer_encoder(x)
        
        # Global ortalama havuzlama (mean pooling)
        x = x.mean(dim=1)
        
        # Dropout ve tam bağlı katman
        x = self.dropout(x)
        x = self.fc(x)
        
        return x


# Model kayıt defteri
MODEL_REGISTRY: Dict[str, Type[nn.Module]] = {
    'lstm': LSTMModel,
    'gru': GRUModel,
    'bilstm': BiLSTMModel,
    'transformer': TransformerModel
}

def get_model(name: str, **kwargs: Any) -> nn.Module:
    """
    Factory function to instantiate models by name.

    Parameters
    ----------
    name : str
        Name of the model to instantiate ('lstm', 'gru', 'bilstm', 'transformer').
    **kwargs : Any
        Additional keyword arguments to pass to the model constructor.

    Returns
    -------
    nn.Module
        The instantiated model.

    Raises
    ------
    ValueError
        If the model name is not found in the registry.
    """
    if name.lower() not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model name: {name}. Available models: {list(MODEL_REGISTRY.keys())}")
    
    return MODEL_REGISTRY[name.lower()](**kwargs)


if __name__ == '__main__':
    # Test parametreleri
    batch_size = 16
    seq_len = 20
    input_dim = 1
    
    # Sahte girdi tensörü oluştur (batch, seq, feat)
    dummy_input = torch.randn(batch_size, seq_len, input_dim)
    print(f"Input shape: {dummy_input.shape}\n")
    
    for model_name in MODEL_REGISTRY.keys():
        print(f"--- Testing {model_name.upper()} Model ---")
        
        # Modeli yarat
        model = get_model(model_name, input_dim=input_dim)
        
        # Toplam parametre sayısını hesapla
        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        # İleri geçiş
        output = model(dummy_input)
        
        print(f"Output shape: {output.shape}")
        print(f"Total trainable parameters: {total_params}\n")
