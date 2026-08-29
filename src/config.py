"""
config.py
=========
Central configuration module for the stock price prediction project.
Consolidates all hyperparameters in a dataclass structure, detects the hardware
acceleration device (CUDA > MPS > CPU), and manages project directories.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Tuple

import torch

# ---------------------------------------------------------------------------
# Project Directory Constants
# ---------------------------------------------------------------------------
# The parent directory of the src/ folder is the main project root directory.
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Data, results, and model checkpoint directories
DATA_DIR: Path = PROJECT_ROOT / "data"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
CHECKPOINT_DIR: Path = PROJECT_ROOT / "checkpoints"

# Ensure directories are automatically created when the module is imported
for _directory in (DATA_DIR, RESULTS_DIR, CHECKPOINT_DIR):
    _directory.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Device Detection Function
# ---------------------------------------------------------------------------
def get_device() -> torch.device:
    """
    Detects the highest performing available computational device.
    Priority hierarchy: CUDA (NVIDIA GPU) > MPS (Apple Silicon GPU) > CPU.

    Returns
    -------
    torch.device
        PyTorch device object to be used for computations.

    Examples
    --------
    >>> device = get_device()
    >>> print(device.type)
    'mps'  # On Apple Silicon Mac
    """
    # 1. Check for NVIDIA CUDA GPU
    if torch.cuda.is_available():
        return torch.device("cuda")

    # 2. Check for Apple Silicon MPS (Metal Performance Shaders)
    if (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
        and torch.backends.mps.is_built()
    ):
        return torch.device("mps")

    # 3. Use CPU if no hardware acceleration is available
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Central Configuration Dataclass
# ---------------------------------------------------------------------------
@dataclass
class Config:
    """
    Central configuration class containing all hyperparameters for training,
    data preprocessing, and evaluation processes of stock prediction models.

    Parameters
    ----------
    ticker : str, default='AMZN'
        Stock symbol to predict.
    period : str, default='10y'
        Historical data range to download via Yahoo Finance.
    lookback : int, default=20
        Time series window size (sliding window step).
    train_ratio : float, default=0.70
        Training dataset ratio (70%).
    val_ratio : float, default=0.15
        Validation dataset ratio (15%).
    test_ratio : float, default=0.15
        Test dataset ratio (15%).
    batch_size : int, default=64
        Mini-batch size to use during training.
    hidden_dim : int, default=32
        Hidden state size in RNN / LSTM / GRU layers.
    num_layers : int, default=2
        Number of stacked recurrent layers.
    dropout : float, default=0.2
        Dropout rate between layers.
    epochs : int, default=100
        Maximum number of training epochs.
    learning_rate : float, default=0.001
        Learning rate for the optimization algorithm.
    patience : int, default=15
        Patience duration for early stopping (number of epochs).
    max_grad_norm : float, default=1.0
        Maximum gradient clipping threshold to prevent gradient explosion.
    feature_range : tuple of (float, float), default=(-1.0, 1.0)
        MinMaxScaler normalization range.
    use_features : bool, default=True
        Multi-feature mode active/inactive flag.
    seed : int, default=42
        Randomness seed for reproducibility.
    n_heads : int, default=4
        Number of multi-attention heads for Transformer models.
    d_model : int, default=64
        Embedding/hidden dimension for Transformer models.
    """

    # Data download and split parameters
    ticker: str = "AMZN"
    period: str = "10y"
    lookback: int = 20
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    feature_range: Tuple[float, float] = (-1.0, 1.0)
    use_features: bool = True

    # General model architecture parameters
    hidden_dim: int = 32
    num_layers: int = 2
    dropout: float = 0.2

    # Transformer specific parameters
    n_heads: int = 4
    d_model: int = 64

    # Training and optimization parameters
    batch_size: int = 64
    epochs: int = 100
    learning_rate: float = 0.001
    patience: int = 15
    max_grad_norm: float = 1.0
    seed: int = 42

    def __post_init__(self) -> None:
        """
        Validates the limits and logical consistency of hyperparameters.

        Raises
        ------
        ValueError
            If parameter values are outside acceptable ranges.
        """
        # Data split ratios sum must be exactly 1.0
        total_ratio = round(self.train_ratio + self.val_ratio + self.test_ratio, 5)
        if total_ratio != 1.0:
            raise ValueError(
                f"Sum of data ratios must be 1.0 (train + val + test). "
                f"Received total: {total_ratio} "
                f"({self.train_ratio} + {self.val_ratio} + {self.test_ratio})"
            )

        # Positive integer and ratio checks
        if self.lookback <= 0:
            raise ValueError(f"lookback must be positive, received: {self.lookback}")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, received: {self.batch_size}")
        if self.hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, received: {self.hidden_dim}")
        if self.num_layers <= 0:
            raise ValueError(f"num_layers must be positive, received: {self.num_layers}")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in range [0.0, 1.0), received: {self.dropout}")
        if self.epochs <= 0:
            raise ValueError(f"epochs must be positive, received: {self.epochs}")
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate must be positive, received: {self.learning_rate}")
        if self.patience <= 0:
            raise ValueError(f"patience must be positive, received: {self.patience}")
        if self.max_grad_norm <= 0:
            raise ValueError(f"max_grad_norm must be positive, received: {self.max_grad_norm}")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be exactly divisible by n_heads ({self.n_heads})."
            )

    def to_dict(self) -> dict[str, Any]:
        """
        Converts the configuration into a standard Python dictionary.

        Returns
        -------
        dict[str, Any]
            Configuration keys and values.
        """
        return asdict(self)

    def save_json(self, file_path: str | Path) -> None:
        """
        Saves the current configuration to disk as a JSON file.

        Parameters
        ----------
        file_path : str or Path
            File path of the target JSON file.
        """
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=4, ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Config:
        """
        Creates a new Config object from a dictionary.

        Parameters
        ----------
        data : dict[str, Any]
            Dictionary containing hyperparameter keys.

        Returns
        -------
        Config
            Configured Config object.
        """
        # Filter defined field names
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_keys}

        # Convert feature_range to tuple if it comes as a list from JSON
        if "feature_range" in filtered and isinstance(filtered["feature_range"], list):
            filtered["feature_range"] = tuple(filtered["feature_range"])

        return cls(**filtered)

    @classmethod
    def from_json(cls, file_path: str | Path) -> Config:
        """
        Loads a Config object from a JSON file.

        Parameters
        ----------
        file_path : str or Path
            Path of the JSON file to read.

        Returns
        -------
        Config
            Config object initialized with values from the JSON file.
        """
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)


# ---------------------------------------------------------------------------
# Direct execution test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    cfg = Config()
    device = get_device()
    print("=== Config Test Successful ===")
    print(f"Device                : {device}")
    print(f"Project Root          : {PROJECT_ROOT}")
    print(f"Data Directory        : {DATA_DIR} (Exists: {DATA_DIR.exists()})")
    print(f"Results Directory     : {RESULTS_DIR} (Exists: {RESULTS_DIR.exists()})")
    print(f"Checkpoint Directory  : {CHECKPOINT_DIR} (Exists: {CHECKPOINT_DIR.exists()})")
    print(f"Ticker                : {cfg.ticker}")
    print(f"Sample Ratios         : Train={cfg.train_ratio}, Val={cfg.val_ratio}, Test={cfg.test_ratio}")
    print(f"Configuration Dict    : {cfg.to_dict()}")
