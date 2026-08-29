"""
data_loader.py
==============
Fetches Amazon (AMZN) stock data using yfinance,
adds technical indicators, normalizes with MinMaxScaler,
creates sequences with sliding window, and converts them to PyTorch DataLoader
objects.

Enhanced features:
  - Data caching (CSV)
  - Multi-feature support (technical indicators)
  - Train / Validation / Test three-way split
  - Mini-batching with torch.utils.data.DataLoader
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


# ═══════════════════════════════════════════════════════════════════
# Data Fetching & Caching
# ═══════════════════════════════════════════════════════════════════

def fetch_data(
    ticker: str = "AMZN",
    period: str = "10y",
    cache: bool = True,
) -> pd.DataFrame:
    """
    Downloads daily price data using yfinance; optionally
    caches to CSV.

    Parameters
    ----------
    ticker : str
        Stock ticker symbol.
    period : str
        Historical period.
    cache : bool
        If True, saves data to data/ directory as CSV;
        if file exists, reads from disk.

    Returns
    -------
    pd.DataFrame
        DataFrame containing at least 'Date' and 'Close' columns.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = DATA_DIR / f"{ticker}_{period}.csv"

    if cache and cache_path.exists():
        logger.info("Loading from cache: %s", cache_path)
        df = pd.read_csv(cache_path, parse_dates=["Date"])
        return df

    try:
        # Download from yfinance
        import yfinance as yf

        logger.info("Downloading from yfinance: %s (%s)", ticker, period)
        df = yf.download(ticker, period=period, auto_adjust=True)

        # yfinance multi-level column support (v0.2.18+)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df = df[["Close"]].dropna()
        df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
        df = df.dropna()
        df.reset_index(inplace=True)

        if len(df) == 0:
            raise ValueError("Empty data downloaded.")

        if cache:
            df.to_csv(cache_path, index=False)
            logger.info("Cache saved: %s", cache_path)

        return df
    except Exception as e:
        logger.warning("yfinance connection error (Offline mode): %s", e)
        if cache_path.exists():
            logger.info("Offline mode: Loading existing cache: %s", cache_path)
            df = pd.read_csv(cache_path)
            # Convert Date column to datetime object
            if "Date" in df.columns:
                df["Date"] = pd.to_datetime(df["Date"])
            return df
        else:
            # Try to find at least some cache file
            csv_files = list(DATA_DIR.glob("*.csv"))
            if csv_files:
                logger.info("Offline mode: Loading alternative cache: %s", csv_files[0])
                df = pd.read_csv(csv_files[0])
                if "Date" in df.columns:
                    df["Date"] = pd.to_datetime(df["Date"])
                return df
            raise RuntimeError(
                f"Connection error and no local cache found! Ticker: {ticker}. "
                "Please connect to the internet at least once and fetch the data."
            )


# ═══════════════════════════════════════════════════════════════════
# Normalization
# ═══════════════════════════════════════════════════════════════════

def normalize(
    data: np.ndarray,
    feature_range: tuple[float, float] = (-1, 1),
) -> tuple[np.ndarray, MinMaxScaler]:
    """
    Normalizes using MinMaxScaler.

    Parameters
    ----------
    data : np.ndarray
        2D array of shape (n_samples, n_features).
    feature_range : tuple
        Scaler range.

    Returns
    -------
    tuple
        (normalized_data, fitted_scaler)
    """
    scaler = MinMaxScaler(feature_range=feature_range)
    normalized = scaler.fit_transform(data)
    return normalized, scaler


# ═══════════════════════════════════════════════════════════════════
# Sliding Window Sequence Creation
# ═══════════════════════════════════════════════════════════════════

def create_sequences(
    data: np.ndarray,
    lookback: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generates input sequences (X) and target
    values (y) using the sliding window method.

    Parameters
    ----------
    data : np.ndarray
        Normalized array of shape (n_samples, n_features).
    lookback : int
        Window size.

    Returns
    -------
    tuple
        X: (n_samples, lookback, n_features)
        y: (n_samples, 1) — only the 'Close' column is expected to be the first feature
    """
    X, y = [], []
    for i in range(lookback, len(data)):
        X.append(data[i - lookback: i])
        # Target: Close column (index 0)
        y.append(data[i, 0:1])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


# ═══════════════════════════════════════════════════════════════════
# Train / Val / Test Split
# ═══════════════════════════════════════════════════════════════════

def split_data(
    X: np.ndarray,
    y: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> dict[str, np.ndarray]:
    """
    Splits into Train / Validation / Test preserving time order.

    Parameters
    ----------
    X, y : np.ndarray
        Sequence data.
    train_ratio : float
        Training ratio.
    val_ratio : float
        Validation ratio (remainder = test).

    Returns
    -------
    dict
        X_train, y_train, X_val, y_val, X_test, y_test,
        train_size, val_size
    """
    n = len(X)
    train_size = int(n * train_ratio)
    val_size = int(n * val_ratio)

    return {
        "X_train": X[:train_size],
        "y_train": y[:train_size],
        "X_val": X[train_size: train_size + val_size],
        "y_val": y[train_size: train_size + val_size],
        "X_test": X[train_size + val_size:],
        "y_test": y[train_size + val_size:],
        "train_size": train_size,
        "val_size": val_size,
    }


# ═══════════════════════════════════════════════════════════════════
# DataLoader Creation
# ═══════════════════════════════════════════════════════════════════

def create_dataloaders(
    splits: dict[str, np.ndarray],
    batch_size: int = 64,
) -> dict[str, DataLoader | torch.Tensor]:
    """
    Converts NumPy arrays to PyTorch DataLoaders.

    Parameters
    ----------
    splits : dict
        Output of split_data().
    batch_size : int
        Mini-batch size.

    Returns
    -------
    dict
        train_loader, val_loader, X_test, y_test (tensor),
        train_size, val_size
    """
    # Convert to tensors
    X_train = torch.tensor(splits["X_train"], dtype=torch.float32)
    y_train = torch.tensor(splits["y_train"], dtype=torch.float32)
    X_val = torch.tensor(splits["X_val"], dtype=torch.float32)
    y_val = torch.tensor(splits["y_val"], dtype=torch.float32)
    X_test = torch.tensor(splits["X_test"], dtype=torch.float32)
    y_test = torch.tensor(splits["y_test"], dtype=torch.float32)

    # Create DataLoaders
    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=False  # Time series: shuffle=False
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False
    )

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "train_size": splits["train_size"],
        "val_size": splits["val_size"],
    }


# ═══════════════════════════════════════════════════════════════════
# Main Pipeline
# ═══════════════════════════════════════════════════════════════════

def prepare_data(
    ticker: str = "AMZN",
    period: str = "10y",
    lookback: int = 20,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    batch_size: int = 64,
    feature_range: tuple[float, float] = (-1, 1),
    use_features: bool = True,
    cache: bool = True,
) -> dict:
    """
    Full data preparation pipeline:
      1. Fetch data (+ cache)
      2. Add technical indicators (optional)
      3. Normalize
      4. Create sliding window sequences
      5. Split Train / Val / Test
      6. Convert to DataLoaders

    Parameters
    ----------
    ticker : str
        Stock symbol.
    period : str
        Historical period.
    lookback : int
        Window size.
    train_ratio : float
        Training ratio.
    val_ratio : float
        Validation ratio.
    batch_size : int
        Mini-batch size.
    feature_range : tuple
        MinMaxScaler range.
    use_features : bool
        If True, technical indicators are added.
    cache : bool
        Is data cache active.

    Returns
    -------
    dict
        train_loader, val_loader, X_test, y_test,
        scaler, close_scaler, df, input_dim, feature_columns,
        train_size, val_size
    """
    # 1) Fetch data
    df = fetch_data(ticker=ticker, period=period, cache=cache)
    logger.info("Total days: %d", len(df))

    # 2) Technical indicators
    if use_features:
        from feature_engineering import add_all_features, get_feature_columns
        df = add_all_features(df)
        feature_cols = get_feature_columns()
        logger.info("Number of features: %d — %s", len(feature_cols), feature_cols)
    else:
        feature_cols = ["Close"]

    # Extract features
    feature_data = df[feature_cols].values.astype(np.float32)
    input_dim = feature_data.shape[1]

    # 3) Normalize (all features together)
    normalized, scaler = normalize(feature_data, feature_range=feature_range)

    # Separate scaler for Close column (for inverse_transform)
    close_data = df["Close"].values.reshape(-1, 1).astype(np.float32)
    _, close_scaler = normalize(close_data, feature_range=feature_range)

    # 4) Create sequences
    X, y = create_sequences(normalized, lookback=lookback)
    logger.info("Total sequences: %d — X: %s, y: %s", len(X), X.shape, y.shape)

    # 5) Split Train / Val / Test
    splits = split_data(X, y, train_ratio=train_ratio, val_ratio=val_ratio)

    # 6) Convert to DataLoaders
    loaders = create_dataloaders(splits, batch_size=batch_size)

    return {
        **loaders,
        "scaler": scaler,
        "close_scaler": close_scaler,
        "df": df,
        "input_dim": input_dim,
        "feature_columns": feature_cols,
    }


# ═══════════════════════════════════════════════════════════════════
# Direct Execution
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Multi-feature mode
    data = prepare_data(use_features=True)
    print(f"\n{'='*50}")
    print(f"Input dim       : {data['input_dim']}")
    print(f"Feature columns : {data['feature_columns']}")
    print(f"X_train (batch) : {next(iter(data['train_loader']))[0].shape}")
    print(f"X_test          : {data['X_test'].shape}")
    print(f"y_test          : {data['y_test'].shape}")
    print(f"Train size      : {data['train_size']}")
    print(f"Val size        : {data['val_size']}")
    print(f"Test size       : {data['X_test'].shape[0]}")

    # Single-feature mode
    print(f"\n{'='*50}")
    data_single = prepare_data(use_features=False)
    print(f"Single-feature X_test : {data_single['X_test'].shape}")
