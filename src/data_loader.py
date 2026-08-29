"""
data_loader.py
==============
Amazon (AMZN) hisse senedi verilerini yfinance ile çeker,
teknik göstergeler ekler, MinMaxScaler ile normalize eder,
sliding window ile sekanslar oluşturur ve PyTorch DataLoader
nesnelerine dönüştürür.

Geliştirilmiş özellikler:
  - Veri caching (CSV)
  - Multi-feature desteği (teknik göstergeler)
  - Train / Validation / Test üçlü ayrım
  - torch.utils.data.DataLoader ile mini-batch
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)

# Proje kök dizini
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


# ═══════════════════════════════════════════════════════════════════
# Veri Çekme & Cache
# ═══════════════════════════════════════════════════════════════════

def fetch_data(
    ticker: str = "AMZN",
    period: str = "10y",
    cache: bool = True,
) -> pd.DataFrame:
    """
    yfinance ile günlük fiyat verisi indirir; opsiyonel olarak
    CSV'ye cache'ler.

    Parameters
    ----------
    ticker : str
        Hisse senedi sembolü.
    period : str
        Geçmişe dönük aralık.
    cache : bool
        True ise veriyi data/ dizinine CSV olarak kaydeder;
        dosya mevcutsa diskten okur.

    Returns
    -------
    pd.DataFrame
        'Date' ve 'Close' (en az) sütunlarını içeren DataFrame.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = DATA_DIR / f"{ticker}_{period}.csv"

    if cache and cache_path.exists():
        logger.info("Cache'den yükleniyor: %s", cache_path)
        df = pd.read_csv(cache_path, parse_dates=["Date"])
        return df

    try:
        # yfinance'ten indir
        import yfinance as yf

        logger.info("yfinance'ten indiriliyor: %s (%s)", ticker, period)
        df = yf.download(ticker, period=period, auto_adjust=True)

        # yfinance multi-level column desteği (v0.2.18+)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df = df[["Close"]].dropna()
        df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
        df = df.dropna()
        df.reset_index(inplace=True)

        if len(df) == 0:
            raise ValueError("Boş veri indirildi.")

        if cache:
            df.to_csv(cache_path, index=False)
            logger.info("Cache kaydedildi: %s", cache_path)

        return df
    except Exception as e:
        logger.warning("yfinance bağlantı hatası (Çevrimdışı/Offline modu): %s", e)
        if cache_path.exists():
            logger.info("Çevrimdışı mod: Mevcut cache yükleniyor: %s", cache_path)
            df = pd.read_csv(cache_path)
            # Date sütununu datetime nesnesine çevir
            if "Date" in df.columns:
                df["Date"] = pd.to_datetime(df["Date"])
            return df
        else:
            # En azından herhangi bir cache dosyasını bulmaya çalış
            csv_files = list(DATA_DIR.glob("*.csv"))
            if csv_files:
                logger.info("Çevrimdışı mod: Alternatif cache yükleniyor: %s", csv_files[0])
                df = pd.read_csv(csv_files[0])
                if "Date" in df.columns:
                    df["Date"] = pd.to_datetime(df["Date"])
                return df
            raise RuntimeError(
                f"Bağlantı hatası ve yerel cache bulunamadı! Ticker: {ticker}. "
                "Lütfen en az bir kez internete bağlanıp verileri çekin."
            )


# ═══════════════════════════════════════════════════════════════════
# Normalizasyon
# ═══════════════════════════════════════════════════════════════════

def normalize(
    data: np.ndarray,
    feature_range: tuple[float, float] = (-1, 1),
) -> tuple[np.ndarray, MinMaxScaler]:
    """
    MinMaxScaler ile normalize eder.

    Parameters
    ----------
    data : np.ndarray
        (n_samples, n_features) şeklinde 2D dizi.
    feature_range : tuple
        Scaler aralığı.

    Returns
    -------
    tuple
        (normalized_data, fitted_scaler)
    """
    scaler = MinMaxScaler(feature_range=feature_range)
    normalized = scaler.fit_transform(data)
    return normalized, scaler


# ═══════════════════════════════════════════════════════════════════
# Sliding Window Sekans Oluşturma
# ═══════════════════════════════════════════════════════════════════

def create_sequences(
    data: np.ndarray,
    lookback: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Sliding window yöntemiyle girdi sekansları (X) ve hedef
    değerleri (y) üretir.

    Parameters
    ----------
    data : np.ndarray
        (n_samples, n_features) şeklinde normalize edilmiş dizi.
    lookback : int
        Pencere boyutu.

    Returns
    -------
    tuple
        X: (n_samples, lookback, n_features)
        y: (n_samples, 1) — sadece 'Close' sütununun ilk feature olması beklenir
    """
    X, y = [], []
    for i in range(lookback, len(data)):
        X.append(data[i - lookback: i])
        # Hedef: Close sütunu (index 0)
        y.append(data[i, 0:1])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


# ═══════════════════════════════════════════════════════════════════
# Train / Val / Test Ayırma
# ═══════════════════════════════════════════════════════════════════

def split_data(
    X: np.ndarray,
    y: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> dict[str, np.ndarray]:
    """
    Zaman sırasını koruyarak Train / Validation / Test ayırır.

    Parameters
    ----------
    X, y : np.ndarray
        Sekans verileri.
    train_ratio : float
        Eğitim oranı.
    val_ratio : float
        Doğrulama oranı (kalan = test).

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
# DataLoader Oluşturma
# ═══════════════════════════════════════════════════════════════════

def create_dataloaders(
    splits: dict[str, np.ndarray],
    batch_size: int = 64,
) -> dict[str, DataLoader | torch.Tensor]:
    """
    NumPy dizilerini PyTorch DataLoader'larına dönüştürür.

    Parameters
    ----------
    splits : dict
        split_data() çıktısı.
    batch_size : int
        Mini-batch boyutu.

    Returns
    -------
    dict
        train_loader, val_loader, X_test, y_test (tensör),
        train_size, val_size
    """
    # Tensörlere dönüştür
    X_train = torch.tensor(splits["X_train"], dtype=torch.float32)
    y_train = torch.tensor(splits["y_train"], dtype=torch.float32)
    X_val = torch.tensor(splits["X_val"], dtype=torch.float32)
    y_val = torch.tensor(splits["y_val"], dtype=torch.float32)
    X_test = torch.tensor(splits["X_test"], dtype=torch.float32)
    y_test = torch.tensor(splits["y_test"], dtype=torch.float32)

    # DataLoader oluştur
    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=False  # Zaman serisi: shuffle=False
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
# Ana Pipeline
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
    Tam veri hazırlama pipeline'ı:
      1. Veri çek (+ cache)
      2. Teknik göstergeler ekle (opsiyonel)
      3. Normalize et
      4. Sliding window sekansları oluştur
      5. Train / Val / Test ayır
      6. DataLoader'lara dönüştür

    Parameters
    ----------
    ticker : str
        Hisse sembolü.
    period : str
        Tarihsel aralık.
    lookback : int
        Pencere boyutu.
    train_ratio : float
        Eğitim oranı.
    val_ratio : float
        Doğrulama oranı.
    batch_size : int
        Mini-batch boyutu.
    feature_range : tuple
        MinMaxScaler aralığı.
    use_features : bool
        True ise teknik göstergeler eklenir.
    cache : bool
        Veri cache aktif mi.

    Returns
    -------
    dict
        train_loader, val_loader, X_test, y_test,
        scaler, close_scaler, df, input_dim, feature_columns,
        train_size, val_size
    """
    # 1) Veriyi çek
    df = fetch_data(ticker=ticker, period=period, cache=cache)
    logger.info("Toplam gün: %d", len(df))

    # 2) Teknik göstergeler
    if use_features:
        from feature_engineering import add_all_features, get_feature_columns
        df = add_all_features(df)
        feature_cols = get_feature_columns()
        logger.info("Özellik sayısı: %d — %s", len(feature_cols), feature_cols)
    else:
        feature_cols = ["Close"]

    # Özellikleri çıkar
    feature_data = df[feature_cols].values.astype(np.float32)
    input_dim = feature_data.shape[1]

    # 3) Normalize et (tüm özellikler birlikte)
    normalized, scaler = normalize(feature_data, feature_range=feature_range)

    # Close sütunu için ayrı scaler (inverse_transform için)
    close_data = df["Close"].values.reshape(-1, 1).astype(np.float32)
    _, close_scaler = normalize(close_data, feature_range=feature_range)

    # 4) Sekans oluştur
    X, y = create_sequences(normalized, lookback=lookback)
    logger.info("Toplam sekans: %d — X: %s, y: %s", len(X), X.shape, y.shape)

    # 5) Train / Val / Test ayır
    splits = split_data(X, y, train_ratio=train_ratio, val_ratio=val_ratio)

    # 6) DataLoader'lara dönüştür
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
# Doğrudan Çalıştırma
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
