"""
feature_engineering.py
======================
Hisse senedi fiyat tahmin modelleri için teknik göstergeleri (SMA, EMA, RSI,
MACD, Bollinger Bantları, Günlük Getiriler, Volatilite) hesaplayan ve öznitelik
mühendisliği (feature engineering) adımlarını gerçekleştiren modül.

Tüm fonksiyonlar girdi olarak 'Close' (Kapanış) sütunu içeren bir pandas
DataFrame kabul eder ve hesaplanan göstergeleri yeni sütunlar olarak ekler.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


def _validate_close_column(df: pd.DataFrame, column: str = "Close") -> None:
    """
    DataFrame içinde belirtilen fiyat sütununun bulunup bulunmadığını doğrular.

    Parameters
    ----------
    df : pd.DataFrame
        Kontrol edilecek veri çerçevesi.
    column : str, optional
        Aranan sütun adı (varsayılan: 'Close').

    Raises
    ------
    TypeError
        Girdi bir pandas DataFrame değilse.
    ValueError
        Belirtilen sütun DataFrame içinde yer almıyorsa veya DataFrame boşsa.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Girdi bir pandas DataFrame olmalıdır, alınan tip: {type(df).__name__}")
    if df.empty:
        raise ValueError("Girdi DataFrame'i boş olamaz.")
    if column not in df.columns:
        raise ValueError(
            f"'{column}' sütunu DataFrame içinde bulunamadı. "
            f"Mevcut sütunlar: {list(df.columns)}"
        )


def add_sma(
    df: pd.DataFrame,
    windows: Sequence[int] = (7, 21),
    column: str = "Close",
) -> pd.DataFrame:
    """
    Belirtilen pencere boyutları için Basit Hareketli Ortalama (SMA) hesaplar.

    Parameters
    ----------
    df : pd.DataFrame
        Fiyat verilerini içeren DataFrame.
    windows : Sequence[int], optional
        Hesaplanacak SMA pencere boyutları listesi (varsayılan: [7, 21]).
    column : str, optional
        Hesaplamada kullanılacak fiyat sütunu (varsayılan: 'Close').

    Returns
    -------
    pd.DataFrame
        SMA sütunları ('SMA_{w}') eklenmiş DataFrame kopyası.

    Examples
    --------
    >>> df = pd.DataFrame({'Close': [10.0, 11.0, 12.0, 13.0, 14.0]})
    >>> df_sma = add_sma(df, windows=[3])
    >>> 'SMA_3' in df_sma.columns
    True
    """
    _validate_close_column(df, column)
    result_df = df.copy()

    # Her bir pencere boyutu için hareketli ortalama hesapla
    for w in windows:
        if not isinstance(w, int) or w <= 0:
            raise ValueError(f"Pencere boyutu pozitif bir tamsayı olmalıdır, alınan: {w}")
        col_name = f"SMA_{w}"
        result_df[col_name] = result_df[column].rolling(window=w).mean()

    return result_df


def add_ema(
    df: pd.DataFrame,
    span: int = 14,
    column: str = "Close",
) -> pd.DataFrame:
    """
    Belirtilen periyot için Üstel Hareketli Ortalama (EMA) hesaplar.

    Parameters
    ----------
    df : pd.DataFrame
        Fiyat verilerini içeren DataFrame.
    span : int, optional
        EMA pencere/periyot boyutu (varsayılan: 14).
    column : str, optional
        Hesaplamada kullanılacak fiyat sütunu (varsayılan: 'Close').

    Returns
    -------
    pd.DataFrame
        EMA sütunu ('EMA_{span}') eklenmiş DataFrame kopyası.

    Examples
    --------
    >>> df = pd.DataFrame({'Close': [10.0, 11.0, 12.0, 13.0, 14.0]})
    >>> df_ema = add_ema(df, span=3)
    >>> 'EMA_3' in df_ema.columns
    True
    """
    _validate_close_column(df, column)
    if not isinstance(span, int) or span <= 0:
        raise ValueError(f"Span değeri pozitif bir tamsayı olmalıdır, alınan: {span}")

    result_df = df.copy()
    col_name = f"EMA_{span}"
    # Üstel ağırlıklı hareketli ortalama (adjust=False ile özyinelemeli formül)
    result_df[col_name] = result_df[column].ewm(span=span, adjust=False).mean()

    return result_df


def add_rsi(
    df: pd.DataFrame,
    period: int = 14,
    column: str = "Close",
) -> pd.DataFrame:
    """
    Göreceli Güç Endeksini (RSI, Relative Strength Index) hesaplar (0-100 aralığı).

    Formül
    ------
    RSI = 100 - (100 / (1 + RS))
    RS = Ortalama Kazanç / Ortalama Kayıp (belirtilen periyot boyunca)

    Parameters
    ----------
    df : pd.DataFrame
        Fiyat verilerini içeren DataFrame.
    period : int, optional
        RSI hesaplama periyodu (varsayılan: 14).
    column : str, optional
        Hesaplamada kullanılacak fiyat sütunu (varsayılan: 'Close').

    Returns
    -------
    pd.DataFrame
        RSI sütunu ('RSI_{period}') eklenmiş DataFrame kopyası.

    Examples
    --------
    >>> prices = [10.0, 12.0, 11.0, 13.0, 15.0, 14.0, 16.0]
    >>> df = pd.DataFrame({'Close': prices})
    >>> df_rsi = add_rsi(df, period=3)
    >>> 'RSI_3' in df_rsi.columns
    True
    """
    _validate_close_column(df, column)
    if not isinstance(period, int) or period <= 0:
        raise ValueError(f"Period değeri pozitif bir tamsayı olmalıdır, alınan: {period}")

    result_df = df.copy()

    # Günlük fiyat değişimlerini hesapla
    delta = result_df[column].diff()

    # Pozitif değişimler kazanç, negatif değişimler kayıp olarak ayrıştırılır
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    # Periyot boyunca basit hareketli ortalama kazanç ve kayıp
    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()

    # Göreceli Güç (RS) ve RSI hesaplama
    rs = avg_gain / avg_loss
    rsi = 100.0 - (100.0 / (1.0 + rs))

    # Sıfıra bölünme ve uç durumların yönetimi:
    # 1. Kayıp 0 ve kazanç > 0 ise RSI = 100
    # 2. Hem kazanç hem kayıp 0 ise (fiyat sabit) RSI = 50
    # 3. Yetersiz veri (NaN) durumunda NaN korunur
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    rsi = rsi.where(~((avg_loss == 0.0) & (avg_gain == 0.0)), 50.0)
    rsi = rsi.where(avg_gain.notna() & avg_loss.notna(), np.nan)

    col_name = f"RSI_{period}"
    result_df[col_name] = rsi

    return result_df


def add_macd(
    df: pd.DataFrame,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
    column: str = "Close",
) -> pd.DataFrame:
    """
    Hareketli Ortalama Yakınsama Iraksama (MACD) göstergelerini hesaplar.

    Formüller
    ---------
    MACD_Line = EMA(fast) - EMA(slow)
    MACD_Signal = EMA(MACD_Line, signal)
    MACD_Hist = MACD_Line - MACD_Signal

    Parameters
    ----------
    df : pd.DataFrame
        Fiyat verilerini içeren DataFrame.
    fast : int, optional
        Hızlı EMA periyodu (varsayılan: 12).
    slow : int, optional
        Yavaş EMA periyodu (varsayılan: 26).
    signal : int, optional
        Sinyal çizgisi EMA periyodu (varsayılan: 9).
    column : str, optional
        Hesaplamada kullanılacak fiyat sütunu (varsayılan: 'Close').

    Returns
    -------
    pd.DataFrame
        'MACD_Line', 'MACD_Signal' ve 'MACD_Hist' sütunları eklenmiş DataFrame kopyası.
    """
    _validate_close_column(df, column)
    if fast >= slow:
        raise ValueError(
            f"Hızlı periyot ({fast}) yavaş periyottan ({slow}) küçük olmalıdır."
        )
    if fast <= 0 or slow <= 0 or signal <= 0:
        raise ValueError("Tüm MACD periyotları pozitif tamsayı olmalıdır.")

    result_df = df.copy()

    # Hızlı ve yavaş EMA hesaplama
    ema_fast = result_df[column].ewm(span=fast, adjust=False).mean()
    ema_slow = result_df[column].ewm(span=slow, adjust=False).mean()

    # MACD çizgisi: İki EMA arasındaki fark
    macd_line = ema_fast - ema_slow

    # Sinyal çizgisi: MACD çizgisinin EMA'sı
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()

    # Histogram: MACD çizgisi ile sinyal çizgisi arasındaki fark
    macd_hist = macd_line - signal_line

    result_df["MACD_Line"] = macd_line
    result_df["MACD_Signal"] = signal_line
    result_df["MACD_Hist"] = macd_hist

    return result_df


def add_bollinger_bands(
    df: pd.DataFrame,
    window: int = 20,
    num_std: float = 2.0,
    column: str = "Close",
) -> pd.DataFrame:
    """
    Bollinger Bantlarını (Orta, Üst ve Alt bantlar) hesaplar.

    Formüller
    ---------
    BB_Middle = SMA(window)
    BB_Upper = BB_Middle + (num_std * Rolling_Std(window))
    BB_Lower = BB_Middle - (num_std * Rolling_Std(window))

    Parameters
    ----------
    df : pd.DataFrame
        Fiyat verilerini içeren DataFrame.
    window : int, optional
        Bant periyodu / pencere boyutu (varsayılan: 20).
    num_std : float, optional
        Standart sapma çarpanı (varsayılan: 2.0).
    column : str, optional
        Hesaplamada kullanılacak fiyat sütunu (varsayılan: 'Close').

    Returns
    -------
    pd.DataFrame
        'BB_Middle_{window}', 'BB_Upper_{window}', 'BB_Lower_{window}' sütunları eklenmiş DataFrame kopyası.
    """
    _validate_close_column(df, column)
    if not isinstance(window, int) or window <= 0:
        raise ValueError(f"Window değeri pozitif bir tamsayı olmalıdır, alınan: {window}")
    if num_std <= 0:
        raise ValueError(f"num_std değeri pozitif bir sayı olmalıdır, alınan: {num_std}")

    result_df = df.copy()

    # Orta bant: Basit hareketli ortalama
    middle_band = result_df[column].rolling(window=window).mean()

    # Standart sapma
    rolling_std = result_df[column].rolling(window=window).std()

    # Üst ve alt bantlar
    upper_band = middle_band + (num_std * rolling_std)
    lower_band = middle_band - (num_std * rolling_std)

    result_df[f"BB_Middle_{window}"] = middle_band
    result_df[f"BB_Upper_{window}"] = upper_band
    result_df[f"BB_Lower_{window}"] = lower_band

    return result_df


def add_daily_returns(
    df: pd.DataFrame,
    column: str = "Close",
) -> pd.DataFrame:
    """
    Günlük yüzdesel getiri (percentage return) ve logaritmik getiri (log return) hesaplar.

    Formüller
    ---------
    Daily_Return = (Close_t - Close_{t-1}) / Close_{t-1}
    Log_Return   = ln(Close_t / Close_{t-1})

    Parameters
    ----------
    df : pd.DataFrame
        Fiyat verilerini içeren DataFrame.
    column : str, optional
        Hesaplamada kullanılacak fiyat sütunu (varsayılan: 'Close').

    Returns
    -------
    pd.DataFrame
        'Daily_Return' ve 'Log_Return' sütunları eklenmiş DataFrame kopyası.
    """
    _validate_close_column(df, column)
    result_df = df.copy()

    # Yüzdesel günlük getiri
    result_df["Daily_Return"] = result_df[column].pct_change()

    # Logaritmik getiri
    result_df["Log_Return"] = np.log(result_df[column] / result_df[column].shift(1))

    return result_df


def add_volatility(
    df: pd.DataFrame,
    window: int = 20,
    column: str = "Close",
) -> pd.DataFrame:
    """
    Günlük getirilerin hareketli standart sapması (volatilite) üzerinden oynaklığı hesaplar.

    Parameters
    ----------
    df : pd.DataFrame
        Fiyat verilerini içeren DataFrame.
    window : int, optional
        Volatilite pencere boyutu (varsayılan: 20).
    column : str, optional
        Fiyat sütunu adı (varsayılan: 'Close').

    Returns
    -------
    pd.DataFrame
        'Volatility_{window}' sütunu eklenmiş DataFrame kopyası.
    """
    _validate_close_column(df, column)
    if not isinstance(window, int) or window <= 0:
        raise ValueError(f"Window değeri pozitif bir tamsayı olmalıdır, alınan: {window}")

    result_df = df.copy()

    # Eğer 'Daily_Return' sütunu mevcut değilse geçici olarak hesapla
    if "Daily_Return" in result_df.columns:
        returns = result_df["Daily_Return"]
    else:
        returns = result_df[column].pct_change()

    # Getirilerin hareketli standart sapması
    result_df[f"Volatility_{window}"] = returns.rolling(window=window).std()

    return result_df


def add_all_features(
    df: pd.DataFrame,
    column: str = "Close",
    drop_na: bool = True,
    sma_windows: Sequence[int] = (7, 21),
    ema_span: int = 14,
    rsi_period: int = 14,
    macd_fast: int = 12,
    macd_slow: int = 26,
    macd_signal: int = 9,
    bb_window: int = 20,
    bb_num_std: float = 2.0,
    volatility_window: int = 20,
) -> pd.DataFrame:
    """
    Tüm teknik göstergeleri hesaplar, eksik (NaN) satırları temizler ve temiz DataFrame döner.

    İşlem Sırası
    ------------
    1. Basit Hareketli Ortalama (SMA)
    2. Üstel Hareketli Ortalama (EMA)
    3. Göreceli Güç Endeksi (RSI)
    4. MACD (Çizgi, Sinyal, Histogram)
    5. Bollinger Bantları (Orta, Üst, Alt)
    6. Günlük Getiriler (Basit ve Logaritmik)
    7. Volatilite (Getiri Standart Sapması)
    8. NaN değerlerin filtrelenmesi (drop_na=True ise)

    Parameters
    ----------
    df : pd.DataFrame
        Ham fiyat verisi içeren DataFrame.
    column : str, optional
        Temel fiyat sütunu (varsayılan: 'Close').
    drop_na : bool, optional
        Hesaplama başlangıcında oluşan NaN satırların atılıp atılmayacağı (varsayılan: True).
    sma_windows : Sequence[int], optional
        SMA pencereleri (varsayılan: (7, 21)).
    ema_span : int, optional
        EMA penceresi (varsayılan: 14).
    rsi_period : int, optional
        RSI periyodu (varsayılan: 14).
    macd_fast : int, optional
        MACD hızlı EMA periyodu (varsayılan: 12).
    macd_slow : int, optional
        MACD yavaş EMA periyodu (varsayılan: 26).
    macd_signal : int, optional
        MACD sinyal EMA periyodu (varsayılan: 9).
    bb_window : int, optional
        Bollinger Bantları pencere boyutu (varsayılan: 20).
    bb_num_std : float, optional
        Bollinger Bantları standart sapma katsayısı (varsayılan: 2.0).
    volatility_window : int, optional
        Volatilite pencere boyutu (varsayılan: 20).

    Returns
    -------
    pd.DataFrame
        Tüm öznitelikleri içeren ve indeksleri sıfırlanmış temiz DataFrame.
    """
    _validate_close_column(df, column)

    # 1. SMA hesaplama
    res = add_sma(df, windows=sma_windows, column=column)

    # 2. EMA hesaplama
    res = add_ema(res, span=ema_span, column=column)

    # 3. RSI hesaplama
    res = add_rsi(res, period=rsi_period, column=column)

    # 4. MACD hesaplama
    res = add_macd(
        res,
        fast=macd_fast,
        slow=macd_slow,
        signal=macd_signal,
        column=column,
    )

    # 5. Bollinger Bantları hesaplama
    res = add_bollinger_bands(
        res,
        window=bb_window,
        num_std=bb_num_std,
        column=column,
    )

    # 6. Günlük Getiriler hesaplama
    res = add_daily_returns(res, column=column)

    # 7. Volatilite hesaplama
    res = add_volatility(res, window=volatility_window, column=column)

    # 8. Başlangıçtaki pencere gecikmelerinden kaynaklanan NaN değerleri temizle
    if drop_na:
        res = res.dropna().reset_index(drop=True)

    return res


def get_feature_columns(
    df: pd.DataFrame | None = None,
    include_close: bool = True,
) -> list[str]:
    """
    Model eğitimi veya analiz için kullanılacak öznitelik sütun isimlerinin listesini döner.
    'Date' sütunu her durumda hariç tutulur.

    Parameters
    ----------
    df : pd.DataFrame, optional
        Özniteliklerin çıkarılacağı DataFrame. Belirtilmezse varsayılan
        sütun listesi döndürülür.
    include_close : bool, optional
        'Close' sütununun öznitelik listesine dahil edilip edilmeyeceği (varsayılan: True).

    Returns
    -------
    list[str]
        Öznitelik sütun isimlerinin listesi.

    Examples
    --------
    >>> cols = get_feature_columns()
    >>> 'SMA_7' in cols and 'Date' not in cols
    True
    """
    if df is not None:
        # Belirtilen DataFrame üzerinden 'Date' harici sütunları al
        excluded = {"date", "index"}
        cols = [
            col for col in df.columns
            if str(col).strip().lower() not in excluded
        ]
        if not include_close:
            cols = [col for col in cols if col != "Close"]
        return cols

    # Varsayılan gösterge sütun listesi
    default_cols = [
        "Close",
        "SMA_7",
        "SMA_21",
        "EMA_14",
        "RSI_14",
        "MACD_Line",
        "MACD_Signal",
        "MACD_Hist",
        "BB_Middle_20",
        "BB_Upper_20",
        "BB_Lower_20",
        "Daily_Return",
        "Log_Return",
        "Volatility_20",
    ]

    if not include_close:
        default_cols = [c for c in default_cols if c != "Close"]

    return default_cols


# ---------------------------------------------------------------------------
# Doğrudan çalıştırıldığında örnek veri ile test ve doğrulama
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 70)
    print("🧪 feature_engineering.py — Doğrulama ve Test Çalıştırması")
    print("=" * 70)

    # 100 günlük sentetik hisse senedi fiyat serisi oluştur
    np.random.seed(42)
    n_days = 100
    dates = pd.date_range(start="2024-01-01", periods=n_days, freq="B")

    # Geometrik Brownian Hareketi (GBM) ile gerçekçi fiyat simülasyonu
    daily_returns = np.random.normal(loc=0.0005, scale=0.015, size=n_days)
    price_path = 150.0 * np.cumprod(1.0 + daily_returns)

    sample_df = pd.DataFrame({
        "Date": dates,
        "Close": price_path,
    })

    print(f"\n📊 Ham veri boyutu: {sample_df.shape}")
    print("İlk 5 satır:")
    print(sample_df.head())

    # Tüm öznitelikleri hesapla
    df_features = add_all_features(sample_df)
    feature_cols = get_feature_columns(df_features)

    print(f"\n✨ Öznitelik Mühendisliği Sonrası Boyut: {df_features.shape}")
    print(f"📌 Tespit Edilen Öznitelik Sayısı: {len(feature_cols)}")
    print(f"📋 Öznitelik Listesi:\n   {feature_cols}")

    print("\n📈 İlk 5 Satır (Öznitelikler):")
    print(df_features.head())

    print("\n🔍 Özet İstatistikler:")
    print(df_features[feature_cols].describe().round(4).T)

    # Hızlı assertion testleri
    assert not df_features.isnull().values.any(), "DataFrame içinde NaN değer bulunmamalı!"
    assert all(col in df_features.columns for col in feature_cols), "Tüm öznitelikler mevcut olmalı!"
    assert "Date" not in feature_cols, "Feature listesinde 'Date' sütunu olmamalı!"
    assert len(df_features) > 0, "Temizlenen veri boş olmamalı!"

    print("\n" + "=" * 70)
    print("✅ Tüm teknik gösterge hesaplamaları ve assertion kontrolleri başarılı!")
    print("=" * 70)
