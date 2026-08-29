"""
feature_engineering.py
======================
Module for calculating technical indicators (SMA, EMA, RSI, MACD, Bollinger Bands,
Daily Returns, Volatility) and performing feature engineering steps for stock
price prediction models.

All functions accept a pandas DataFrame containing a 'Close' column as input
and append the calculated indicators as new columns.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


def _validate_close_column(df: pd.DataFrame, column: str = "Close") -> None:
    """
    Validates whether the specified price column exists in the DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        The dataframe to check.
    column : str, optional
        The column name to search for (default: 'Close').

    Raises
    ------
    TypeError
        If the input is not a pandas DataFrame.
    ValueError
        If the specified column is not in the DataFrame or the DataFrame is empty.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Input must be a pandas DataFrame, received type: {type(df).__name__}")
    if df.empty:
        raise ValueError("Input DataFrame cannot be empty.")
    if column not in df.columns:
        raise ValueError(
            f"'{column}' column not found in DataFrame. "
            f"Available columns: {list(df.columns)}"
        )


def add_sma(
    df: pd.DataFrame,
    windows: Sequence[int] = (7, 21),
    column: str = "Close",
) -> pd.DataFrame:
    """
    Calculates Simple Moving Average (SMA) for the specified window sizes.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing price data.
    windows : Sequence[int], optional
        List of SMA window sizes to calculate (default: [7, 21]).
    column : str, optional
        Price column to use for calculation (default: 'Close').

    Returns
    -------
    pd.DataFrame
        Copy of DataFrame with added SMA columns ('SMA_{w}').

    Examples
    --------
    >>> df = pd.DataFrame({'Close': [10.0, 11.0, 12.0, 13.0, 14.0]})
    >>> df_sma = add_sma(df, windows=[3])
    >>> 'SMA_3' in df_sma.columns
    True
    """
    _validate_close_column(df, column)
    result_df = df.copy()

    # Calculate moving average for each window size
    for w in windows:
        if not isinstance(w, int) or w <= 0:
            raise ValueError(f"Window size must be a positive integer, received: {w}")
        col_name = f"SMA_{w}"
        result_df[col_name] = result_df[column].rolling(window=w).mean()

    return result_df


def add_ema(
    df: pd.DataFrame,
    span: int = 14,
    column: str = "Close",
) -> pd.DataFrame:
    """
    Calculates Exponential Moving Average (EMA) for the specified period.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing price data.
    span : int, optional
        EMA window/period size (default: 14).
    column : str, optional
        Price column to use for calculation (default: 'Close').

    Returns
    -------
    pd.DataFrame
        Copy of DataFrame with added EMA column ('EMA_{span}').

    Examples
    --------
    >>> df = pd.DataFrame({'Close': [10.0, 11.0, 12.0, 13.0, 14.0]})
    >>> df_ema = add_ema(df, span=3)
    >>> 'EMA_3' in df_ema.columns
    True
    """
    _validate_close_column(df, column)
    if not isinstance(span, int) or span <= 0:
        raise ValueError(f"Span value must be a positive integer, received: {span}")

    result_df = df.copy()
    col_name = f"EMA_{span}"
    # Exponentially weighted moving average (recursive formula with adjust=False)
    result_df[col_name] = result_df[column].ewm(span=span, adjust=False).mean()

    return result_df


def add_rsi(
    df: pd.DataFrame,
    period: int = 14,
    column: str = "Close",
) -> pd.DataFrame:
    """
    Calculates Relative Strength Index (RSI) (0-100 range).

    Formula
    ------
    RSI = 100 - (100 / (1 + RS))
    RS = Average Gain / Average Loss (over the specified period)

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing price data.
    period : int, optional
        RSI calculation period (default: 14).
    column : str, optional
        Price column to use for calculation (default: 'Close').

    Returns
    -------
    pd.DataFrame
        Copy of DataFrame with added RSI column ('RSI_{period}').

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
        raise ValueError(f"Period value must be a positive integer, received: {period}")

    result_df = df.copy()

    # Calculate daily price changes
    delta = result_df[column].diff()

    # Positive changes are parsed as gains, negative changes as losses
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    # Simple moving average gain and loss over the period
    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()

    # Relative Strength (RS) and RSI calculation
    rs = avg_gain / avg_loss
    rsi = 100.0 - (100.0 / (1.0 + rs))

    # Handling division by zero and extreme cases:
    # 1. If loss is 0 and gain > 0, RSI = 100
    # 2. If both gain and loss are 0 (constant price), RSI = 50
    # 3. In case of insufficient data (NaN), NaN is preserved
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
    Calculates Moving Average Convergence Divergence (MACD) indicators.

    Formulas
    ---------
    MACD_Line = EMA(fast) - EMA(slow)
    MACD_Signal = EMA(MACD_Line, signal)
    MACD_Hist = MACD_Line - MACD_Signal

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing price data.
    fast : int, optional
        Fast EMA period (default: 12).
    slow : int, optional
        Slow EMA period (default: 26).
    signal : int, optional
        Signal line EMA period (default: 9).
    column : str, optional
        Price column to use for calculation (default: 'Close').

    Returns
    -------
    pd.DataFrame
        Copy of DataFrame with added 'MACD_Line', 'MACD_Signal', and 'MACD_Hist' columns.
    """
    _validate_close_column(df, column)
    if fast >= slow:
        raise ValueError(
            f"Fast period ({fast}) must be less than slow period ({slow})."
        )
    if fast <= 0 or slow <= 0 or signal <= 0:
        raise ValueError("All MACD periods must be positive integers.")

    result_df = df.copy()

    # Fast and slow EMA calculation
    ema_fast = result_df[column].ewm(span=fast, adjust=False).mean()
    ema_slow = result_df[column].ewm(span=slow, adjust=False).mean()

    # MACD line: Difference between the two EMAs
    macd_line = ema_fast - ema_slow

    # Signal line: EMA of the MACD line
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()

    # Histogram: Difference between MACD line and signal line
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
    Calculates Bollinger Bands (Middle, Upper, and Lower bands).

    Formulas
    ---------
    BB_Middle = SMA(window)
    BB_Upper = BB_Middle + (num_std * Rolling_Std(window))
    BB_Lower = BB_Middle - (num_std * Rolling_Std(window))

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing price data.
    window : int, optional
        Band period / window size (default: 20).
    num_std : float, optional
        Standard deviation multiplier (default: 2.0).
    column : str, optional
        Price column to use for calculation (default: 'Close').

    Returns
    -------
    pd.DataFrame
        Copy of DataFrame with added 'BB_Middle_{window}', 'BB_Upper_{window}', 'BB_Lower_{window}' columns.
    """
    _validate_close_column(df, column)
    if not isinstance(window, int) or window <= 0:
        raise ValueError(f"Window value must be a positive integer, received: {window}")
    if num_std <= 0:
        raise ValueError(f"num_std value must be a positive number, received: {num_std}")

    result_df = df.copy()

    # Middle band: Simple moving average
    middle_band = result_df[column].rolling(window=window).mean()

    # Standard deviation
    rolling_std = result_df[column].rolling(window=window).std()

    # Upper and lower bands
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
    Calculates daily percentage return and log return.

    Formulas
    ---------
    Daily_Return = (Close_t - Close_{t-1}) / Close_{t-1}
    Log_Return   = ln(Close_t / Close_{t-1})

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing price data.
    column : str, optional
        Price column to use for calculation (default: 'Close').

    Returns
    -------
    pd.DataFrame
        Copy of DataFrame with added 'Daily_Return' and 'Log_Return' columns.
    """
    _validate_close_column(df, column)
    result_df = df.copy()

    # Percentage daily return
    result_df["Daily_Return"] = result_df[column].pct_change()

    # Logarithmic return
    result_df["Log_Return"] = np.log(result_df[column] / result_df[column].shift(1))

    return result_df


def add_volatility(
    df: pd.DataFrame,
    window: int = 20,
    column: str = "Close",
) -> pd.DataFrame:
    """
    Calculates volatility based on the rolling standard deviation of daily returns.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing price data.
    window : int, optional
        Volatility window size (default: 20).
    column : str, optional
        Price column name (default: 'Close').

    Returns
    -------
    pd.DataFrame
        Copy of DataFrame with added 'Volatility_{window}' column.
    """
    _validate_close_column(df, column)
    if not isinstance(window, int) or window <= 0:
        raise ValueError(f"Window value must be a positive integer, received: {window}")

    result_df = df.copy()

    # Temporarily calculate 'Daily_Return' if it does not exist
    if "Daily_Return" in result_df.columns:
        returns = result_df["Daily_Return"]
    else:
        returns = result_df[column].pct_change()

    # Rolling standard deviation of returns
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
    Calculates all technical indicators, cleans missing (NaN) rows, and returns a clean DataFrame.

    Order of Operations
    ------------
    1. Simple Moving Average (SMA)
    2. Exponential Moving Average (EMA)
    3. Relative Strength Index (RSI)
    4. MACD (Line, Signal, Histogram)
    5. Bollinger Bands (Middle, Upper, Lower)
    6. Daily Returns (Simple and Logarithmic)
    7. Volatility (Return Standard Deviation)
    8. Filtering out NaN values (if drop_na=True)

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing raw price data.
    column : str, optional
        Base price column (default: 'Close').
    drop_na : bool, optional
        Whether to drop NaN rows generated at the beginning of calculations (default: True).
    sma_windows : Sequence[int], optional
        SMA windows (default: (7, 21)).
    ema_span : int, optional
        EMA window (default: 14).
    rsi_period : int, optional
        RSI period (default: 14).
    macd_fast : int, optional
        MACD fast EMA period (default: 12).
    macd_slow : int, optional
        MACD slow EMA period (default: 26).
    macd_signal : int, optional
        MACD signal EMA period (default: 9).
    bb_window : int, optional
        Bollinger Bands window size (default: 20).
    bb_num_std : float, optional
        Bollinger Bands standard deviation multiplier (default: 2.0).
    volatility_window : int, optional
        Volatility window size (default: 20).

    Returns
    -------
    pd.DataFrame
        Clean DataFrame containing all features with reset indices.
    """
    _validate_close_column(df, column)

    # 1. SMA calculation
    res = add_sma(df, windows=sma_windows, column=column)

    # 2. EMA calculation
    res = add_ema(res, span=ema_span, column=column)

    # 3. RSI calculation
    res = add_rsi(res, period=rsi_period, column=column)

    # 4. MACD calculation
    res = add_macd(
        res,
        fast=macd_fast,
        slow=macd_slow,
        signal=macd_signal,
        column=column,
    )

    # 5. Bollinger Bands calculation
    res = add_bollinger_bands(
        res,
        window=bb_window,
        num_std=bb_num_std,
        column=column,
    )

    # 6. Daily Returns calculation
    res = add_daily_returns(res, column=column)

    # 7. Volatility calculation
    res = add_volatility(res, window=volatility_window, column=column)

    # 8. Clean NaN values caused by initial window lags
    if drop_na:
        res = res.dropna().reset_index(drop=True)

    return res


def get_feature_columns(
    df: pd.DataFrame | None = None,
    include_close: bool = True,
) -> list[str]:
    """
    Returns a list of feature column names to be used for model training or analysis.
    The 'Date' column is excluded in any case.

    Parameters
    ----------
    df : pd.DataFrame, optional
        DataFrame from which to extract features. If not specified, a default
        column list is returned.
    include_close : bool, optional
        Whether to include the 'Close' column in the feature list (default: True).

    Returns
    -------
    list[str]
        List of feature column names.

    Examples
    --------
    >>> cols = get_feature_columns()
    >>> 'SMA_7' in cols and 'Date' not in cols
    True
    """
    if df is not None:
        # Get columns other than 'Date' from the specified DataFrame
        excluded = {"date", "index"}
        cols = [
            col for col in df.columns
            if str(col).strip().lower() not in excluded
        ]
        if not include_close:
            cols = [col for col in cols if col != "Close"]
        return cols

    # Default indicator column list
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
# Test and validation with sample data when executed directly
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 70)
    print("🧪 feature_engineering.py — Validation and Test Run")
    print("=" * 70)

    # Generate a 100-day synthetic stock price series
    np.random.seed(42)
    n_days = 100
    dates = pd.date_range(start="2024-01-01", periods=n_days, freq="B")

    # Realistic price simulation with Geometric Brownian Motion (GBM)
    daily_returns = np.random.normal(loc=0.0005, scale=0.015, size=n_days)
    price_path = 150.0 * np.cumprod(1.0 + daily_returns)

    sample_df = pd.DataFrame({
        "Date": dates,
        "Close": price_path,
    })

    print(f"\n📊 Raw data shape: {sample_df.shape}")
    print("First 5 rows:")
    print(sample_df.head())

    # Calculate all features
    df_features = add_all_features(sample_df)
    feature_cols = get_feature_columns(df_features)

    print(f"\n✨ Shape After Feature Engineering: {df_features.shape}")
    print(f"📌 Number of Detected Features: {len(feature_cols)}")
    print(f"📋 Feature List:\n   {feature_cols}")

    print("\n📈 First 5 Rows (Features):")
    print(df_features.head())

    print("\n🔍 Summary Statistics:")
    print(df_features[feature_cols].describe().round(4).T)

    # Quick assertion tests
    assert not df_features.isnull().values.any(), "DataFrame must not contain NaN values!"
    assert all(col in df_features.columns for col in feature_cols), "All features must be present!"
    assert "Date" not in feature_cols, "'Date' column must not be in the feature list!"
    assert len(df_features) > 0, "Cleaned data must not be empty!"

    print("\n" + "=" * 70)
    print("✅ All technical indicator calculations and assertion checks passed successfully!")
    print("=" * 70)
