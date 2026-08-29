"""
visualize.py
============
Production-grade Matplotlib-based visualization module for the stock price prediction project.

This module provides 6 high-resolution plotting functions for time series analysis, model training losses,
prediction performances, residual analysis, and error autocorrelations, as well as a helper function
to run them all at once.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Matplotlib Theme and Style Settings
# ---------------------------------------------------------------------------
# Try seaborn style by default; if unavailable, fallback to ggplot theme
try:
    plt.style.use("seaborn-v0_8-whitegrid")
except Exception:
    plt.style.use("ggplot")

# ---------------------------------------------------------------------------
# Consistent Color Palette
# ---------------------------------------------------------------------------
COLORS: dict[str, str] = {
    "actual": "#1f77b4",       # Blue: Actual Values
    "lstm": "#ff7f0e",         # Orange: Standard LSTM
    "gru": "#2ca02c",          # Green: GRU Model
    "bilstm": "#d62728",       # Red: Bidirectional LSTM (BiLSTM)
    "transformer": "#9467bd",  # Purple: Transformer / Attention-Based Model
}

# Alternative color pool for non-standard model names
_FALLBACK_PALETTE: list[str] = [
    "#8c564b",  # Brown
    "#e377c2",  # Pink
    "#7f7f7f",  # Gray
    "#bcbd22",  # Olive Green
    "#17becf",  # Cyan
]


# ---------------------------------------------------------------------------
# Helper Internal Functions (Helper Utilities)
# ---------------------------------------------------------------------------
def _get_model_color(model_name: str, index: int = 0) -> str:
    """
    Returns the corporate color code corresponding to the model name.
    If the model name is not defined, selects a color from the fallback palette.

    Parameters
    ----------
    model_name : str
        Name of the model (e.g. 'lstm', 'gru', 'bilstm', 'transformer').
    index : int, optional
        Sequence number for the fallback palette (default: 0).

    Returns
    -------
    str
        HEX color code (e.g. '#ff7f0e').
    """
    clean_name = model_name.lower().strip()
    if clean_name in COLORS:
        return COLORS[clean_name]

    # Look at the root name by extracting suffixes like '_val' or '_test'
    for key, color in COLORS.items():
        if key in clean_name:
            return color

    return _FALLBACK_PALETTE[index % len(_FALLBACK_PALETTE)]


def _compute_autocorrelation(series: np.ndarray, max_lag: int = 30) -> np.ndarray:
    """
    Computes autocorrelation coefficients (ACF) between 1..max_lag for a 1D time series.

    Parameters
    ----------
    series : np.ndarray
        1D error or residual value series to examine.
    max_lag : int, optional
        Maximum lag step to compute (default: 30).

    Returns
    -------
    np.ndarray
        Array of autocorrelation values of length max_lag.
    """
    s = np.asarray(series, dtype=np.float64).flatten()
    n = len(s)
    if n <= 1:
        return np.zeros(max_lag, dtype=np.float64)

    mean = np.mean(s)
    variance = np.var(s)
    if variance < 1e-12:
        return np.zeros(max_lag, dtype=np.float64)

    s_centered = s - mean
    acf = np.zeros(max_lag, dtype=np.float64)
    for lag in range(1, max_lag + 1):
        if lag < n:
            covariance = np.sum(s_centered[:-lag] * s_centered[lag:]) / n
            acf[lag - 1] = covariance / variance
        else:
            acf[lag - 1] = 0.0
    return acf


def _compute_kde(data: np.ndarray, num_points: int = 250) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes Gaussian Kernel Density Estimation (KDE) for the given data distribution.
    Uses `scipy.stats.gaussian_kde` if Scipy is installed; otherwise computes density
    over pure NumPy using Silverman's bandwidth rule.

    Parameters
    ----------
    data : np.ndarray
        1D data series to compute density for.
    num_points : int, optional
        Number of curve evaluation points (default: 250).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (x_eval, y_kde) evaluation axis and corresponding probability densities.
    """
    clean_data = np.asarray(data, dtype=np.float64).flatten()
    clean_data = clean_data[~np.isnan(clean_data)]
    if len(clean_data) < 2:
        x_eval = np.linspace(-1.0, 1.0, num_points)
        return x_eval, np.zeros_like(x_eval)

    min_val, max_val = np.min(clean_data), np.max(clean_data)
    std_val = np.std(clean_data)
    if std_val < 1e-6:
        std_val = 1e-3

    # Determine extended range
    margin = 3.0 * std_val
    x_eval = np.linspace(min_val - margin, max_val + margin, num_points)

    try:
        from scipy.stats import gaussian_kde
        kde = gaussian_kde(clean_data)
        y_eval = kde(x_eval)
    except Exception:
        # NumPy-based Silverman bandwidth approach
        n = len(clean_data)
        bandwidth = 1.06 * std_val * (n ** (-0.2))
        if bandwidth < 1e-6:
            bandwidth = 0.1
        u = (x_eval[:, np.newaxis] - clean_data[np.newaxis, :]) / bandwidth
        y_eval = np.sum(np.exp(-0.5 * (u ** 2)) / (np.sqrt(2 * np.pi) * bandwidth), axis=1) / n

    return x_eval, y_eval


# ---------------------------------------------------------------------------
# 1. Raw Prices and Indicators Plot
# ---------------------------------------------------------------------------
def plot_raw_prices(df: pd.DataFrame, save_path: str | Path) -> None:
    """
    Visualizes and saves the stock closing price (Close), 7 and 21-day simple moving
    averages (SMA), and Bollinger Bands if available in a single plot.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing 'Close' (or 'close') column. Optionally can contain
        'Date', 'SMA_7', 'SMA_21', 'BB_Upper', 'BB_Lower' columns.
    save_path : str | Path
        File path where the plot will be saved.

    Returns
    -------
    None
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # Detect the close column
    close_col = "Close" if "Close" in df.columns else "close"
    if close_col not in df.columns:
        raise ValueError(f"Column '{close_col}' not found in DataFrame.")

    # Time axis (Date column or index)
    if "Date" in df.columns:
        x_axis = pd.to_datetime(df["Date"])
    elif "date" in df.columns:
        x_axis = pd.to_datetime(df["date"])
    else:
        x_axis = df.index

    # Dynamically compute SMA columns if not available
    sma_7 = df["SMA_7"] if "SMA_7" in df.columns else df[close_col].rolling(window=7).mean()
    sma_21 = df["SMA_21"] if "SMA_21" in df.columns else df[close_col].rolling(window=21).mean()

    fig, ax = plt.subplots(figsize=(14, 6), dpi=150)

    # Shade Bollinger Bands if available
    bb_upper_col = "BB_Upper" if "BB_Upper" in df.columns else ("bb_upper" if "bb_upper" in df.columns else None)
    bb_lower_col = "BB_Lower" if "BB_Lower" in df.columns else ("bb_lower" if "bb_lower" in df.columns else None)

    if bb_upper_col and bb_lower_col:
        ax.fill_between(
            x_axis,
            df[bb_lower_col],
            df[bb_upper_col],
            color="#aec7e8",
            alpha=0.35,
            label="Bollinger Bands (Upper/Lower)",
        )
        ax.plot(x_axis, df[bb_upper_col], color="#1f77b4", linestyle=":", linewidth=0.9, alpha=0.6)
        ax.plot(x_axis, df[bb_lower_col], color="#1f77b4", linestyle=":", linewidth=0.9, alpha=0.6)

    # Main price and moving average lines
    ax.plot(x_axis, df[close_col], label="Closing Price (Close)", color=COLORS["actual"], linewidth=1.6)
    ax.plot(x_axis, sma_7, label="7-Day SMA (Short Term)", color=COLORS["lstm"], linewidth=1.3, linestyle="--")
    ax.plot(x_axis, sma_21, label="21-Day SMA (Medium Term)", color=COLORS["gru"], linewidth=1.3, linestyle="-.")

    # Axis and title formatting
    ax.set_title("Stock Price History and Technical Indicators (SMA & Bollinger)", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("Price (USD)", fontsize=12)
    ax.legend(loc="upper left", frameon=True, fontsize=10, framealpha=0.9)
    ax.grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"📊 Price history plot saved → {save_path}")


# ---------------------------------------------------------------------------
# 2. Training and Validation Loss Plot
# ---------------------------------------------------------------------------
def plot_training_loss(loss_dict: dict[str, list[float]], save_path: str | Path) -> None:
    """
    Compares training and (if any) validation loss curves of models by plotting
    on a logarithmic Y axis.

    Parameters
    ----------
    loss_dict : dict[str, list[float]]
        Dictionary containing model names and epoch-based loss values.
        E.g.: {'lstm': [...], 'lstm_val': [...], 'gru': [...]}
    save_path : str | Path
        File path where the plot will be saved.

    Returns
    -------
    None
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(14, 6), dpi=150)

    # Separate training and validation keys
    val_keys = {k for k in loss_dict if k.endswith("_val") or k.endswith("_val_loss") or k.endswith("_test")}
    train_keys = [k for k in loss_dict if k not in val_keys]

    for idx, model_name in enumerate(train_keys):
        train_loss = loss_dict[model_name]
        epochs = np.arange(1, len(train_loss) + 1)
        color = _get_model_color(model_name, idx)

        # Training loss curve (solid line)
        ax.plot(
            epochs,
            train_loss,
            label=f"{model_name.upper()} (Training)",
            color=color,
            linewidth=1.8,
            linestyle="-",
        )

        # Plot validation loss if available (dashed line)
        val_candidate_1 = f"{model_name}_val"
        val_candidate_2 = f"{model_name}_val_loss"
        matched_val_key = val_candidate_1 if val_candidate_1 in loss_dict else (val_candidate_2 if val_candidate_2 in loss_dict else None)

        if matched_val_key:
            val_loss = loss_dict[matched_val_key]
            val_epochs = np.arange(1, len(val_loss) + 1)
            ax.plot(
                val_epochs,
                val_loss,
                label=f"{model_name.upper()} (Validation)",
                color=color,
                linewidth=1.5,
                linestyle="--",
                alpha=0.85,
            )

    # Add remaining independent validation curves
    handled_val = {f"{k}_val" for k in train_keys} | {f"{k}_val_loss" for k in train_keys}
    remaining_vals = val_keys - handled_val
    for idx, v_key in enumerate(remaining_vals):
        v_loss = loss_dict[v_key]
        epochs = np.arange(1, len(v_loss) + 1)
        color = _get_model_color(v_key, idx + len(train_keys))
        ax.plot(
            epochs,
            v_loss,
            label=f"{v_key.upper()}",
            color=color,
            linewidth=1.5,
            linestyle=":",
        )

    # Logarithmic Y axis and style
    ax.set_yscale("log")
    ax.set_title("Training and Validation Loss by Models (Loss - Logarithmic Scale)", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("MSE Loss (Log Scale)", fontsize=12)
    ax.legend(loc="upper right", frameon=True, fontsize=10, framealpha=0.9)
    ax.grid(True, which="both", linestyle="--", alpha=0.5)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"📊 Training loss plot saved → {save_path}")


# ---------------------------------------------------------------------------
# 3. Actual vs. Predicted Comparison Plot
# ---------------------------------------------------------------------------
def plot_actual_vs_predicted(
    actuals: np.ndarray | Sequence[float],
    predictions_dict: dict[str, np.ndarray],
    save_path: str | Path,
    dates: Any = None,
) -> None:
    """
    Compares actual stock prices with predictions of all models and
    confidence interval shading.

    Parameters
    ----------
    actuals : np.ndarray | Sequence[float]
        Actual test prices array (1D or 2D).
    predictions_dict : dict[str, np.ndarray]
        Model name -> Prediction array mapping.
    save_path : str | Path
        File path where the plot will be saved.
    dates : Any, optional
        Date array for X axis. If not provided, time steps are used.

    Returns
    -------
    None
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    y_true = np.asarray(actuals, dtype=np.float64).flatten()
    n_samples = len(y_true)

    # X axis determination
    if dates is not None and len(dates) == n_samples:
        x_axis = pd.to_datetime(dates) if not isinstance(dates, pd.DatetimeIndex) else dates
        x_label = "Date"
    else:
        x_axis = np.arange(n_samples)
        x_label = "Time Step (Days)"

    fig, ax = plt.subplots(figsize=(14, 6), dpi=150)

    # Dynamic confidence interval around actual values (±1.96 standard deviation band)
    # A 5-day rolling standard deviation is calculated to reflect local fluctuation
    rolling_std = pd.Series(y_true).rolling(window=5, min_periods=1).std().values
    if np.isnan(rolling_std).all() or np.nanmean(rolling_std) < 1e-4:
        rolling_std = np.full_like(y_true, fill_value=np.std(y_true) * 0.05)

    upper_ci = y_true + 1.96 * rolling_std
    lower_ci = np.maximum(0.0, y_true - 1.96 * rolling_std)

    ax.fill_between(
        x_axis,
        lower_ci,
        upper_ci,
        color=COLORS["actual"],
        alpha=0.18,
        label="Confidence Interval (±1.96σ)",
    )

    # Actual price curve
    ax.plot(
        x_axis,
        y_true,
        label="Actual Price (Actual)",
        color=COLORS["actual"],
        linewidth=2.0,
        zorder=4,
    )

    # Prediction curves of models
    linestyles = ["--", "-.", ":", (0, (3, 1, 1, 1))]
    for idx, (model_name, preds) in enumerate(predictions_dict.items()):
        y_pred = np.asarray(preds, dtype=np.float64).flatten()[:n_samples]
        color = _get_model_color(model_name, idx)
        ls = linestyles[idx % len(linestyles)]

        ax.plot(
            x_axis,
            y_pred,
            label=f"{model_name.upper()} Prediction",
            color=color,
            linewidth=1.5,
            linestyle=ls,
            alpha=0.9,
            zorder=3,
        )

    # Axis labels and title
    ax.set_title("Actual Price vs. Model Predictions Comparison (Test Period)", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel(x_label, fontsize=12)
    ax.set_ylabel("Closing Price (USD)", fontsize=12)
    ax.legend(loc="upper left", frameon=True, fontsize=10, framealpha=0.9)
    ax.grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"📊 Actual vs. Predicted plot saved → {save_path}")


# ---------------------------------------------------------------------------
# 4. Residuals Analysis Plot (2x1 Panel)
# ---------------------------------------------------------------------------
def plot_residuals(
    actuals: np.ndarray | Sequence[float],
    predictions_dict: dict[str, np.ndarray],
    save_path: str | Path,
) -> None:
    """
    Presents model residuals (Residuals = Actual - Predicted) as a 2-panel plot:
    1. Top Panel: Residual scatter plot over time (Scatter).
    2. Bottom Panel: Residual error distribution and smooth KDE density curve.

    Parameters
    ----------
    actuals : np.ndarray | Sequence[float]
        Actual test prices.
    predictions_dict : dict[str, np.ndarray]
        Model name -> Prediction array mapping.
    save_path : str | Path
        File path where the plot will be saved.

    Returns
    -------
    None
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    y_true = np.asarray(actuals, dtype=np.float64).flatten()
    time_steps = np.arange(len(y_true))

    fig, (ax_top, ax_bottom) = plt.subplots(2, 1, figsize=(14, 8), dpi=150)

    # Top Panel: Zero error reference line
    ax_top.axhline(0, color="black", linestyle="--", linewidth=1.2, alpha=0.7, label="Zero Error (Zero Line)")

    # Bottom Panel: Zero error reference line
    ax_bottom.axvline(0, color="black", linestyle="--", linewidth=1.2, alpha=0.7, label="Zero Error Reference")

    for idx, (model_name, preds) in enumerate(predictions_dict.items()):
        y_pred = np.asarray(preds, dtype=np.float64).flatten()[: len(y_true)]
        residuals = y_true - y_pred
        color = _get_model_color(model_name, idx)

        # 1. Top Panel: Scatter plot
        ax_top.scatter(
            time_steps,
            residuals,
            color=color,
            alpha=0.55,
            s=24,
            label=f"{model_name.upper()} Residuals",
            edgecolors="none",
        )

        # 2. Bottom Panel: Histogram and KDE
        ax_bottom.hist(
            residuals,
            bins=30,
            density=True,
            alpha=0.25,
            color=color,
            edgecolor="none",
        )
        x_kde, y_kde = _compute_kde(residuals)
        ax_bottom.plot(
            x_kde,
            y_kde,
            color=color,
            linewidth=2.0,
            label=f"{model_name.upper()} KDE Distribution",
        )

    # Top panel format
    ax_top.set_title(r"Residuals Over Time (Residuals: $y - \hat{y}$)", fontsize=13, fontweight="bold")
    ax_top.set_xlabel("Time Step (Days)", fontsize=11)
    ax_top.set_ylabel("Residual Error (USD)", fontsize=11)
    ax_top.legend(loc="upper right", frameon=True, fontsize=9, framealpha=0.9)
    ax_top.grid(True, linestyle="--", alpha=0.5)

    # Bottom panel format
    ax_bottom.set_title("Residual Error Histogram and Density Curve (KDE)", fontsize=13, fontweight="bold")
    ax_bottom.set_xlabel("Residual Error Value (USD)", fontsize=11)
    ax_bottom.set_ylabel("Probability Density (Density)", fontsize=11)
    ax_bottom.legend(loc="upper right", frameon=True, fontsize=9, framealpha=0.9)
    ax_bottom.grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"📊 Residual analysis plot saved → {save_path}")


# ---------------------------------------------------------------------------
# 5. Lag and Error Autocorrelation Analysis Plot
# ---------------------------------------------------------------------------
def plot_lag_analysis(
    actuals: np.ndarray | Sequence[float],
    predictions_dict: dict[str, np.ndarray],
    save_path: str | Path,
    max_lag: int = 30,
) -> None:
    """
    Plots the autocorrelation coefficients (ACF) between 1..max_lag of models'
    prediction errors as a bar plot. Tests for systematic lag or serial correlation.

    Parameters
    ----------
    actuals : np.ndarray | Sequence[float]
        Actual test prices.
    predictions_dict : dict[str, np.ndarray]
        Model name -> Prediction array mapping.
    save_path : str | Path
        File path where the plot will be saved.
    max_lag : int, optional
        Maximum number of lags to examine (default: 30).

    Returns
    -------
    None
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    y_true = np.asarray(actuals, dtype=np.float64).flatten()
    n_samples = len(y_true)
    num_models = len(predictions_dict)
    lags = np.arange(1, max_lag + 1)

    fig, ax = plt.subplots(figsize=(14, 6), dpi=150)

    # Group bar widths
    total_group_width = 0.8
    bar_width = total_group_width / max(num_models, 1)

    for idx, (model_name, preds) in enumerate(predictions_dict.items()):
        y_pred = np.asarray(preds, dtype=np.float64).flatten()[:n_samples]
        errors = y_true - y_pred
        acf_values = _compute_autocorrelation(errors, max_lag=max_lag)

        # Set x positions of the bars
        x_offsets = lags - (total_group_width / 2.0) + (idx + 0.5) * bar_width
        color = _get_model_color(model_name, idx)

        ax.bar(
            x_offsets,
            acf_values,
            width=bar_width,
            color=color,
            alpha=0.85,
            label=f"{model_name.upper()} Error Autocorrelation",
        )

    # 95% confidence interval bounds for white noise hypothesis: ± 1.96 / sqrt(N)
    ci_bound = 1.96 / np.sqrt(max(n_samples, 1))
    ax.axhline(ci_bound, color="red", linestyle="--", linewidth=1.2, alpha=0.8, label=f"95% Confidence Bound (±{ci_bound:.3f})")
    ax.axhline(-ci_bound, color="red", linestyle="--", linewidth=1.2, alpha=0.8)
    ax.axhline(0, color="black", linestyle="-", linewidth=0.8, alpha=0.5)

    # Axis settings
    ax.set_xlim(0.3, max_lag + 0.7)
    ax.set_xticks(lags)
    ax.set_title("Autocorrelation Analysis of Prediction Errors (Systematic Delay & Lag)", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Lag Step (Lag)", fontsize=12)
    ax.set_ylabel("Autocorrelation Coefficient (ACF)", fontsize=12)
    ax.legend(loc="upper right", frameon=True, fontsize=10, framealpha=0.9)
    ax.grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"📊 Lag analysis plot saved → {save_path}")


# ---------------------------------------------------------------------------
# 6. Prediction Error Over Time and Cumulative Error Plot (2x1 Panel)
# ---------------------------------------------------------------------------
def plot_prediction_error_over_time(
    actuals: np.ndarray | Sequence[float],
    predictions_dict: dict[str, np.ndarray],
    save_path: str | Path,
) -> None:
    """
    Visualizes absolute error development over time and cumulative error in 2 panels:
    1. Top Panel: Instantaneous absolute error (|Actual - Predicted|) and high error regions.
    2. Bottom Panel: Cumulative absolute error accumulation (Total error growth rate).

    Parameters
    ----------
    actuals : np.ndarray | Sequence[float]
        Actual test prices.
    predictions_dict : dict[str, np.ndarray]
        Model name -> Prediction array mapping.
    save_path : str | Path
        File path where the plot will be saved.

    Returns
    -------
    None
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    y_true = np.asarray(actuals, dtype=np.float64).flatten()
    time_steps = np.arange(len(y_true))

    fig, (ax_top, ax_bottom) = plt.subplots(2, 1, figsize=(14, 8), dpi=150)

    for idx, (model_name, preds) in enumerate(predictions_dict.items()):
        y_pred = np.asarray(preds, dtype=np.float64).flatten()[: len(y_true)]
        abs_error = np.abs(y_true - y_pred)
        cum_error = np.cumsum(abs_error)
        color = _get_model_color(model_name, idx)

        # 1. Top Panel: Absolute Error
        ax_top.plot(
            time_steps,
            abs_error,
            label=f"{model_name.upper()} (Avg. MAE: {np.mean(abs_error):.2f})",
            color=color,
            linewidth=1.4,
            alpha=0.85,
        )

        # 2. Bottom Panel: Cumulative Error
        ax_bottom.plot(
            time_steps,
            cum_error,
            label=f"{model_name.upper()} Cumulative Error",
            color=color,
            linewidth=1.8,
        )

    # Highlight high error regions (overall mean + 1.5 sigma threshold for the top panel)
    all_abs_errors = [np.abs(y_true - np.asarray(p).flatten()[: len(y_true)]) for p in predictions_dict.values()]
    if all_abs_errors:
        mean_profile = np.mean(all_abs_errors, axis=0)
        threshold = np.mean(mean_profile) + 1.5 * np.std(mean_profile)
        ax_top.axhline(
            threshold,
            color="darkred",
            linestyle=":",
            linewidth=1.2,
            label=f"High Error Threshold (Mean + 1.5σ: {threshold:.2f})",
        )
        high_error_mask = mean_profile > threshold
        if np.any(high_error_mask):
            ax_top.fill_between(
                time_steps,
                0,
                np.max(all_abs_errors),
                where=high_error_mask,
                color="red",
                alpha=0.1,
                label="Critical Volatility / High Error Area",
            )

    # Top Panel formatting
    ax_top.set_title(r"Absolute Error Development Over Time (MAE: $|y - \hat{y}|$)", fontsize=13, fontweight="bold")
    ax_top.set_xlabel("Time Step (Days)", fontsize=11)
    ax_top.set_ylabel("Absolute Error (USD)", fontsize=11)
    ax_top.legend(loc="upper right", frameon=True, fontsize=9, framealpha=0.9)
    ax_top.grid(True, linestyle="--", alpha=0.5)

    # Bottom Panel formatting
    ax_bottom.set_title(r"Cumulative Absolute Error Accumulation ($\sum |y - \hat{y}|$)", fontsize=13, fontweight="bold")
    ax_bottom.set_xlabel("Time Step (Days)", fontsize=11)
    ax_bottom.set_ylabel("Cumulative Error (USD)", fontsize=11)
    ax_bottom.legend(loc="upper left", frameon=True, fontsize=9, framealpha=0.9)
    ax_bottom.grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"📊 Error analysis over time plot saved → {save_path}")


# ---------------------------------------------------------------------------
# 7. Main Function Generating All Plots (generate_all_plots)
# ---------------------------------------------------------------------------
def generate_all_plots(results: dict[str, Any], save_dir: Path | str) -> dict[str, Path]:
    """
    Automatically generates all 6 analysis plots by parsing required data
    from the results dictionary and saves them to the specified directory.

    Parameters
    ----------
    results : dict[str, Any]
        Result dictionary returned from the training and evaluation pipeline.
        Supported keys:
        - 'df' or 'dataframe': Raw price DataFrame.
        - 'loss_dict' or 'losses' or '*_losses': Loss histories.
        - 'actuals': Actual price values.
        - 'predictions_dict' or 'preds' or '*_preds': Model prediction arrays.
        - 'dates': Optional time series indices/dates.
    save_dir : Path | str
        Target folder path where the plots will be saved.

    Returns
    -------
    dict[str, Path]
        Map of generated plot names and file paths.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    generated_plots: dict[str, Path] = {}

    print("\n" + "=" * 65)
    print(f"📈 GENERATING ALL VISUALIZATIONS → {save_dir.resolve()}")
    print("=" * 65)

    # 1. Raw Prices Plot
    df = results.get("df", results.get("dataframe"))
    if df is not None and isinstance(df, pd.DataFrame):
        p_raw = save_dir / "raw_prices.png"
        plot_raw_prices(df=df, save_path=p_raw)
        generated_plots["raw_prices"] = p_raw

    # 2. Extract and Plot Loss Dictionary
    loss_dict = results.get("loss_dict", results.get("losses", {}))
    if not loss_dict:
        # Collect keys like 'lstm_losses', 'gru_losses' in the results dictionary
        loss_dict = {}
        for k, v in results.items():
            if k.endswith("_losses") or k.endswith("_loss"):
                clean_name = k.replace("_losses", "").replace("_loss", "")
                loss_dict[clean_name] = v

    if loss_dict:
        p_loss = save_dir / "training_loss.png"
        plot_training_loss(loss_dict=loss_dict, save_path=p_loss)
        generated_plots["training_loss"] = p_loss

    # 3. Extract Actual and Prediction Arrays
    actuals = results.get("actuals")
    predictions_dict = results.get("predictions_dict", results.get("preds", {}))

    if not predictions_dict:
        # Collect keys like 'lstm_preds', 'gru_preds' in the results dictionary
        predictions_dict = {}
        for k, v in results.items():
            if (k.endswith("_preds") or k.endswith("_predictions") or k.endswith("_actual")) and k != "predictions_actual":
                clean_name = k.replace("_preds", "").replace("_predictions", "").replace("_actual", "")
                predictions_dict[clean_name] = v

    # If single model predictions arrived and predictions_actual is present
    if not predictions_dict and "predictions_actual" in results:
        predictions_dict["model"] = results["predictions_actual"]

    dates = results.get("dates")

    # If actual and prediction data are present, generate the remaining 4 plots
    if actuals is not None and predictions_dict:
        # 3. Actual vs. Predicted
        p_avp = save_dir / "actual_vs_predicted.png"
        plot_actual_vs_predicted(
            actuals=actuals,
            predictions_dict=predictions_dict,
            save_path=p_avp,
            dates=dates,
        )
        generated_plots["actual_vs_predicted"] = p_avp

        # 4. Residuals
        p_res = save_dir / "residuals.png"
        plot_residuals(
            actuals=actuals,
            predictions_dict=predictions_dict,
            save_path=p_res,
        )
        generated_plots["residuals"] = p_res

        # 5. Lag Analysis
        p_lag = save_dir / "lag_analysis.png"
        plot_lag_analysis(
            actuals=actuals,
            predictions_dict=predictions_dict,
            save_path=p_lag,
        )
        generated_plots["lag_analysis"] = p_lag

        # 6. Prediction Error Over Time
        p_err = save_dir / "error_over_time.png"
        plot_prediction_error_over_time(
            actuals=actuals,
            predictions_dict=predictions_dict,
            save_path=p_err,
        )
        generated_plots["error_over_time"] = p_err

    print("=" * 65)
    print(f"✅ Total {len(generated_plots)} plots successfully generated.")
    print("=" * 65 + "\n")

    return generated_plots


# ---------------------------------------------------------------------------
# Direct Execution & Synthetic Data Test Block (__main__)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("🚀 Testing visualization module with synthetic data...")

    # Set the output folder
    output_dir = Path(__file__).resolve().parent.parent / "results" / "visualizations"

    # Generate synthetic time series and price data (500 business days)
    np.random.seed(42)
    n_days = 500
    date_range = pd.date_range(end="2026-08-20", periods=n_days, freq="B")

    # Geometric Brownian Motion-like price series
    returns = np.random.normal(loc=0.0005, scale=0.015, size=n_days)
    price_series = 150.0 * np.cumprod(1 + returns)

    df_synthetic = pd.DataFrame(
        {
            "Date": date_range,
            "Close": price_series,
        }
    )
    # Technical indicators
    df_synthetic["SMA_7"] = df_synthetic["Close"].rolling(7).mean()
    df_synthetic["SMA_21"] = df_synthetic["Close"].rolling(21).mean()
    rolling_20_std = df_synthetic["Close"].rolling(20).std()
    rolling_20_sma = df_synthetic["Close"].rolling(20).mean()
    df_synthetic["BB_Upper"] = rolling_20_sma + (2 * rolling_20_std)
    df_synthetic["BB_Lower"] = rolling_20_sma - (2 * rolling_20_std)

    # Separate the last 100 days for the test set
    test_len = 100
    synth_actuals = df_synthetic["Close"].values[-test_len:]
    synth_dates = df_synthetic["Date"].values[-test_len:]

    # Realistic prediction simulations for 4 different models
    synth_preds = {
        "lstm": synth_actuals * np.random.normal(1.002, 0.012, size=test_len),
        "gru": synth_actuals * np.random.normal(1.001, 0.010, size=test_len),
        "bilstm": synth_actuals * np.random.normal(0.999, 0.008, size=test_len),
        "transformer": synth_actuals * np.random.normal(1.000, 0.006, size=test_len),
    }

    # Training and validation losses simulation (100 Epochs)
    epochs_count = 100
    synth_losses = {}
    for model_name, decay_rate, base_loss in [
        ("lstm", 0.04, 0.08),
        ("gru", 0.045, 0.07),
        ("bilstm", 0.05, 0.05),
        ("transformer", 0.06, 0.03),
    ]:
        epochs_arr = np.arange(epochs_count)
        # Training loss
        train_l = base_loss * np.exp(-decay_rate * epochs_arr) + np.random.normal(0, 0.001, epochs_count)
        train_l = np.maximum(train_l, 0.0005).tolist()
        synth_losses[model_name] = train_l

        # Validation loss
        val_l = (base_loss * 1.1) * np.exp(-decay_rate * 0.9 * epochs_arr) + np.random.normal(0, 0.0015, epochs_count)
        val_l = np.maximum(val_l, 0.0008).tolist()
        synth_losses[f"{model_name}_val"] = val_l

    # Create results payload
    results_payload = {
        "df": df_synthetic,
        "actuals": synth_actuals,
        "predictions_dict": synth_preds,
        "loss_dict": synth_losses,
        "dates": synth_dates,
    }

    # Generate all plots at once
    plots = generate_all_plots(results=results_payload, save_dir=output_dir)

    print("✨ Synthetic test completed. Generated files:")
    for plot_name, file_path in plots.items():
        print(f"  • {plot_name:<20} : {file_path}")
