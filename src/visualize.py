"""
visualize.py
============
Hisse senedi fiyat tahmin projesi için üretim kalitesinde (production-grade)
Matplotlib tabanlı görselleştirme modülü.

Bu modül, zaman serisi analizleri, model eğitim kayıpları, tahmin performansları,
artık değer analizleri ve hata otokorelasyonları için 6 adet yüksek çözünürlüklü
grafik fonksiyonu ve bunları tek seferde çalıştıran bir yardımcı fonksiyon sunar.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Matplotlib Tema ve Stil Ayarları
# ---------------------------------------------------------------------------
# Seaborn stilini varsayılan olarak dene; mevcut değilse ggplot temasına dön
try:
    plt.style.use("seaborn-v0_8-whitegrid")
except Exception:
    plt.style.use("ggplot")

# ---------------------------------------------------------------------------
# Tutarlı Renk Paleti (Color Palette)
# ---------------------------------------------------------------------------
COLORS: dict[str, str] = {
    "actual": "#1f77b4",       # Mavi: Gerçek Değerler
    "lstm": "#ff7f0e",         # Turuncu: Standart LSTM
    "gru": "#2ca02c",          # Yeşil: GRU Modeli
    "bilstm": "#d62728",       # Kırmızı: Çift Yönlü LSTM (BiLSTM)
    "transformer": "#9467bd",  # Mor: Transformer / Dikkat Tabanlı Model
}

# Standart dışı model isimleri için alternatif renk havuzu
_FALLBACK_PALETTE: list[str] = [
    "#8c564b",  # Kahverengi
    "#e377c2",  # Pembe
    "#7f7f7f",  # Gri
    "#bcbd22",  # Zeytin Yeşili
    "#17becf",  # Camgöbeği
]


# ---------------------------------------------------------------------------
# Yardımcı İç Fonksiyonlar (Helper Utilities)
# ---------------------------------------------------------------------------
def _get_model_color(model_name: str, index: int = 0) -> str:
    """
    Model adına karşılık gelen kurumsal renk kodunu döner.
    Eğer model adı tanımlı değilse yedek paletten bir renk seçer.

    Parameters
    ----------
    model_name : str
        Modelin adı (örn. 'lstm', 'gru', 'bilstm', 'transformer').
    index : int, optional
        Yedek palet için sıra numarası (varsayılan: 0).

    Returns
    -------
    str
        HEX renk kodu (örn. '#ff7f0e').
    """
    clean_name = model_name.lower().strip()
    if clean_name in COLORS:
        return COLORS[clean_name]

    # '_val' veya '_test' gibi ekleri ayıklayarak kök ada bak
    for key, color in COLORS.items():
        if key in clean_name:
            return color

    return _FALLBACK_PALETTE[index % len(_FALLBACK_PALETTE)]


def _compute_autocorrelation(series: np.ndarray, max_lag: int = 30) -> np.ndarray:
    """
    1D zaman serisi için 1..max_lag arasındaki otokorelasyon katsayılarını (ACF) hesaplar.

    Parameters
    ----------
    series : np.ndarray
        İncelenecek 1D hata veya artık değer serisi.
    max_lag : int, optional
        Hesaplanacak maksimum gecikme adımı (varsayılan: 30).

    Returns
    -------
    np.ndarray
        Uzunluğu max_lag olan otokorelasyon değerleri dizisi.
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
    Verilen veri dağılımı için Gauss Çekirdek Yoğunluk Tahmini (KDE) hesaplar.
    Scipy yüklü ise `scipy.stats.gaussian_kde` kullanır; aksi halde saf NumPy
    üzerinden Silverman bant genişliği kuralı ile yoğunluk hesaplar.

    Parameters
    ----------
    data : np.ndarray
        Yoğunluğu hesaplanacak 1D veri dizisi.
    num_points : int, optional
        Eğri değerlendirme nokta sayısı (varsayılan: 250).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (x_eval, y_kde) değerlendirme ekseni ve karşılık gelen olasılık yoğunlukları.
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

    # Genişletilmiş aralık belirle
    margin = 3.0 * std_val
    x_eval = np.linspace(min_val - margin, max_val + margin, num_points)

    try:
        from scipy.stats import gaussian_kde
        kde = gaussian_kde(clean_data)
        y_eval = kde(x_eval)
    except Exception:
        # NumPy tabanlı Silverman bant genişliği yaklaşımı
        n = len(clean_data)
        bandwidth = 1.06 * std_val * (n ** (-0.2))
        if bandwidth < 1e-6:
            bandwidth = 0.1
        u = (x_eval[:, np.newaxis] - clean_data[np.newaxis, :]) / bandwidth
        y_eval = np.sum(np.exp(-0.5 * (u ** 2)) / (np.sqrt(2 * np.pi) * bandwidth), axis=1) / n

    return x_eval, y_eval


# ---------------------------------------------------------------------------
# 1. Ham Fiyatlar ve Göstergeler Grafiği
# ---------------------------------------------------------------------------
def plot_raw_prices(df: pd.DataFrame, save_path: str | Path) -> None:
    """
    Hisse senedi kapanış fiyatını (Close), 7 ve 21 günlük hareketli ortalamaları (SMA)
    ve mevcutsa Bollinger Bantlarını tek bir grafikte görselleştirip kaydeder.

    Parameters
    ----------
    df : pd.DataFrame
        'Close' (veya 'close') sütununu içeren DataFrame. Opsiyonel olarak 'Date',
        'SMA_7', 'SMA_21', 'BB_Upper', 'BB_Lower' sütunları bulunabilir.
    save_path : str | Path
        Grafiğin kaydedileceği dosya yolu.

    Returns
    -------
    None
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # Kapanış sütununu tespit et
    close_col = "Close" if "Close" in df.columns else "close"
    if close_col not in df.columns:
        raise ValueError(f"DataFrame içerisinde '{close_col}' sütunu bulunamadı.")

    # Zaman ekseni (Date sütunu veya index)
    if "Date" in df.columns:
        x_axis = pd.to_datetime(df["Date"])
    elif "date" in df.columns:
        x_axis = pd.to_datetime(df["date"])
    else:
        x_axis = df.index

    # SMA sütunları mevcut değilse dinamik olarak hesapla
    sma_7 = df["SMA_7"] if "SMA_7" in df.columns else df[close_col].rolling(window=7).mean()
    sma_21 = df["SMA_21"] if "SMA_21" in df.columns else df[close_col].rolling(window=21).mean()

    fig, ax = plt.subplots(figsize=(14, 6), dpi=150)

    # Bollinger Bantları mevcutsa gölgelendir
    bb_upper_col = "BB_Upper" if "BB_Upper" in df.columns else ("bb_upper" if "bb_upper" in df.columns else None)
    bb_lower_col = "BB_Lower" if "BB_Lower" in df.columns else ("bb_lower" if "bb_lower" in df.columns else None)

    if bb_upper_col and bb_lower_col:
        ax.fill_between(
            x_axis,
            df[bb_lower_col],
            df[bb_upper_col],
            color="#aec7e8",
            alpha=0.35,
            label="Bollinger Bantları (Üst/Alt)",
        )
        ax.plot(x_axis, df[bb_upper_col], color="#1f77b4", linestyle=":", linewidth=0.9, alpha=0.6)
        ax.plot(x_axis, df[bb_lower_col], color="#1f77b4", linestyle=":", linewidth=0.9, alpha=0.6)

    # Ana fiyat ve hareketli ortalama çizgileri
    ax.plot(x_axis, df[close_col], label="Kapanış Fiyatı (Close)", color=COLORS["actual"], linewidth=1.6)
    ax.plot(x_axis, sma_7, label="7 Günlük SMA (Kısa Vade)", color=COLORS["lstm"], linewidth=1.3, linestyle="--")
    ax.plot(x_axis, sma_21, label="21 Günlük SMA (Orta Vade)", color=COLORS["gru"], linewidth=1.3, linestyle="-.")

    # Eksen ve başlık düzenlemeleri
    ax.set_title("Hisse Senedi Fiyat Geçmişi ve Teknik Göstergeler (SMA & Bollinger)", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Tarih", fontsize=12)
    ax.set_ylabel("Fiyat (USD)", fontsize=12)
    ax.legend(loc="upper left", frameon=True, fontsize=10, framealpha=0.9)
    ax.grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"📊 Fiyat geçmişi grafiği kaydedildi → {save_path}")


# ---------------------------------------------------------------------------
# 2. Eğitim ve Doğrulama Kaybı Grafiği
# ---------------------------------------------------------------------------
def plot_training_loss(loss_dict: dict[str, list[float]], save_path: str | Path) -> None:
    """
    Modellerin eğitim ve (varsa) doğrulama kayıp eğrilerini logaritmik Y ekseninde
    çizerek karşılaştırır.

    Parameters
    ----------
    loss_dict : dict[str, list[float]]
        Model adlarını ve epoch bazlı kayıp değerlerini içeren sözlük.
        Örn: {'lstm': [...], 'lstm_val': [...], 'gru': [...]}
    save_path : str | Path
        Grafiğin kaydedileceği dosya yolu.

    Returns
    -------
    None
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(14, 6), dpi=150)

    # Eğitim ve doğrulama anahtarlarını ayrıştır
    val_keys = {k for k in loss_dict if k.endswith("_val") or k.endswith("_val_loss") or k.endswith("_test")}
    train_keys = [k for k in loss_dict if k not in val_keys]

    for idx, model_name in enumerate(train_keys):
        train_loss = loss_dict[model_name]
        epochs = np.arange(1, len(train_loss) + 1)
        color = _get_model_color(model_name, idx)

        # Eğitim kaybı eğrisi (düz çizgi)
        ax.plot(
            epochs,
            train_loss,
            label=f"{model_name.upper()} (Eğitim)",
            color=color,
            linewidth=1.8,
            linestyle="-",
        )

        # Doğrulama kaybı mevcutsa çiz (kesikli çizgi)
        val_candidate_1 = f"{model_name}_val"
        val_candidate_2 = f"{model_name}_val_loss"
        matched_val_key = val_candidate_1 if val_candidate_1 in loss_dict else (val_candidate_2 if val_candidate_2 in loss_dict else None)

        if matched_val_key:
            val_loss = loss_dict[matched_val_key]
            val_epochs = np.arange(1, len(val_loss) + 1)
            ax.plot(
                val_epochs,
                val_loss,
                label=f"{model_name.upper()} (Doğrulama)",
                color=color,
                linewidth=1.5,
                linestyle="--",
                alpha=0.85,
            )

    # Bağımsız kalan doğrulama eğrilerini de ekle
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

    # Logaritmik Y ekseni ve stil
    ax.set_yscale("log")
    ax.set_title("Modellere Göre Eğitim ve Doğrulama Kaybı (Loss - Logaritmik Ölçek)", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("MSE Kaybı (Log Ölçek)", fontsize=12)
    ax.legend(loc="upper right", frameon=True, fontsize=10, framealpha=0.9)
    ax.grid(True, which="both", linestyle="--", alpha=0.5)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"📊 Eğitim kaybı grafiği kaydedildi → {save_path}")


# ---------------------------------------------------------------------------
# 3. Gerçek vs. Tahmin Karşılaştırma Grafiği
# ---------------------------------------------------------------------------
def plot_actual_vs_predicted(
    actuals: np.ndarray | Sequence[float],
    predictions_dict: dict[str, np.ndarray],
    save_path: str | Path,
    dates: Any = None,
) -> None:
    """
    Gerçek hisse senedi fiyatlarını tüm modellerin tahminleriyle ve
    güven aralığı gölgelendirmesiyle karşılaştırır.

    Parameters
    ----------
    actuals : np.ndarray | Sequence[float]
        Gerçek test fiyatları dizisi (1D veya 2D).
    predictions_dict : dict[str, np.ndarray]
        Model adı -> Tahmin dizisi haritalaması.
    save_path : str | Path
        Grafiğin kaydedileceği dosya yolu.
    dates : Any, optional
        X ekseni için tarih dizisi. Verilmezse zaman adımları kullanılır.

    Returns
    -------
    None
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    y_true = np.asarray(actuals, dtype=np.float64).flatten()
    n_samples = len(y_true)

    # X ekseni belirleme
    if dates is not None and len(dates) == n_samples:
        x_axis = pd.to_datetime(dates) if not isinstance(dates, pd.DatetimeIndex) else dates
        x_label = "Tarih"
    else:
        x_axis = np.arange(n_samples)
        x_label = "Zaman Adımı (Gün)"

    fig, ax = plt.subplots(figsize=(14, 6), dpi=150)

    # Gerçek değerler etrafında dinamik güven aralığı (±1.96 standart sapma bandı)
    # Yerel dalgalanmayı yansıtmak için 5 günlük kayan standart sapma hesaplanır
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
        label="Güven Aralığı (±1.96σ)",
    )

    # Gerçek fiyat eğrisi
    ax.plot(
        x_axis,
        y_true,
        label="Gerçek Fiyat (Actual)",
        color=COLORS["actual"],
        linewidth=2.0,
        zorder=4,
    )

    # Modellerin tahmin eğrileri
    linestyles = ["--", "-.", ":", (0, (3, 1, 1, 1))]
    for idx, (model_name, preds) in enumerate(predictions_dict.items()):
        y_pred = np.asarray(preds, dtype=np.float64).flatten()[:n_samples]
        color = _get_model_color(model_name, idx)
        ls = linestyles[idx % len(linestyles)]

        ax.plot(
            x_axis,
            y_pred,
            label=f"{model_name.upper()} Tahmini",
            color=color,
            linewidth=1.5,
            linestyle=ls,
            alpha=0.9,
            zorder=3,
        )

    # Eksen etiketleri ve başlık
    ax.set_title("Gerçek Fiyat vs. Model Tahminleri Karşılaştırması (Test Dönemi)", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel(x_label, fontsize=12)
    ax.set_ylabel("Kapanış Fiyatı (USD)", fontsize=12)
    ax.legend(loc="upper left", frameon=True, fontsize=10, framealpha=0.9)
    ax.grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"📊 Gerçek vs. Tahmin grafiği kaydedildi → {save_path}")


# ---------------------------------------------------------------------------
# 4. Artık Değerler (Residuals) Analizi Grafiği (2x1 Panel)
# ---------------------------------------------------------------------------
def plot_residuals(
    actuals: np.ndarray | Sequence[float],
    predictions_dict: dict[str, np.ndarray],
    save_path: str | Path,
) -> None:
    """
    Model artık değerlerini (Residuals = Gerçek - Tahmin) 2 panelli grafik olarak sunar:
    1. Üst Panel: Zamana göre artık saçılım grafiği (Scatter).
    2. Alt Panel: Artık hata dağılımı ve pürüzsüz KDE yoğunluk eğrisi.

    Parameters
    ----------
    actuals : np.ndarray | Sequence[float]
        Gerçek test fiyatları.
    predictions_dict : dict[str, np.ndarray]
        Model adı -> Tahmin dizisi haritalaması.
    save_path : str | Path
        Grafiğin kaydedileceği dosya yolu.

    Returns
    -------
    None
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    y_true = np.asarray(actuals, dtype=np.float64).flatten()
    time_steps = np.arange(len(y_true))

    fig, (ax_top, ax_bottom) = plt.subplots(2, 1, figsize=(14, 8), dpi=150)

    # Üst Panel: Sıfır hata referans çizgisi
    ax_top.axhline(0, color="black", linestyle="--", linewidth=1.2, alpha=0.7, label="Sıfır Hata (Zero Line)")

    # Alt Panel: Sıfır hata referans çizgisi
    ax_bottom.axvline(0, color="black", linestyle="--", linewidth=1.2, alpha=0.7, label="Sıfır Hata Referansı")

    for idx, (model_name, preds) in enumerate(predictions_dict.items()):
        y_pred = np.asarray(preds, dtype=np.float64).flatten()[: len(y_true)]
        residuals = y_true - y_pred
        color = _get_model_color(model_name, idx)

        # 1. Üst Panel: Saçılım grafiği
        ax_top.scatter(
            time_steps,
            residuals,
            color=color,
            alpha=0.55,
            s=24,
            label=f"{model_name.upper()} Artıkları",
            edgecolors="none",
        )

        # 2. Alt Panel: Histogram ve KDE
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
            label=f"{model_name.upper()} KDE Dağılımı",
        )

    # Üst panel formatı
    ax_top.set_title(r"Zamana Göre Artık Değerler (Residuals: $y - \hat{y}$)", fontsize=13, fontweight="bold")
    ax_top.set_xlabel("Zaman Adımı (Gün)", fontsize=11)
    ax_top.set_ylabel("Artık Hata (USD)", fontsize=11)
    ax_top.legend(loc="upper right", frameon=True, fontsize=9, framealpha=0.9)
    ax_top.grid(True, linestyle="--", alpha=0.5)

    # Alt panel formatı
    ax_bottom.set_title("Artık Hata Histogramı ve Yoğunluk Eğrisi (KDE)", fontsize=13, fontweight="bold")
    ax_bottom.set_xlabel("Artık Hata Değeri (USD)", fontsize=11)
    ax_bottom.set_ylabel("Olasılık Yoğunluğu (Density)", fontsize=11)
    ax_bottom.legend(loc="upper right", frameon=True, fontsize=9, framealpha=0.9)
    ax_bottom.grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"📊 Artık değer analiz grafiği kaydedildi → {save_path}")


# ---------------------------------------------------------------------------
# 5. Gecikme (Lag) ve Hata Otokorelasyon Analizi Grafiği
# ---------------------------------------------------------------------------
def plot_lag_analysis(
    actuals: np.ndarray | Sequence[float],
    predictions_dict: dict[str, np.ndarray],
    save_path: str | Path,
    max_lag: int = 30,
) -> None:
    """
    Modellerin tahmin hatalarının 1..max_lag arasındaki otokorelasyon katsayılarını (ACF)
    çubuk grafik (bar plot) olarak çizer. Sistematik gecikme veya serisel korelasyon
    bulunup bulunmadığını test eder.

    Parameters
    ----------
    actuals : np.ndarray | Sequence[float]
        Gerçek test fiyatları.
    predictions_dict : dict[str, np.ndarray]
        Model adı -> Tahmin dizisi haritalaması.
    save_path : str | Path
        Grafiğin kaydedileceği dosya yolu.
    max_lag : int, optional
        İncelenecek maksimum gecikme sayısı (varsayılan: 30).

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

    # Grup çubuk genişlikleri
    total_group_width = 0.8
    bar_width = total_group_width / max(num_models, 1)

    for idx, (model_name, preds) in enumerate(predictions_dict.items()):
        y_pred = np.asarray(preds, dtype=np.float64).flatten()[:n_samples]
        errors = y_true - y_pred
        acf_values = _compute_autocorrelation(errors, max_lag=max_lag)

        # Çubukların x pozisyonlarını ayarla
        x_offsets = lags - (total_group_width / 2.0) + (idx + 0.5) * bar_width
        color = _get_model_color(model_name, idx)

        ax.bar(
            x_offsets,
            acf_values,
            width=bar_width,
            color=color,
            alpha=0.85,
            label=f"{model_name.upper()} Hata Otokorelasyonu",
        )

    # Beyaz gürültü hipotezi için %95 güven aralığı sınırları: ± 1.96 / sqrt(N)
    ci_bound = 1.96 / np.sqrt(max(n_samples, 1))
    ax.axhline(ci_bound, color="red", linestyle="--", linewidth=1.2, alpha=0.8, label=f"%95 Güven Sınırı (±{ci_bound:.3f})")
    ax.axhline(-ci_bound, color="red", linestyle="--", linewidth=1.2, alpha=0.8)
    ax.axhline(0, color="black", linestyle="-", linewidth=0.8, alpha=0.5)

    # Eksen ayarları
    ax.set_xlim(0.3, max_lag + 0.7)
    ax.set_xticks(lags)
    ax.set_title("Tahmin Hatalarının Otokorelasyon Analizi (Sistematik Gecikme & Lag)", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Gecikme Adımı (Lag)", fontsize=12)
    ax.set_ylabel("Otokorelasyon Katsayısı (ACF)", fontsize=12)
    ax.legend(loc="upper right", frameon=True, fontsize=10, framealpha=0.9)
    ax.grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"📊 Gecikme (Lag) analiz grafiği kaydedildi → {save_path}")


# ---------------------------------------------------------------------------
# 6. Zamana Göre Tahmin Hatası ve Kümülatif Hata Grafiği (2x1 Panel)
# ---------------------------------------------------------------------------
def plot_prediction_error_over_time(
    actuals: np.ndarray | Sequence[float],
    predictions_dict: dict[str, np.ndarray],
    save_path: str | Path,
) -> None:
    """
    Zaman içindeki mutlak hata gelişimini ve kümülatif hatayı 2 panelde görselleştirir:
    1. Üst Panel: Anlık mutlak hata (|Gerçek - Tahmin|) ve yüksek hata bölgeleri.
    2. Alt Panel: Kümülatif mutlak hata birikimi (Toplam hata artış hızı).

    Parameters
    ----------
    actuals : np.ndarray | Sequence[float]
        Gerçek test fiyatları.
    predictions_dict : dict[str, np.ndarray]
        Model adı -> Tahmin dizisi haritalaması.
    save_path : str | Path
        Grafiğin kaydedileceği dosya yolu.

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

        # 1. Üst Panel: Mutlak Hata
        ax_top.plot(
            time_steps,
            abs_error,
            label=f"{model_name.upper()} (Ort. MAE: {np.mean(abs_error):.2f})",
            color=color,
            linewidth=1.4,
            alpha=0.85,
        )

        # 2. Alt Panel: Kümülatif Hata
        ax_bottom.plot(
            time_steps,
            cum_error,
            label=f"{model_name.upper()} Kümülatif Hata",
            color=color,
            linewidth=1.8,
        )

    # Yüksek hata bölgelerini belirginleştir (Üst panel için genel ortalama + 1.5 sigma eşiği)
    all_abs_errors = [np.abs(y_true - np.asarray(p).flatten()[: len(y_true)]) for p in predictions_dict.values()]
    if all_abs_errors:
        mean_profile = np.mean(all_abs_errors, axis=0)
        threshold = np.mean(mean_profile) + 1.5 * np.std(mean_profile)
        ax_top.axhline(
            threshold,
            color="darkred",
            linestyle=":",
            linewidth=1.2,
            label=f"Yüksek Hata Eşiği (Ort + 1.5σ: {threshold:.2f})",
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
                label="Kritik Volatilite / Yüksek Hata Alanı",
            )

    # Üst Panel düzenlemeleri
    ax_top.set_title(r"Zamana Göre Mutlak Hata Gelişimi (MAE: $|y - \hat{y}|$)", fontsize=13, fontweight="bold")
    ax_top.set_xlabel("Zaman Adımı (Gün)", fontsize=11)
    ax_top.set_ylabel("Mutlak Hata (USD)", fontsize=11)
    ax_top.legend(loc="upper right", frameon=True, fontsize=9, framealpha=0.9)
    ax_top.grid(True, linestyle="--", alpha=0.5)

    # Alt Panel düzenlemeleri
    ax_bottom.set_title(r"Kümülatif Mutlak Hata Birikimi ($\sum |y - \hat{y}|$)", fontsize=13, fontweight="bold")
    ax_bottom.set_xlabel("Zaman Adımı (Gün)", fontsize=11)
    ax_bottom.set_ylabel("Kümülatif Hata (USD)", fontsize=11)
    ax_bottom.legend(loc="upper left", frameon=True, fontsize=9, framealpha=0.9)
    ax_bottom.grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"📊 Zamana göre hata analizi grafiği kaydedildi → {save_path}")


# ---------------------------------------------------------------------------
# 7. Tüm Grafikleri Oluşturan Ana Fonksiyon (generate_all_plots)
# ---------------------------------------------------------------------------
def generate_all_plots(results: dict[str, Any], save_dir: Path | str) -> dict[str, Path]:
    """
    Sonuç sözlüğünden gerekli verileri ayrıştırarak 6 adet analiz grafiğinin
    tümünü otomatik olarak oluşturur ve belirtilen dizine kaydeder.

    Parameters
    ----------
    results : dict[str, Any]
        Eğitim ve değerlendirme hattından dönen sonuç sözlüğü.
        Desteklenen anahtarlar:
        - 'df' veya 'dataframe': Ham fiyat DataFrame'i.
        - 'loss_dict' veya 'losses' veya '*_losses': Kayıp geçmişleri.
        - 'actuals': Gerçek fiyat değerleri.
        - 'predictions_dict' veya 'preds' veya '*_preds': Model tahmin dizileri.
        - 'dates': Opsiyonel zaman serisi indeksleri/tarihleri.
    save_dir : Path | str
        Grafiklerin kaydedileceği hedef klasör yolu.

    Returns
    -------
    dict[str, Path]
        Oluşturulan grafik isimleri ve dosya yolları haritası.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    generated_plots: dict[str, Path] = {}

    print("\n" + "=" * 65)
    print(f"📈 TÜM GÖRSELLEŞTİRMELER OLUŞTURULUYOR → {save_dir.resolve()}")
    print("=" * 65)

    # 1. Ham Fiyatlar Grafiği
    df = results.get("df", results.get("dataframe"))
    if df is not None and isinstance(df, pd.DataFrame):
        p_raw = save_dir / "raw_prices.png"
        plot_raw_prices(df=df, save_path=p_raw)
        generated_plots["raw_prices"] = p_raw

    # 2. Kayıp Sözlüğünü Çıkar ve Çiz
    loss_dict = results.get("loss_dict", results.get("losses", {}))
    if not loss_dict:
        # Sonuç sözlüğündeki 'lstm_losses', 'gru_losses' gibi anahtarları topla
        loss_dict = {}
        for k, v in results.items():
            if k.endswith("_losses") or k.endswith("_loss"):
                clean_name = k.replace("_losses", "").replace("_loss", "")
                loss_dict[clean_name] = v

    if loss_dict:
        p_loss = save_dir / "training_loss.png"
        plot_training_loss(loss_dict=loss_dict, save_path=p_loss)
        generated_plots["training_loss"] = p_loss

    # 3. Gerçek ve Tahmin Dizilerini Çıkar
    actuals = results.get("actuals")
    predictions_dict = results.get("predictions_dict", results.get("preds", {}))

    if not predictions_dict:
        # Sonuç sözlüğündeki 'lstm_preds', 'gru_preds' gibi anahtarları topla
        predictions_dict = {}
        for k, v in results.items():
            if (k.endswith("_preds") or k.endswith("_predictions") or k.endswith("_actual")) and k != "predictions_actual":
                clean_name = k.replace("_preds", "").replace("_predictions", "").replace("_actual", "")
                predictions_dict[clean_name] = v

    # Eğer tek model tahminleri geldiyse ve predictions_actual varsa
    if not predictions_dict and "predictions_actual" in results:
        predictions_dict["model"] = results["predictions_actual"]

    dates = results.get("dates")

    # Gerçek ve tahmin verileri mevcutsa kalan 4 grafiği üret
    if actuals is not None and predictions_dict:
        # 3. Gerçek vs. Tahmin
        p_avp = save_dir / "actual_vs_predicted.png"
        plot_actual_vs_predicted(
            actuals=actuals,
            predictions_dict=predictions_dict,
            save_path=p_avp,
            dates=dates,
        )
        generated_plots["actual_vs_predicted"] = p_avp

        # 4. Artık Değerler (Residuals)
        p_res = save_dir / "residuals.png"
        plot_residuals(
            actuals=actuals,
            predictions_dict=predictions_dict,
            save_path=p_res,
        )
        generated_plots["residuals"] = p_res

        # 5. Gecikme (Lag) Analizi
        p_lag = save_dir / "lag_analysis.png"
        plot_lag_analysis(
            actuals=actuals,
            predictions_dict=predictions_dict,
            save_path=p_lag,
        )
        generated_plots["lag_analysis"] = p_lag

        # 6. Zamana Göre Tahmin Hatası
        p_err = save_dir / "error_over_time.png"
        plot_prediction_error_over_time(
            actuals=actuals,
            predictions_dict=predictions_dict,
            save_path=p_err,
        )
        generated_plots["error_over_time"] = p_err

    print("=" * 65)
    print(f"✅ Toplam {len(generated_plots)} adet grafik başarıyla oluşturuldu.")
    print("=" * 65 + "\n")

    return generated_plots


# ---------------------------------------------------------------------------
# Doğrudan Çalıştırma & Sentetik Veri Test Bloğu (__main__)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("🚀 Sentetik veri ile görselleştirme modülü test ediliyor...")

    # Çıktı klasörünü belirle
    output_dir = Path(__file__).resolve().parent.parent / "results" / "visualizations"

    # Sentetik zaman serisi ve fiyat verisi üret (500 iş günü)
    np.random.seed(42)
    n_days = 500
    date_range = pd.date_range(end="2026-08-20", periods=n_days, freq="B")

    # Geometrik Brown Hareketi benzeri fiyat serisi
    returns = np.random.normal(loc=0.0005, scale=0.015, size=n_days)
    price_series = 150.0 * np.cumprod(1 + returns)

    df_synthetic = pd.DataFrame(
        {
            "Date": date_range,
            "Close": price_series,
        }
    )
    # Teknik indikatörler
    df_synthetic["SMA_7"] = df_synthetic["Close"].rolling(7).mean()
    df_synthetic["SMA_21"] = df_synthetic["Close"].rolling(21).mean()
    rolling_20_std = df_synthetic["Close"].rolling(20).std()
    rolling_20_sma = df_synthetic["Close"].rolling(20).mean()
    df_synthetic["BB_Upper"] = rolling_20_sma + (2 * rolling_20_std)
    df_synthetic["BB_Lower"] = rolling_20_sma - (2 * rolling_20_std)

    # Test seti için son 100 günü ayır
    test_len = 100
    synth_actuals = df_synthetic["Close"].values[-test_len:]
    synth_dates = df_synthetic["Date"].values[-test_len:]

    # 4 Farklı model için gerçekçi tahmin simülasyonları
    synth_preds = {
        "lstm": synth_actuals * np.random.normal(1.002, 0.012, size=test_len),
        "gru": synth_actuals * np.random.normal(1.001, 0.010, size=test_len),
        "bilstm": synth_actuals * np.random.normal(0.999, 0.008, size=test_len),
        "transformer": synth_actuals * np.random.normal(1.000, 0.006, size=test_len),
    }

    # Eğitim ve doğrulama kayıpları simülasyonu (100 Epoch)
    epochs_count = 100
    synth_losses = {}
    for model_name, decay_rate, base_loss in [
        ("lstm", 0.04, 0.08),
        ("gru", 0.045, 0.07),
        ("bilstm", 0.05, 0.05),
        ("transformer", 0.06, 0.03),
    ]:
        epochs_arr = np.arange(epochs_count)
        # Eğitim kaybı
        train_l = base_loss * np.exp(-decay_rate * epochs_arr) + np.random.normal(0, 0.001, epochs_count)
        train_l = np.maximum(train_l, 0.0005).tolist()
        synth_losses[model_name] = train_l

        # Doğrulama kaybı
        val_l = (base_loss * 1.1) * np.exp(-decay_rate * 0.9 * epochs_arr) + np.random.normal(0, 0.0015, epochs_count)
        val_l = np.maximum(val_l, 0.0008).tolist()
        synth_losses[f"{model_name}_val"] = val_l

    # Sonuç paketi oluştur
    results_payload = {
        "df": df_synthetic,
        "actuals": synth_actuals,
        "predictions_dict": synth_preds,
        "loss_dict": synth_losses,
        "dates": synth_dates,
    }

    # Tüm grafikleri tek seferde üret
    plots = generate_all_plots(results=results_payload, save_dir=output_dir)

    print("✨ Sentetik test tamamlandı. Üretilen dosyalar:")
    for plot_name, file_path in plots.items():
        print(f"  • {plot_name:<20} : {file_path}")
