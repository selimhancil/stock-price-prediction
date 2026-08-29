"""
train_and_evaluate.py
=====================
4 modeli (LSTM, GRU, BiLSTM, Transformer) eğitir ve
değerlendirir. Geliştirilmiş özellikler:

  - DataLoader ile mini-batch eğitim
  - Early Stopping (patience tabanlı)
  - Learning Rate Scheduler (ReduceLROnPlateau)
  - Gradient Clipping
  - Validation loop
  - 6 genişletilmiş metrik: MSE, RMSE, MAE, MAPE, R², DA
  - Model checkpoint kaydetme
  - Tüm grafikleri otomatik üretme
  - argparse CLI
"""

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from data_loader import prepare_data
from models import MODEL_REGISTRY, get_model
from utils import (
    EarlyStopping,
    count_parameters,
    save_checkpoint,
    set_seed,
    setup_logger,
)
from visualize import (
    generate_all_plots,
)

# ═══════════════════════════════════════════════════════════════════
# Sabitler
# ═══════════════════════════════════════════════════════════════════

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════
# Eğitim Fonksiyonu
# ═══════════════════════════════════════════════════════════════════

def train_model(
    model: nn.Module,
    train_loader,
    val_loader,
    device: torch.device,
    epochs: int = 100,
    lr: float = 0.001,
    patience: int = 15,
    max_grad_norm: float = 1.0,
    model_name: str = "model",
) -> dict:
    """
    Modeli MSELoss + Adam + ReduceLROnPlateau + Early Stopping
    ile eğitir.

    Parameters
    ----------
    model : nn.Module
        Eğitilecek model.
    train_loader : DataLoader
        Eğitim veri yükleyicisi.
    val_loader : DataLoader
        Doğrulama veri yükleyicisi.
    device : torch.device
        Hesaplama cihazı.
    epochs : int
        Maksimum epoch sayısı.
    lr : float
        Başlangıç öğrenme oranı.
    patience : int
        Early stopping sabır değeri.
    max_grad_norm : float
        Gradient clipping eşiği.
    model_name : str
        Model adı (loglama için).

    Returns
    -------
    dict
        trained_model, training_time, train_losses, val_losses,
        best_epoch, final_lr
    """
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Learning rate scheduler
    scheduler = ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=7,
    )

    # Early stopping
    early_stopping = EarlyStopping(patience=patience, min_delta=1e-6)

    train_losses: list[float] = []
    val_losses: list[float] = []
    best_epoch = 0

    logger.info(
        "🧠 %s eğitimi başlıyor — %d epoch, lr=%.4f, patience=%d",
        model_name.upper(), epochs, lr, patience,
    )

    start_time = time.time()

    for epoch in range(1, epochs + 1):
        # ── Eğitim ──
        model.train()
        epoch_train_loss = 0.0
        n_batches = 0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            predictions = model(X_batch)
            loss = criterion(predictions, y_batch)
            loss.backward()

            # Gradient clipping
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

            optimizer.step()

            epoch_train_loss += loss.item()
            n_batches += 1

        avg_train_loss = epoch_train_loss / n_batches
        train_losses.append(avg_train_loss)

        # ── Doğrulama ──
        model.eval()
        epoch_val_loss = 0.0
        n_val_batches = 0

        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)

                preds = model(X_batch)
                v_loss = criterion(preds, y_batch)
                epoch_val_loss += v_loss.item()
                n_val_batches += 1

        avg_val_loss = epoch_val_loss / max(n_val_batches, 1)
        val_losses.append(avg_val_loss)

        # Scheduler güncelle
        scheduler.step(avg_val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        # Loglama
        if epoch % 10 == 0 or epoch == 1:
            logger.info(
                "  [%s] Epoch %3d/%d — Train Loss: %.6f | Val Loss: %.6f | LR: %.6f",
                model_name.upper(), epoch, epochs,
                avg_train_loss, avg_val_loss, current_lr,
            )

        # Early stopping kontrolü
        if early_stopping(avg_val_loss, model):
            best_epoch = epoch - early_stopping.counter
            logger.info(
                "  ⛔ %s — Early stopping at epoch %d (best: %d, val_loss: %.6f)",
                model_name.upper(), epoch, best_epoch, early_stopping.best_loss,
            )
            # En iyi ağırlıkları geri yükle
            if early_stopping.best_state_dict is not None:
                model.load_state_dict(early_stopping.best_state_dict)
            break
    else:
        best_epoch = epochs

    elapsed = time.time() - start_time

    # Checkpoint kaydet
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CHECKPOINT_DIR / f"{model_name}_best.pt"
    save_checkpoint(model, optimizer, best_epoch, early_stopping.best_loss, ckpt_path)
    logger.info("  💾 Checkpoint: %s", ckpt_path)

    return {
        "model": model,
        "training_time": elapsed,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "best_epoch": best_epoch,
        "final_lr": current_lr,
    }


# ═══════════════════════════════════════════════════════════════════
# Değerlendirme Fonksiyonu
# ═══════════════════════════════════════════════════════════════════

def evaluate_model(
    model: nn.Module,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    close_scaler,
    device: torch.device,
) -> dict:
    """
    Test verisinde tahmin yapar ve 6 metrik hesaplar.

    Metrikler
    ---------
    - MSE  : Mean Squared Error
    - RMSE : Root Mean Squared Error
    - MAE  : Mean Absolute Error
    - MAPE : Mean Absolute Percentage Error (%)
    - R²   : Coefficient of Determination
    - DA   : Directional Accuracy (%)

    Parameters
    ----------
    model : nn.Module
        Eğitilmiş model.
    X_test : torch.Tensor
        Test girdi tensörü.
    y_test : torch.Tensor
        Test hedef tensörü.
    close_scaler : MinMaxScaler
        Close fiyatı için ters dönüşüm scaler'ı.
    device : torch.device
        Hesaplama cihazı.

    Returns
    -------
    dict
        predictions_actual, actuals, mse, rmse, mae, mape, r2, da
    """
    model.eval()
    model = model.to(device)

    with torch.no_grad():
        X_test_dev = X_test.to(device)
        preds_norm = model(X_test_dev).cpu().numpy()

    # Ters dönüşüm — gerçek fiyat ölçeğine
    preds_actual = close_scaler.inverse_transform(preds_norm)
    actuals = close_scaler.inverse_transform(y_test.numpy())

    # ── Metrik Hesaplama ──
    diff = preds_actual - actuals

    mse = float(np.mean(diff ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(diff)))

    # MAPE — sıfır bölme koruması
    nonzero_mask = actuals.flatten() != 0
    mape = float(
        np.mean(np.abs(diff.flatten()[nonzero_mask] / actuals.flatten()[nonzero_mask])) * 100
    )

    # R² (Determination Coefficient)
    ss_res = np.sum(diff ** 2)
    ss_tot = np.sum((actuals - np.mean(actuals)) ** 2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot != 0 else 0.0

    # Directional Accuracy — yön tahmin doğruluğu (%)
    if len(actuals) > 1:
        actual_dir = np.sign(np.diff(actuals.flatten()))
        pred_dir = np.sign(np.diff(preds_actual.flatten()))
        da = float(np.mean(actual_dir == pred_dir) * 100)
    else:
        da = 0.0

    return {
        "predictions_actual": preds_actual,
        "actuals": actuals,
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "mape": mape,
        "r2": r2,
        "da": da,
    }


# ═══════════════════════════════════════════════════════════════════
# Sonuç Tablosu Yazdırma
# ═══════════════════════════════════════════════════════════════════

def print_results_table(all_results: dict[str, dict]) -> None:
    """Tüm modellerin metriklerini formatlı tablo olarak yazdırır."""
    models = list(all_results.keys())
    metrics = ["training_time", "mse", "rmse", "mae", "mape", "r2", "da"]
    labels = [
        "Eğitim Süresi (s)",
        "Test MSE",
        "Test RMSE",
        "Test MAE",
        "Test MAPE (%)",
        "Test R²",
        "Directional Acc (%)",
    ]

    col_width = 16
    header = f"{'Metrik':<22}" + "".join(f"{m.upper():>{col_width}}" for m in models)
    separator = "─" * len(header)

    print(f"\n{'═' * len(header)}")
    print("📊  MODEL KARŞILAŞTIRMA TABLOSU")
    print(f"{'═' * len(header)}")
    print(header)
    print(separator)

    for label, metric in zip(labels, metrics):
        row = f"{label:<22}"
        for m in models:
            val = all_results[m].get(metric, 0)
            if metric == "training_time":
                row += f"{val:>{col_width}.2f}"
            elif metric in ("mape", "da"):
                row += f"{val:>{col_width}.2f}"
            elif metric == "r2":
                row += f"{val:>{col_width}.4f}"
            else:
                row += f"{val:>{col_width}.4f}"
        print(row)

    print(f"{'═' * len(header)}\n")


# ═══════════════════════════════════════════════════════════════════
# Ana Pipeline
# ═══════════════════════════════════════════════════════════════════

def main(args: argparse.Namespace | None = None) -> dict:
    """
    Tam pipeline: veri → eğitim → değerlendirme → grafik.

    Parameters
    ----------
    args : argparse.Namespace, optional
        CLI argümanları. None ise varsayılan değerler kullanılır.

    Returns
    -------
    dict
        Model adı → sonuç dict eşlemesi.
    """
    # ── Varsayılan argümanlar ──
    if args is None:
        args = argparse.Namespace(
            ticker="AMZN",
            period="10y",
            lookback=20,
            epochs=100,
            batch_size=64,
            lr=0.001,
            hidden_dim=32,
            num_layers=2,
            dropout=0.2,
            patience=15,
            max_grad_norm=1.0,
            seed=42,
            use_features=True,
            models=["lstm", "gru", "bilstm", "transformer"],
        )

    # ── Setup ──
    setup_logger("root")
    set_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    logger.info("Device: %s", device)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ── 1. Veri Hazırlama ──
    print("\n" + "═" * 60)
    print("📥  VERİ HAZIRLANIYOR")
    print("═" * 60)

    data = prepare_data(
        ticker=args.ticker,
        period=args.period,
        lookback=args.lookback,
        batch_size=args.batch_size,
        use_features=args.use_features,
    )

    train_loader = data["train_loader"]
    val_loader = data["val_loader"]
    X_test = data["X_test"]
    y_test = data["y_test"]
    close_scaler = data["close_scaler"]
    input_dim = data["input_dim"]

    print(f"  Ticker         : {args.ticker}")
    print(f"  Input dim      : {input_dim}")
    print(f"  Features       : {data['feature_columns']}")
    print(f"  Train batches  : {len(train_loader)}")
    print(f"  Val batches    : {len(val_loader)}")
    print(f"  Test samples   : {X_test.shape[0]}")
    print(f"  Lookback       : {args.lookback}")

    # ── 2. Model Eğitimi ──
    all_results: dict[str, dict] = {}
    all_losses: dict[str, list[float]] = {}
    all_val_losses: dict[str, list[float]] = {}
    all_predictions: dict[str, np.ndarray] = {}
    actuals_ref: np.ndarray | None = None

    model_names = args.models

    for model_name in model_names:
        print(f"\n{'═' * 60}")
        print(f"🧠  {model_name.upper()} MODELİ")
        print(f"{'═' * 60}")

        # Model oluştur
        if model_name == "transformer":
            model = get_model(
                model_name,
                input_dim=input_dim,
                d_model=64,
                n_heads=4,
                num_layers=args.num_layers,
                dropout=args.dropout,
            )
        else:
            model = get_model(
                model_name,
                input_dim=input_dim,
                hidden_dim=args.hidden_dim,
                num_layers=args.num_layers,
                dropout=args.dropout,
            )

        param_count = count_parameters(model)
        print(f"  Parametreler   : {param_count:,}")

        # Eğit
        train_result = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            epochs=args.epochs,
            lr=args.lr,
            patience=args.patience,
            max_grad_norm=args.max_grad_norm,
            model_name=model_name,
        )

        trained_model = train_result["model"]
        training_time = train_result["training_time"]
        print(f"  ⏱  Eğitim süresi : {training_time:.2f} s")
        print(f"  📌 En iyi epoch  : {train_result['best_epoch']}")

        # Değerlendir
        eval_result = evaluate_model(
            trained_model, X_test, y_test, close_scaler, device
        )

        # Sonuçları topla
        all_results[model_name] = {
            "training_time": training_time,
            "best_epoch": train_result["best_epoch"],
            "param_count": param_count,
            **{k: v for k, v in eval_result.items()
               if k not in ("predictions_actual", "actuals")},
        }
        all_losses[model_name] = train_result["train_losses"]
        all_val_losses[f"{model_name}_val"] = train_result["val_losses"]
        all_predictions[model_name] = eval_result["predictions_actual"]

        if actuals_ref is None:
            actuals_ref = eval_result["actuals"]

    # ── 3. Sonuç Tablosu ──
    print_results_table(all_results)

    # ── 4. Grafik Üretimi ──
    print("📊  Grafikler üretiliyor...")

    plot_data = {
        "df": data["df"],
        "actuals": actuals_ref,
        "predictions_dict": all_predictions,
        "loss_dict": {**all_losses, **all_val_losses},
    }

    try:
        generate_all_plots(plot_data, RESULTS_DIR)
        print(f"  ✅ Tüm grafikler kaydedildi → {RESULTS_DIR}/")
    except Exception as e:
        logger.warning("Grafik üretiminde hata: %s", e)

    print("\n✅  Pipeline tamamlandı!")

    return all_results


# ═══════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    """Komut satırı argümanlarını ayrıştırır."""
    parser = argparse.ArgumentParser(
        description="Stock Price Prediction — LSTM, GRU, BiLSTM, Transformer",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Veri
    parser.add_argument("--ticker", type=str, default="AMZN", help="Hisse sembolü")
    parser.add_argument("--period", type=str, default="10y", help="Veri aralığı")
    parser.add_argument("--lookback", type=int, default=20, help="Pencere boyutu")

    # Eğitim
    parser.add_argument("--epochs", type=int, default=100, help="Epoch sayısı")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch boyutu")
    parser.add_argument("--lr", type=float, default=0.001, help="Öğrenme oranı")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience")
    parser.add_argument("--max-grad-norm", type=float, default=1.0, help="Gradient clip norm")

    # Model
    parser.add_argument("--hidden-dim", type=int, default=32, help="RNN hidden boyutu")
    parser.add_argument("--num-layers", type=int, default=2, help="Katman sayısı")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout oranı")
    parser.add_argument(
        "--models", nargs="+",
        default=["lstm", "gru", "bilstm", "transformer"],
        choices=list(MODEL_REGISTRY.keys()),
        help="Eğitilecek modeller",
    )

    # Diğer
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--no-features", action="store_true",
        help="Teknik göstergeleri devre dışı bırak (sadece Close kullan)",
    )

    args = parser.parse_args()
    args.use_features = not args.no_features
    return args


if __name__ == "__main__":
    parsed = parse_args()
    main(parsed)
