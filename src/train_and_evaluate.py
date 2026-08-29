"""
train_and_evaluate.py
=====================
Trains and evaluates 4 models (LSTM, GRU, BiLSTM, Transformer).
Enhanced features:

  - Mini-batch training with DataLoader
  - Early Stopping (patience based)
  - Learning Rate Scheduler (ReduceLROnPlateau)
  - Gradient Clipping
  - Validation loop
  - 6 extended metrics: MSE, RMSE, MAE, MAPE, R², DA
  - Model checkpoint saving
  - Auto-generate all plots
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
# Constants
# ═══════════════════════════════════════════════════════════════════

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════
# Training Function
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
    Trains the model with MSELoss + Adam + ReduceLROnPlateau + Early Stopping.

    Parameters
    ----------
    model : nn.Module
        The model to train.
    train_loader : DataLoader
        Training data loader.
    val_loader : DataLoader
        Validation data loader.
    device : torch.device
        Computation device.
    epochs : int
        Maximum number of epochs.
    lr : float
        Initial learning rate.
    patience : int
        Early stopping patience value.
    max_grad_norm : float
        Gradient clipping threshold.
    model_name : str
        Model name (for logging).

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
        "🧠 %s training begins — %d epochs, lr=%.4f, patience=%d",
        model_name.upper(), epochs, lr, patience,
    )

    start_time = time.time()

    for epoch in range(1, epochs + 1):
        # ── Training ──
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

        # ── Validation ──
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

        # Update Scheduler
        scheduler.step(avg_val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        # Logging
        if epoch % 10 == 0 or epoch == 1:
            logger.info(
                "  [%s] Epoch %3d/%d — Train Loss: %.6f | Val Loss: %.6f | LR: %.6f",
                model_name.upper(), epoch, epochs,
                avg_train_loss, avg_val_loss, current_lr,
            )

        # Early stopping check
        if early_stopping(avg_val_loss, model):
            best_epoch = epoch - early_stopping.counter
            logger.info(
                "  ⛔ %s — Early stopping at epoch %d (best: %d, val_loss: %.6f)",
                model_name.upper(), epoch, best_epoch, early_stopping.best_loss,
            )
            # Restore best weights
            if early_stopping.best_state_dict is not None:
                model.load_state_dict(early_stopping.best_state_dict)
            break
    else:
        best_epoch = epochs

    elapsed = time.time() - start_time

    # Save Checkpoint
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
# Evaluation Function
# ═══════════════════════════════════════════════════════════════════

def evaluate_model(
    model: nn.Module,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    close_scaler,
    device: torch.device,
) -> dict:
    """
    Makes predictions on test data and calculates 6 metrics.

    Metrics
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
        Trained model.
    X_test : torch.Tensor
        Test input tensor.
    y_test : torch.Tensor
        Test target tensor.
    close_scaler : MinMaxScaler
        Inverse transform scaler for Close price.
    device : torch.device
        Computation device.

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

    # Inverse transform — to actual price scale
    preds_actual = close_scaler.inverse_transform(preds_norm)
    actuals = close_scaler.inverse_transform(y_test.numpy())

    # ── Metric Calculation ──
    diff = preds_actual - actuals

    mse = float(np.mean(diff ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(diff)))

    # MAPE — zero division protection
    nonzero_mask = actuals.flatten() != 0
    mape = float(
        np.mean(np.abs(diff.flatten()[nonzero_mask] / actuals.flatten()[nonzero_mask])) * 100
    )

    # R² (Determination Coefficient)
    ss_res = np.sum(diff ** 2)
    ss_tot = np.sum((actuals - np.mean(actuals)) ** 2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot != 0 else 0.0

    # Directional Accuracy — direction prediction accuracy (%)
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
# Print Results Table
# ═══════════════════════════════════════════════════════════════════

def print_results_table(all_results: dict[str, dict]) -> None:
    """Prints metrics for all models as a formatted table."""
    models = list(all_results.keys())
    metrics = ["training_time", "mse", "rmse", "mae", "mape", "r2", "da"]
    labels = [
        "Training Time (s)",
        "Test MSE",
        "Test RMSE",
        "Test MAE",
        "Test MAPE (%)",
        "Test R²",
        "Directional Acc (%)",
    ]

    col_width = 16
    header = f"{'Metric':<22}" + "".join(f"{m.upper():>{col_width}}" for m in models)
    separator = "─" * len(header)

    print(f"\n{'═' * len(header)}")
    print("📊  MODEL COMPARISON TABLE")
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
# Main Pipeline
# ═══════════════════════════════════════════════════════════════════

def main(args: argparse.Namespace | None = None) -> dict:
    """
    Full pipeline: data → training → evaluation → plotting.

    Parameters
    ----------
    args : argparse.Namespace, optional
        CLI arguments. If None, default values are used.

    Returns
    -------
    dict
        Model name → result dict mapping.
    """
    # ── Default arguments ──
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

    # ── 1. Data Preparation ──
    print("\n" + "═" * 60)
    print("📥  PREPARING DATA")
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

    # ── 2. Model Training ──
    all_results: dict[str, dict] = {}
    all_losses: dict[str, list[float]] = {}
    all_val_losses: dict[str, list[float]] = {}
    all_predictions: dict[str, np.ndarray] = {}
    actuals_ref: np.ndarray | None = None

    model_names = args.models

    for model_name in model_names:
        print(f"\n{'═' * 60}")
        print(f"🧠  {model_name.upper()} MODEL")
        print(f"{'═' * 60}")

        # Create Model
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
        print(f"  Parameters     : {param_count:,}")

        # Train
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
        print(f"  ⏱  Training time : {training_time:.2f} s")
        print(f"  📌 Best epoch    : {train_result['best_epoch']}")

        # Evaluate
        eval_result = evaluate_model(
            trained_model, X_test, y_test, close_scaler, device
        )

        # Collect Results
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

    # ── 3. Results Table ──
    print_results_table(all_results)

    # ── 4. Plot Generation ──
    print("📊  Generating plots...")

    plot_data = {
        "df": data["df"],
        "actuals": actuals_ref,
        "predictions_dict": all_predictions,
        "loss_dict": {**all_losses, **all_val_losses},
    }

    try:
        generate_all_plots(plot_data, RESULTS_DIR)
        print(f"  ✅ All plots saved → {RESULTS_DIR}/")
    except Exception as e:
        logger.warning("Error generating plots: %s", e)

    print("\n✅  Pipeline completed!")

    return all_results


# ═══════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    """Parses command line arguments."""
    parser = argparse.ArgumentParser(
        description="Stock Price Prediction — LSTM, GRU, BiLSTM, Transformer",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Data
    parser.add_argument("--ticker", type=str, default="AMZN", help="Stock ticker symbol")
    parser.add_argument("--period", type=str, default="10y", help="Data range")
    parser.add_argument("--lookback", type=int, default=20, help="Window size")

    # Training
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience")
    parser.add_argument("--max-grad-norm", type=float, default=1.0, help="Gradient clip norm")

    # Model
    parser.add_argument("--hidden-dim", type=int, default=32, help="RNN hidden dimension")
    parser.add_argument("--num-layers", type=int, default=2, help="Number of layers")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout rate")
    parser.add_argument(
        "--models", nargs="+",
        default=["lstm", "gru", "bilstm", "transformer"],
        choices=list(MODEL_REGISTRY.keys()),
        help="Models to train",
    )

    # Other
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--no-features", action="store_true",
        help="Disable technical indicators (use only Close)",
    )

    args = parser.parse_args()
    args.use_features = not args.no_features
    return args


if __name__ == "__main__":
    parsed = parse_args()
    main(parsed)
