"""
main.py
=======
FastAPI REST API — Stock price prediction service.

Endpoints:
  GET  /health   — Health check
  GET  /models   — List of available models
  POST /predict  — Prediction from checkpoint
  POST /train    — New model training
"""

import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

# Make src modules accessible
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data_loader import fetch_data, normalize, create_sequences  # noqa: E402
from feature_engineering import add_all_features, get_feature_columns  # noqa: E402
from models import MODEL_REGISTRY, get_model  # noqa: E402
from utils import set_seed, EarlyStopping, count_parameters  # noqa: E402

from schemas import (  # noqa: E402
    HealthResponse,
    ModelInfo,
    ModelsResponse,
    PredictionRequest,
    PredictionResponse,
    TrainRequest,
    TrainResponse,
)

# ═══════════════════════════════════════════════════════════════════
# App Configuration
# ═══════════════════════════════════════════════════════════════════

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

app = FastAPI(
    title="📈 Stock Price Prediction API",
    description="Stock price prediction with LSTM, GRU, BiLSTM and Transformer",
    version="1.0.0",
)

# CORS — Access from Streamlit and other frontends
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ═══════════════════════════════════════════════════════════════════
# Helper Functions
# ═══════════════════════════════════════════════════════════════════

def _get_checkpoint_path(model_name: str) -> Path:
    """Returns the model checkpoint file path."""
    return CHECKPOINT_DIR / f"{model_name}_best.pt"


def _load_trained_model(model_name: str, input_dim: int) -> torch.nn.Module:
    """Loads a trained model from checkpoint."""
    ckpt_path = _get_checkpoint_path(model_name)
    if not ckpt_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Checkpoint not found for model '{model_name}'. "
                   f"Train the model first: POST /train",
        )

    # Create model
    if model_name == "transformer":
        model = get_model(model_name, input_dim=input_dim, d_model=64, n_heads=4)
    else:
        model = get_model(model_name, input_dim=input_dim, hidden_dim=32, num_layers=2)

    # Load checkpoint
    checkpoint = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    logger.info("✅ Model loaded: %s (epoch=%d)", model_name, checkpoint.get("epoch", -1))
    return model


def _prepare_inference_data(
    ticker: str, lookback: int, use_features: bool
) -> dict:
    """Prepares data for inference (last lookback days)."""
    from sklearn.preprocessing import MinMaxScaler

    # Fetch data
    df = fetch_data(ticker=ticker, period="10y", cache=True)

    # Technical indicators
    if use_features:
        df = add_all_features(df)
        feature_cols = get_feature_columns()
    else:
        feature_cols = ["Close"]

    feature_data = df[feature_cols].values.astype(np.float32)
    input_dim = feature_data.shape[1]

    # Normalize
    scaler = MinMaxScaler(feature_range=(-1, 1))
    normalized = scaler.fit_transform(feature_data)

    # Close scaler (for inverse transform)
    close_data = df["Close"].values.reshape(-1, 1).astype(np.float32)
    close_scaler = MinMaxScaler(feature_range=(-1, 1))
    close_scaler.fit_transform(close_data)

    # Sequences
    X, y = create_sequences(normalized, lookback=lookback)

    # Test set (last 15%)
    test_start = int(len(X) * 0.85)
    X_test = torch.tensor(X[test_start:], dtype=torch.float32)
    y_test = torch.tensor(y[test_start:], dtype=torch.float32)

    # Last window (for future prediction)
    last_window = torch.tensor(
        normalized[-lookback:].reshape(1, lookback, input_dim),
        dtype=torch.float32,
    )

    last_actual = float(df["Close"].iloc[-1])

    return {
        "X_test": X_test,
        "y_test": y_test,
        "last_window": last_window,
        "last_actual": last_actual,
        "close_scaler": close_scaler,
        "input_dim": input_dim,
        "df": df,
    }


# ═══════════════════════════════════════════════════════════════════
# Endpoints
# ═══════════════════════════════════════════════════════════════════

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """System health check."""
    loaded = sum(1 for m in MODEL_REGISTRY if _get_checkpoint_path(m).exists())
    return HealthResponse(
        status="ok",
        version="1.0.0",
        models_loaded=loaded,
        device=str(DEVICE),
    )


@app.get("/models", response_model=ModelsResponse, tags=["Models"])
async def list_models():
    """Returns the list of available models."""
    models = []
    for name in MODEL_REGISTRY:
        ckpt_path = _get_checkpoint_path(name)
        has_ckpt = ckpt_path.exists()

        param_count = None
        if has_ckpt:
            try:
                if name == "transformer":
                    m = get_model(name, input_dim=1, d_model=64, n_heads=4)
                else:
                    m = get_model(name, input_dim=1)
                param_count = count_parameters(m)
            except Exception:
                pass

        models.append(ModelInfo(
            name=name,
            has_checkpoint=has_ckpt,
            parameter_count=param_count,
        ))

    return ModelsResponse(available_models=models)


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(request: PredictionRequest):
    """
    Makes predictions with a trained model.

    Returns 404 if there is no checkpoint.
    """
    model_name = request.model.lower()

    if model_name not in MODEL_REGISTRY:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid model: '{model_name}'. "
                   f"Options: {list(MODEL_REGISTRY.keys())}",
        )

    # Prepare data
    try:
        data = _prepare_inference_data(
            ticker=request.ticker,
            lookback=request.lookback,
            use_features=request.use_features,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Data preparation error: {e}")

    # Load model
    model = _load_trained_model(model_name, input_dim=data["input_dim"])

    # Test metrics
    with torch.no_grad():
        X_test_dev = data["X_test"].to(DEVICE)
        test_preds_norm = model(X_test_dev).cpu().numpy()

    test_preds = data["close_scaler"].inverse_transform(test_preds_norm)
    test_actuals = data["close_scaler"].inverse_transform(data["y_test"].numpy())

    diff = test_preds - test_actuals
    mse = float(np.mean(diff ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(diff)))

    nonzero = test_actuals.flatten() != 0
    mape = float(np.mean(np.abs(diff.flatten()[nonzero] / test_actuals.flatten()[nonzero])) * 100)

    ss_res = np.sum(diff ** 2)
    ss_tot = np.sum((test_actuals - np.mean(test_actuals)) ** 2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot != 0 else 0.0

    # Prediction from the last window
    with torch.no_grad():
        last_pred_norm = model(data["last_window"].to(DEVICE)).cpu().numpy()

    last_pred = float(data["close_scaler"].inverse_transform(last_pred_norm)[0, 0])

    # Last 5 test predictions
    recent_preds = [float(x) for x in test_preds[-5:, 0]]

    return PredictionResponse(
        ticker=request.ticker,
        model=model_name,
        last_actual_price=data["last_actual"],
        predicted_prices=recent_preds + [last_pred],
        test_metrics={
            "mse": round(mse, 4),
            "rmse": round(rmse, 4),
            "mae": round(mae, 4),
            "mape": round(mape, 2),
            "r2": round(r2, 4),
        },
        feature_count=data["input_dim"],
        lookback=request.lookback,
    )


@app.post("/train", response_model=TrainResponse, tags=["Training"])
async def train_model_endpoint(request: TrainRequest):
    """
    Trains a new model and saves it as a checkpoint.

    ⚠️ This endpoint can take a long time (1-5 minutes).
    """
    from torch.optim.lr_scheduler import ReduceLROnPlateau
    from data_loader import prepare_data as _prepare_data
    from utils import save_checkpoint

    model_name = request.model.lower()
    if model_name not in MODEL_REGISTRY:
        raise HTTPException(status_code=400, detail=f"Invalid model: '{model_name}'")

    set_seed(42)
    logger.info("🧠 Training started: %s — %s", model_name, request.ticker)

    # Prepare data
    data = _prepare_data(
        ticker=request.ticker,
        lookback=request.lookback,
        batch_size=request.batch_size,
        use_features=request.use_features,
    )

    input_dim = data["input_dim"]
    if model_name == "transformer":
        model = get_model(model_name, input_dim=input_dim, d_model=64, n_heads=4, dropout=0.2)
    else:
        model = get_model(model_name, input_dim=input_dim, hidden_dim=32, num_layers=2, dropout=0.2)

    model.to(DEVICE)
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=request.learning_rate)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=7)
    early_stopping = EarlyStopping(patience=15, min_delta=1e-6)

    start_time = time.time()
    best_epoch = 0

    for epoch in range(1, request.epochs + 1):
        # Training
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        for X_b, y_b in data["train_loader"]:
            X_b, y_b = X_b.to(DEVICE), y_b.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(X_b), y_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1

        avg_train = epoch_loss / n_batches

        # Validation
        model.eval()
        val_loss = 0.0
        n_val = 0
        with torch.no_grad():
            for X_b, y_b in data["val_loader"]:
                X_b, y_b = X_b.to(DEVICE), y_b.to(DEVICE)
                v = criterion(model(X_b), y_b)
                val_loss += v.item()
                n_val += 1
        avg_val = val_loss / max(n_val, 1)

        scheduler.step(avg_val)

        if early_stopping(avg_val, model):
            best_epoch = epoch - early_stopping.counter
            if early_stopping.best_state_dict:
                model.load_state_dict(early_stopping.best_state_dict)
            break
    else:
        best_epoch = request.epochs

    elapsed = time.time() - start_time

    # Save checkpoint
    ckpt_path = CHECKPOINT_DIR / f"{model_name}_best.pt"
    save_checkpoint(model, optimizer, best_epoch, early_stopping.best_loss, ckpt_path)

    # Test metrics
    model.eval()
    with torch.no_grad():
        preds_norm = model(data["X_test"].to(DEVICE)).cpu().numpy()
    preds = data["close_scaler"].inverse_transform(preds_norm)
    actuals = data["close_scaler"].inverse_transform(data["y_test"].numpy())
    diff = preds - actuals
    mse = float(np.mean(diff ** 2))

    logger.info("✅ Training completed: %s — %.2f s", model_name, elapsed)

    return TrainResponse(
        status="completed",
        model=model_name,
        ticker=request.ticker,
        epochs_completed=best_epoch,
        training_time_seconds=round(elapsed, 2),
        best_val_loss=round(early_stopping.best_loss, 6),
        test_metrics={
            "mse": round(mse, 4),
            "rmse": round(float(np.sqrt(mse)), 4),
            "mae": round(float(np.mean(np.abs(diff))), 4),
        },
    )


# ═══════════════════════════════════════════════════════════════════
# Run
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
