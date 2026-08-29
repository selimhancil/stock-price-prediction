"""
schemas.py
==========
FastAPI request/response Pydantic modelleri.
"""

from pydantic import BaseModel, Field


# ═══════════════════════════════════════════════════════════════════
# Request Modelleri
# ═══════════════════════════════════════════════════════════════════

class PredictionRequest(BaseModel):
    """Tahmin isteği."""
    ticker: str = Field(default="AMZN", description="Hisse senedi sembolü")
    model: str = Field(default="lstm", description="Model adı: lstm, gru, bilstm, transformer")
    lookback: int = Field(default=20, description="Pencere boyutu")
    use_features: bool = Field(default=True, description="Teknik gösterge kullan")


class TrainRequest(BaseModel):
    """Eğitim isteği."""
    ticker: str = Field(default="AMZN", description="Hisse senedi sembolü")
    model: str = Field(default="lstm", description="Model adı")
    epochs: int = Field(default=100, description="Epoch sayısı")
    lookback: int = Field(default=20, description="Pencere boyutu")
    batch_size: int = Field(default=64, description="Batch boyutu")
    learning_rate: float = Field(default=0.001, description="Öğrenme oranı")
    use_features: bool = Field(default=True, description="Teknik gösterge kullan")


# ═══════════════════════════════════════════════════════════════════
# Response Modelleri
# ═══════════════════════════════════════════════════════════════════

class PredictionResponse(BaseModel):
    """Tahmin yanıtı."""
    ticker: str
    model: str
    last_actual_price: float
    predicted_prices: list[float]
    test_metrics: dict[str, float]
    feature_count: int
    lookback: int


class ModelInfo(BaseModel):
    """Model bilgisi."""
    name: str
    has_checkpoint: bool
    parameter_count: int | None = None


class ModelsResponse(BaseModel):
    """Mevcut model listesi yanıtı."""
    available_models: list[ModelInfo]


class HealthResponse(BaseModel):
    """Sağlık kontrolü yanıtı."""
    status: str = "ok"
    version: str = "1.0.0"
    models_loaded: int = 0
    device: str = "cpu"


class TrainResponse(BaseModel):
    """Eğitim yanıtı."""
    status: str
    model: str
    ticker: str
    epochs_completed: int
    training_time_seconds: float
    best_val_loss: float
    test_metrics: dict[str, float]
