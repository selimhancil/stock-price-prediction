"""
config.py
=========
Hisse senedi fiyat tahmin projesi için merkezi yapılandırma modülü.
Tüm hiperparametreleri dataclass yapısında toplar, donanım hızlandırma
cihazını (CUDA > MPS > CPU) tespit eder ve proje dizinlerini yönetir.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Tuple

import torch

# ---------------------------------------------------------------------------
# Proje Dizin Sabitleri (Project Directory Constants)
# ---------------------------------------------------------------------------
# src/ klasörünün bir üst dizini ana proje kök dizinidir.
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Veri, sonuç ve model kontrol noktası dizinleri
DATA_DIR: Path = PROJECT_ROOT / "data"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
CHECKPOINT_DIR: Path = PROJECT_ROOT / "checkpoints"

# Modül içe aktarıldığında dizinlerin otomatik olarak oluşturulmasını sağla
for _directory in (DATA_DIR, RESULTS_DIR, CHECKPOINT_DIR):
    _directory.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Cihaz Algılama Fonksiyonu (Device Detection Function)
# ---------------------------------------------------------------------------
def get_device() -> torch.device:
    """
    Kullanılabilir en yüksek performanslı hesaplama cihazını tespit eder.
    Öncelik hiyerarşisi: CUDA (NVIDIA GPU) > MPS (Apple Silicon GPU) > CPU.

    Returns
    -------
    torch.device
        Hesaplamalarda kullanılacak PyTorch cihaz nesnesi.

    Examples
    --------
    >>> device = get_device()
    >>> print(device.type)
    'mps'  # Apple Silicon Mac üzerinde
    """
    # 1. NVIDIA CUDA GPU kontrolü
    if torch.cuda.is_available():
        return torch.device("cuda")

    # 2. Apple Silicon MPS (Metal Performance Shaders) kontrolü
    if (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
        and torch.backends.mps.is_built()
    ):
        return torch.device("mps")

    # 3. Donanım hızlandırma yoksa CPU kullan
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Merkezi Konfigürasyon Veri Sınıfı (Central Configuration Dataclass)
# ---------------------------------------------------------------------------
@dataclass
class Config:
    """
    Hisse senedi tahmin modellerinin eğitimi, veri ön işleme ve değerlendirme
    süreçleri için tüm hiperparametreleri içeren merkezi yapılandırma sınıfı.

    Parameters
    ----------
    ticker : str, default='AMZN'
        Tahmin edilecek hisse senedi sembolü.
    period : str, default='10y'
        Yahoo Finance üzerinden indirilecek geçmiş veri aralığı.
    lookback : int, default=20
        Zaman serisi pencere boyutu (sliding window adımı).
    train_ratio : float, default=0.70
        Eğitim veri seti oranı (%70).
    val_ratio : float, default=0.15
        Doğrulama veri seti oranı (%15).
    test_ratio : float, default=0.15
        Test veri seti oranı (%15).
    batch_size : int, default=64
        Eğitim sırasında kullanılacak mini-batch boyutu.
    hidden_dim : int, default=32
        RNN / LSTM / GRU katmanlarındaki gizli durum boyutu.
    num_layers : int, default=2
        Yığılmış (stacked) tekrarlayan katman sayısı.
    dropout : float, default=0.2
        Katmanlar arası dropout (sönümleme) oranı.
    epochs : int, default=100
        Maksimum eğitim epoch sayısı.
    learning_rate : float, default=0.001
        Optimizasyon algoritması için öğrenme oranı (learning rate).
    patience : int, default=15
        Erken durdurma (early stopping) için sabır süresi (epoch sayısı).
    max_grad_norm : float, default=1.0
        Gradyan patlamasını engellemek için maksimum gradyan kırpma eşiği.
    feature_range : tuple of (float, float), default=(-1.0, 1.0)
        MinMaxScaler normalizasyon aralığı.
    use_features : bool, default=True
        Çoklu özellik (multi-feature) modu aktif/pasif bayrağı.
    seed : int, default=42
        Tekrarlanabilirlik için rastgelelik tohumu.
    n_heads : int, default=4
        Transformer modelleri için çoklu dikkat başlığı sayısı.
    d_model : int, default=64
        Transformer modelleri için gömme/gizli boyut (embedding dimension).
    """

    # Veri indirme ve bölme parametreleri
    ticker: str = "AMZN"
    period: str = "10y"
    lookback: int = 20
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    feature_range: Tuple[float, float] = (-1.0, 1.0)
    use_features: bool = True

    # Genel model mimari parametreleri
    hidden_dim: int = 32
    num_layers: int = 2
    dropout: float = 0.2

    # Transformer'a özel parametreler
    n_heads: int = 4
    d_model: int = 64

    # Eğitim ve optimizasyon parametreleri
    batch_size: int = 64
    epochs: int = 100
    learning_rate: float = 0.001
    patience: int = 15
    max_grad_norm: float = 1.0
    seed: int = 42

    def __post_init__(self) -> None:
        """
        Hiperparametrelerin sınırlarını ve mantıksal tutarlılığını doğrular.

        Raises
        ------
        ValueError
            Parametre değerleri kabul edilebilir aralıkların dışındaysa.
        """
        # Veri bölme oranlarının toplamı tam 1.0 olmalıdır
        total_ratio = round(self.train_ratio + self.val_ratio + self.test_ratio, 5)
        if total_ratio != 1.0:
            raise ValueError(
                f"Veri oranları toplamı 1.0 olmalıdır (train + val + test). "
                f"Alınan toplam: {total_ratio} "
                f"({self.train_ratio} + {self.val_ratio} + {self.test_ratio})"
            )

        # Pozitif tamsayı ve oran kontrolleri
        if self.lookback <= 0:
            raise ValueError(f"lookback pozitif olmalıdır, alınan: {self.lookback}")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size pozitif olmalıdır, alınan: {self.batch_size}")
        if self.hidden_dim <= 0:
            raise ValueError(f"hidden_dim pozitif olmalıdır, alınan: {self.hidden_dim}")
        if self.num_layers <= 0:
            raise ValueError(f"num_layers pozitif olmalıdır, alınan: {self.num_layers}")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout [0.0, 1.0) aralığında olmalıdır, alınan: {self.dropout}")
        if self.epochs <= 0:
            raise ValueError(f"epochs pozitif olmalıdır, alınan: {self.epochs}")
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate pozitif olmalıdır, alınan: {self.learning_rate}")
        if self.patience <= 0:
            raise ValueError(f"patience pozitif olmalıdır, alınan: {self.patience}")
        if self.max_grad_norm <= 0:
            raise ValueError(f"max_grad_norm pozitif olmalıdır, alınan: {self.max_grad_norm}")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}), n_heads ({self.n_heads}) değerine tam bölünmelidir."
            )

    def to_dict(self) -> dict[str, Any]:
        """
        Konfigürasyonu standart bir Python sözlüğüne dönüştürür.

        Returns
        -------
        dict[str, Any]
            Konfigürasyon anahtarları ve değerleri.
        """
        return asdict(self)

    def save_json(self, file_path: str | Path) -> None:
        """
        Mevcut konfigürasyonu JSON dosyası olarak diske kaydeder.

        Parameters
        ----------
        file_path : str or Path
            Hedef JSON dosyasının dosya yolu.
        """
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=4, ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Config:
        """
        Sözlükten yeni bir Config nesnesi oluşturur.

        Parameters
        ----------
        data : dict[str, Any]
            Hiperparametre anahtarlarını içeren sözlük.

        Returns
        -------
        Config
            Yapılandırılmış Config nesnesi.
        """
        # Tanımlı alan adlarını filtrele
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_keys}

        # feature_range JSON'dan liste gelirse tuple'a çevir
        if "feature_range" in filtered and isinstance(filtered["feature_range"], list):
            filtered["feature_range"] = tuple(filtered["feature_range"])

        return cls(**filtered)

    @classmethod
    def from_json(cls, file_path: str | Path) -> Config:
        """
        JSON dosyasından Config nesnesi yükler.

        Parameters
        ----------
        file_path : str or Path
            Okunacak JSON dosyasının yolu.

        Returns
        -------
        Config
            JSON dosyasındaki değerlerle başlatılmış Config nesnesi.
        """
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)


# ---------------------------------------------------------------------------
# Doğrudan çalıştırma testi
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    cfg = Config()
    device = get_device()
    print("=== Config Testi Başarılı ===")
    print(f"Cihaz (Device)        : {device}")
    print(f"Proje Kökü (Root)     : {PROJECT_ROOT}")
    print(f"Veri Dizini (Data)    : {DATA_DIR} (Mevcut: {DATA_DIR.exists()})")
    print(f"Sonuç Dizini (Results): {RESULTS_DIR} (Mevcut: {RESULTS_DIR.exists()})")
    print(f"Kontrol Noktası (Ckpt): {CHECKPOINT_DIR} (Mevcut: {CHECKPOINT_DIR.exists()})")
    print(f"Hisse Senedi (Ticker) : {cfg.ticker}")
    print(f"Örnek Oranlar         : Train={cfg.train_ratio}, Val={cfg.val_ratio}, Test={cfg.test_ratio}")
    print(f"Konfigürasyon Sözlüğü : {cfg.to_dict()}")
