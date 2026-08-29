"""
utils.py
========
Hisse senedi fiyat tahmin projesi için yardımcı araçlar (utilities).
Tekrarlanabilirlik tohumları, loglama sistemi, model kontrol noktası (checkpoint)
yönetimi, parametre sayımı, model özeti ve erken durdurma (EarlyStopping)
sınıfını içerir.
"""

from __future__ import annotations

import copy
import logging
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Tekrarlanabilirlik Tohumu (Reproducibility Seed)
# ---------------------------------------------------------------------------
def set_seed(seed: int = 42) -> None:
    """
    Rastgele sayı üreteçlerini (random number generators) sabit bir tohum
    değerine bağlayarak deneylerin tekrarlanabilirliğini (reproducibility) sağlar.

    Parameters
    ----------
    seed : int, default=42
        Tüm kütüphaneler için kullanılacak rastgelelik tohumu (seed).

    Examples
    --------
    >>> set_seed(42)
    """
    # 1. Python yerleşik random modülü
    random.seed(seed)

    # 2. Python hash tohumu (sözlük/küme sıralamaları için determinizm)
    os.environ["PYTHONHASHSEED"] = str(seed)

    # 3. NumPy rastgele sayı üreteci
    np.random.seed(seed)

    # 4. PyTorch CPU tohumu
    torch.manual_seed(seed)

    # 5. PyTorch CUDA tohumları (GPU varsa)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # CuDNN işlemlerini deterministik hale getir (ufak bir hız fedakarlığı ile)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    # 6. Apple Silicon MPS tohumu (varsa)
    if (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
        and hasattr(torch, "mps")
        and hasattr(torch.mps, "manual_seed")
    ):
        torch.mps.manual_seed(seed)


# ---------------------------------------------------------------------------
# Loglama Sistemi (Logging Setup)
# ---------------------------------------------------------------------------
def setup_logger(
    name: str = "stock_prediction",
    log_file: str | Path | None = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """
    Konsola ve isteğe bağlı olarak bir log dosyasına çıktı veren
    yapılandırılmış bir logging.Logger nesnesi oluşturur ve döndürür.

    Parameters
    ----------
    name : str, default='stock_prediction'
        Logger'ın benzersiz tanımlayıcı adı.
    log_file : str, Path, or None, default=None
        Günlüklerin yazılacağı dosya yolu. Belirtilmezse sadece konsola yazar.
    level : int, default=logging.INFO
        Kayıt seviyesi (logging.DEBUG, logging.INFO, logging.WARNING vb.).

    Returns
    -------
    logging.Logger
        Yapılandırılmış ve kullanıma hazır Logger nesnesi.

    Examples
    --------
    >>> logger = setup_logger("train_logger", log_file="results/train.log")
    >>> logger.info("Eğitim başladı.")
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False  # Üst logger'lara mükerrer kayıt gönderimini engelle

    # Logger daha önce çağrıldıysa mükerrer handler eklenmesini önlemek için temizle
    if logger.hasHandlers():
        logger.handlers.clear()

    # Log formatı: [Zaman] [Seviye] [LoggerAdı]: Mesaj
    formatter = logging.Formatter(
        fmt="[%(asctime)s] [%(levelname)-8s] [%(name)s]: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Konsol işleyicisi (Console StreamHandler)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # Dosya işleyicisi (FileHandler) - belirtilmişse ekle
    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


# ---------------------------------------------------------------------------
# Kontrol Noktası Kaydetme ve Yükleme (Checkpoint Save / Load)
# ---------------------------------------------------------------------------
def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    epoch: int,
    val_loss: float,
    path: str | Path,
    **kwargs: Any,
) -> None:
    """
    Model ağırlıklarını, optimizer durumunu, epoch bilgisini ve doğrulama kaybını
    belirtilen dosya yoluna PyTorch checkpoint sözlüğü olarak kaydeder.

    Parameters
    ----------
    model : nn.Module
        Ağırlıkları kaydedilecek PyTorch modeli.
    optimizer : torch.optim.Optimizer or None
        Durumu (momentum vb.) kaydedilecek optimizer.
    epoch : int
        Mevcut eğitim epoch numarası.
    val_loss : float
        Bu kontrol noktasındaki doğrulama kaybı (validation loss).
    path : str or Path
        Kontrol noktasının kaydedileceği dosya yolu (.pt veya .pth).
    **kwargs : Any
        Kontrol noktasına eklenebilecek ek meta veriler (ör. scaler, config).

    Examples
    --------
    >>> save_checkpoint(model, optimizer, epoch=10, val_loss=0.0125, path="checkpoints/best.pt")
    """
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint: dict[str, Any] = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "val_loss": float(val_loss),
        **kwargs,
    }

    torch.save(checkpoint, checkpoint_path)


def load_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    path: str | Path,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """
    Diskteki kontrol noktasından (checkpoint) model ve optimizer ağırlıklarını
    yükler ve checkpoint sözlüğünü geri döndürür.

    Parameters
    ----------
    model : nn.Module
        Ağırlıkların aktarılacağı model nesnesi.
    optimizer : torch.optim.Optimizer or None
        Durumun aktarılacağı optimizer nesnesi. None verilirse optimizer yüklenmez.
    path : str or Path
        Yüklenecek kontrol noktası dosyasının yolu.
    device : torch.device, str, or None, default=None
        Tensörlerin haritalanacağı hedef cihaz (örn. 'cpu', 'cuda', 'mps').

    Returns
    -------
    dict[str, Any]
        Kontrol noktasındaki tüm anahtarları içeren sözlük.

    Raises
    ------
    FileNotFoundError
        Belirtilen yolda checkpoint dosyası mevcut değilse.

    Examples
    --------
    >>> ckpt = load_checkpoint(model, optimizer, path="checkpoints/best.pt", device="cpu")
    >>> print(f"Yüklenen epoch: {ckpt['epoch']}, Val Loss: {ckpt['val_loss']:.4f}")
    """
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Kontrol noktası dosyası bulunamadı: {checkpoint_path}")

    # Belirtilen cihaza eşleyerek dosyayı yükle
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Model durum sözlüğünü (state_dict) yükle
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    elif isinstance(checkpoint, dict):
        model.load_state_dict(checkpoint)
    else:
        raise ValueError("Yüklenen dosya geçerli bir model state_dict veya checkpoint sözlüğü değil.")

    # Optimizer durum sözlüğünü yükle (varsa ve optimizer verilmişse)
    if (
        optimizer is not None
        and isinstance(checkpoint, dict)
        and checkpoint.get("optimizer_state_dict") is not None
    ):
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    return checkpoint


# ---------------------------------------------------------------------------
# Model Parametre Sayımı (Parameter Counting)
# ---------------------------------------------------------------------------
def count_parameters(model: nn.Module, only_trainable: bool = True) -> int:
    """
    PyTorch modelindeki toplam veya yalnızca eğitilebilir parametre sayısını hesaplar.

    Parameters
    ----------
    model : nn.Module
        Parametreleri sayılacak model.
    only_trainable : bool, default=True
        True ise sadece `requires_grad=True` olan parametreler sayılır.
        False ise dondurulmuş parametreler dahil tümü sayılır.

    Returns
    -------
    int
        Toplam parametre adedi.

    Examples
    --------
    >>> num_params = count_parameters(model)
    >>> print(f"Eğitilebilir parametre sayısı: {num_params:,}")
    """
    if only_trainable:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------------------
# Model Özeti Tablosu (Model Summary)
# ---------------------------------------------------------------------------
def model_summary(
    model: nn.Module,
    input_shape: tuple[int, ...] | None = None,
) -> str:
    """
    PyTorch modelinin alt katmanlarını, parametre sayılarını, eğitilebilirlik
    durumunu ve toplam boyutunu gösteren biçimlendirilmiş bir özet tablosu üretir.

    Parameters
    ----------
    model : nn.Module
        Özeti çıkarılacak PyTorch modeli.
    input_shape : tuple of int or None, default=None
        Modelin girdi tensörü şekli (örn: (batch_size, lookback, input_dim)).
        Belirtilirse ileri geçiş (forward pass) simüle edilerek çıktı şekli gösterilir.

    Returns
    -------
    str
        Biçimlendirilmiş model özet tablosu metni.

    Examples
    --------
    >>> summary = model_summary(lstm_model, input_shape=(64, 20, 1))
    >>> print(summary)
    """
    line_width = 80
    lines: list[str] = []
    lines.append("=" * line_width)
    lines.append(f"Model Summary: {model.__class__.__name__}")
    lines.append("=" * line_width)
    lines.append(
        f"{'Katman / Modül (Tür)':<34} {'Parametre #':>14} {'Eğitilebilir':>14} {'Pay (%)':>12}"
    )
    lines.append("-" * line_width)

    total_params = count_parameters(model, only_trainable=False)
    trainable_params = count_parameters(model, only_trainable=True)
    non_trainable_params = total_params - trainable_params

    # Alt katmanları tara
    named_children = list(model.named_children())
    if named_children:
        for name, module in named_children:
            layer_params = sum(p.numel() for p in module.parameters())
            is_trainable = (
                any(p.requires_grad for p in module.parameters())
                if layer_params > 0
                else False
            )
            pct = (layer_params / total_params * 100.0) if total_params > 0 else 0.0
            layer_label = f"{name} ({module.__class__.__name__})"
            lines.append(
                f"{layer_label:<34} {layer_params:>14,d} {str(is_trainable):>14} {pct:>11.2f}%"
            )
    else:
        # Doğrudan katmansız basit modül
        pct = 100.0 if total_params > 0 else 0.0
        lines.append(
            f"{model.__class__.__name__:<34} {total_params:>14,d} {str(trainable_params > 0):>14} {pct:>11.2f}%"
        )

    lines.append("=" * line_width)

    # İsteğe bağlı girdi ve çıktı şekli doğrulaması
    if input_shape is not None:
        try:
            # Model parametresinin bulunduğu cihazı ve veri tipini bul
            param = next(model.parameters(), None)
            device = param.device if param is not None else torch.device("cpu")
            dtype = param.dtype if param is not None else torch.float32

            dummy_input = torch.zeros(input_shape, device=device, dtype=dtype)
            original_mode = model.training
            model.eval()
            with torch.no_grad():
                dummy_output = model(dummy_input)
            model.train(original_mode)

            lines.append(f"Girdi Şekli (Input Shape)    : {tuple(input_shape)}")
            if isinstance(dummy_output, torch.Tensor):
                lines.append(f"Çıktı Şekli (Output Shape)   : {tuple(dummy_output.shape)}")
            elif isinstance(dummy_output, (list, tuple)) and len(dummy_output) > 0 and isinstance(dummy_output[0], torch.Tensor):
                lines.append(f"Çıktı Şekli (Output Shape)   : {tuple(dummy_output[0].shape)}")
            lines.append("-" * line_width)
        except Exception as e:
            lines.append(f"Girdi Şekli (Input Shape)    : {tuple(input_shape)}")
            lines.append(f"Çıktı Şekli (Output Shape)   : [İleri geçiş hatası: {e}]")
            lines.append("-" * line_width)

    # Model boyut hesaplaması (Parametreler + Arabellekler, MB cinsinden)
    param_size_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_size_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    total_size_mb = (param_size_bytes + buffer_size_bytes) / (1024 ** 2)

    lines.append(f"Toplam Parametre Sayısı      : {total_params:,d}")
    lines.append(f"Eğitilebilir Parametreler    : {trainable_params:,d}")
    lines.append(f"Dondurulmuş Parametreler     : {non_trainable_params:,d}")
    lines.append(f"Tahmini Bellek Boyutu (MB)   : {total_size_mb:.4f} MB")
    lines.append("=" * line_width)

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Erken Durdurma Sınıfı (Early Stopping)
# ---------------------------------------------------------------------------
class EarlyStopping:
    """
    Doğrulama kaybı (validation loss) belirli bir sabır (patience) süresi boyunca
    iyileşmediğinde eğitimi erken durduran ve en iyi model ağırlıklarını saklayan sınıf.

    Parameters
    ----------
    patience : int, default=15
        İyileşme görülmediğinde eğitimin durdurulması için beklenecek maksimum epoch sayısı.
    min_delta : float, default=0.0
        İyileşme sayılması için gereken minimum mutlak değişim miktarı.
    restore_best : bool, default=True
        Erken durdurma gerçekleştiğinde en iyi model ağırlıklarının otomatik olarak
        modele geri yüklenip yüklenmeyeceği.
    mode : str, default='min'
        'min' (kayıp fonksiyonları için azalış hedeflenir) veya
        'max' (doğruluk gibi metrikler için artış hedeflenir).
    verbose : bool, default=False
        Her iyileşme veya durdurma kararında konsola log basılıp basılmayacağı.

    Attributes
    ----------
    patience : int
        Sabır süresi.
    min_delta : float
        Minimum iyileşme eşiği.
    restore_best : bool
        En iyi ağırlıkları geri yükleme bayrağı.
    mode : str
        Optimizasyon yönü ('min' veya 'max').
    counter : int
        İyileşme gerçekleşmeyen ardışık epoch sayısı.
    best_loss : float
        Şimdiye kadar gözlemlenen en iyi doğrulama kaybı / skoru.
    early_stop : bool
        Erken durdurmanın tetiklenip tetiklenmediğini gösteren bayrak.
    best_state_dict : dict[str, torch.Tensor] or None
        En iyi epoch'taki model ağırlıkları kopyası.

    Examples
    --------
    >>> early_stopper = EarlyStopping(patience=10, restore_best=True)
    >>> for epoch in range(100):
    ...     train_loss = train_epoch(...)
    ...     val_loss = eval_epoch(...)
    ...     if early_stopper(val_loss, model):
    ...         print(f"Erken durduruldu, epoch: {epoch}")
    ...         break
    """

    def __init__(
        self,
        patience: int = 15,
        min_delta: float = 0.0,
        restore_best: bool = True,
        mode: str = "min",
        verbose: bool = False,
    ) -> None:
        if patience <= 0:
            raise ValueError(f"patience değeri pozitif olmalıdır, alınan: {patience}")
        if min_delta < 0.0:
            raise ValueError(f"min_delta sıfırdan küçük olamaz, alınan: {min_delta}")
        if mode not in ("min", "max"):
            raise ValueError(f"mode parametresi 'min' veya 'max' olmalıdır, alınan: '{mode}'")

        self.patience: int = patience
        self.min_delta: float = min_delta
        self.restore_best: bool = restore_best
        self.mode: str = mode
        self.verbose: bool = verbose

        # İç durum değişkenleri
        self.counter: int = 0
        self.best_loss: float = float("inf") if mode == "min" else float("-inf")
        self.early_stop: bool = False
        self.best_state_dict: dict[str, torch.Tensor] | None = None

    def __call__(self, val_loss: float, model: nn.Module) -> bool:
        """
        Her epoch sonunda doğrulama skorunu değerlendirir ve durma kararını döner.

        Parameters
        ----------
        val_loss : float
            Geçerli epoch'taki doğrulama kaybı veya hedef metrik.
        model : nn.Module
            En iyi durumda ağırlıkları saklanacak PyTorch modeli.

        Returns
        -------
        bool
            Eğitimin sonlandırılması gerekiyorsa True, aksi halde False.
        """
        # Skoru standartlaştırma (min modunda küçük kayıp = büyük skor)
        score = -val_loss if self.mode == "min" else val_loss
        current_best = -self.best_loss if self.mode == "min" else self.best_loss

        # İyileşme var mı?
        if score > current_best + self.min_delta:
            # Yeni en iyi skor bulundu
            self.best_loss = val_loss
            # Model ağırlıklarının derin kopyasını al (CPU tensörü olarak)
            self.best_state_dict = {
                k: v.cpu().clone().detach() for k, v in model.state_dict().items()
            }
            self.counter = 0
            if self.verbose:
                print(
                    f"[EarlyStopping] En iyi val_loss güncellendi: {val_loss:.6f}. "
                    f"Model ağırlıkları saklandı."
                )
        else:
            # İyileşme yok, sayacı 1 artır
            self.counter += 1
            if self.verbose:
                print(
                    f"[EarlyStopping] İyileşme görülmedi. Sayaç: {self.counter}/{self.patience}. "
                    f"(En iyi: {self.best_loss:.6f}, Mevcut: {val_loss:.6f})"
                )

            # Sabır limiti aşıldıysa durdur
            if self.counter >= self.patience:
                self.early_stop = True
                if self.restore_best and self.best_state_dict is not None:
                    # En iyi ağırlıkları modele geri yükle
                    model.load_state_dict(self.best_state_dict)
                    if self.verbose:
                        print(
                            f"[EarlyStopping] Erken durdurma tetiklendi! "
                            f"En iyi ağırlıklar (val_loss={self.best_loss:.6f}) geri yüklendi."
                        )
                return True

        return False

    def restore(self, model: nn.Module) -> None:
        """
        Saklanan en iyi model ağırlıklarını manuel olarak modele geri yükler.

        Parameters
        ----------
        model : nn.Module
            Ağırlıkların aktarılacağı hedef model.
        """
        if self.best_state_dict is not None:
            model.load_state_dict(self.best_state_dict)
            if self.verbose:
                print(f"[EarlyStopping] En iyi model ağırlıkları yüklendi (val_loss={self.best_loss:.6f}).")


# ---------------------------------------------------------------------------
# Doğrudan çalıştırma testi
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=== utils.py Testleri Başlatılıyor ===")

    # 1. Tohum testi
    set_seed(42)
    print("✓ set_seed başarıyla çalıştırıldı.")

    # 2. Logger testi
    logger = setup_logger("test_logger")
    logger.info("✓ setup_logger başarıyla yapılandırıldı.")

    # 3. Model Özeti ve Parametre Sayımı testi (Basit bir model ile)
    class SimpleToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(input_size=1, hidden_size=32, num_layers=2, batch_first=True)
            self.fc = nn.Linear(32, 1)

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.fc(out[:, -1, :])

    toy_model = SimpleToyModel()
    num_params = count_parameters(toy_model)
    print(f"✓ count_parameters: {num_params:,} parametre")

    summary_text = model_summary(toy_model, input_shape=(16, 20, 1))
    print(summary_text)

    # 4. Checkpoint testi
    opt = torch.optim.Adam(toy_model.parameters(), lr=0.001)
    test_ckpt_path = Path(__file__).resolve().parent.parent / "results" / "test_ckpt.pt"
    save_checkpoint(toy_model, opt, epoch=5, val_loss=0.0456, path=test_ckpt_path)
    print(f"✓ save_checkpoint: {test_ckpt_path} kaydedildi.")

    loaded_ckpt = load_checkpoint(toy_model, opt, path=test_ckpt_path)
    print(f"✓ load_checkpoint: epoch={loaded_ckpt['epoch']}, val_loss={loaded_ckpt['val_loss']}")
    if test_ckpt_path.exists():
        test_ckpt_path.unlink()  # Test dosyasını temizle

    # 5. EarlyStopping testi
    early_stopping = EarlyStopping(patience=3, verbose=True)
    losses = [0.5, 0.4, 0.35, 0.36, 0.37, 0.38]
    print("\nEarlyStopping Simülasyonu:")
    for ep, l in enumerate(losses, 1):
        should_stop = early_stopping(l, toy_model)
        if should_stop:
            print(f"✓ Early stopping {ep}. epochta başarıyla tetiklendi.")
            break

    print("\n=== Tüm utils.py Testleri Başarıyla Tamamlandı ===")
