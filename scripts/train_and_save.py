"""
train_and_save.py
=================
Modelleri eğitip checkpoint olarak kaydeden standalone script.
Docker build veya deploy öncesi bir kere çalıştırılır.

Kullanım:
  python scripts/train_and_save.py
  python scripts/train_and_save.py --models lstm gru --epochs 50
"""

import argparse
import sys
from pathlib import Path

# src modüllerini erişilebilir yap
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from train_and_evaluate import main, parse_args  # noqa: E402


if __name__ == "__main__":
    print("=" * 60)
    print("🚀 Model Eğitimi ve Kaydetme Scripti")
    print("=" * 60)
    print(f"Proje kökü: {PROJECT_ROOT}")
    print()

    # CLI argümanları
    args = parse_args()
    results = main(args)

    print("\n" + "=" * 60)
    print("✅ Tüm modeller eğitildi ve kaydedildi!")
    print(f"📁 Checkpoint'lar: {PROJECT_ROOT / 'checkpoints'}")
    print(f"📊 Grafikler     : {PROJECT_ROOT / 'results'}")
    print("=" * 60)
    print("\nSonraki adım:")
    print("  uvicorn api.main:app --port 8000")
    print("  streamlit run dashboard/app.py")
