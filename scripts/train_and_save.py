"""
train_and_save.py
=================
Standalone script that trains models and saves them as checkpoints.
It is run once before Docker build or deploy.

Usage:
  python scripts/train_and_save.py
  python scripts/train_and_save.py --models lstm gru --epochs 50
"""

import argparse
import sys
from pathlib import Path

# Make src modules accessible
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from train_and_evaluate import main, parse_args  # noqa: E402


if __name__ == "__main__":
    print("=" * 60)
    print("🚀 Model Training and Saving Script")
    print("=" * 60)
    print(f"Project root: {PROJECT_ROOT}")
    print()

    # CLI arguments
    args = parse_args()
    results = main(args)

    print("\n" + "=" * 60)
    print("✅ All models trained and saved!")
    print(f"📁 Checkpoints: {PROJECT_ROOT / 'checkpoints'}")
    print(f"📊 Plots      : {PROJECT_ROOT / 'results'}")
    print("=" * 60)
    print("\nNext step:")
    print("  uvicorn api.main:app --port 8000")
    print("  streamlit run dashboard/app.py")
