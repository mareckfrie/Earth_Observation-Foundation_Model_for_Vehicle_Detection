"""CLI entry point for training YOLOv8, MobileNet, or ViT on Kaggle xView.

Usage:
    python scripts/train.py --model yolov8
    python scripts/train.py --model mobilenet
    python scripts/train.py --model vit_teacher
    python scripts/train.py --model vit_student
"""

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_config
from src.training import train_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Space_DP Training Script (Kaggle xView)")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="Path to YAML config")
    parser.add_argument("--data-config", dest="data_config", type=str, default=None, help="Optional xView YAML override")
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        choices=["yolov8", "mobilenet", "vit_teacher", "vit_student"],
        help="Model to train (defaults to config['model']['type'])",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch count override")
    parser.add_argument("--max-samples", dest="max_samples", type=int, default=None, help="Cap samples per split (for fast tests)")
    parser.add_argument("--save-dir", dest="save_dir", type=str, default=None, help="Optional checkpoint output directory")
    args = parser.parse_args()

    config = load_config(args.config)
    data_config = load_config(args.data_config) if args.data_config else None
    model_type = args.model or config.get("model", {}).get("type", "yolov8")
    print(f"[Space_DP] Training '{model_type}' using {config.get('_config_path')}")

    results = train_model(
        config,
        data_config=data_config,
        model_type=model_type,
        max_samples=args.max_samples,
        epochs=args.epochs,
        save_dir=Path(args.save_dir) if args.save_dir else None,
    )
    if "best_checkpoint" in results:
        print(f"[Space_DP] Best checkpoint: {results['best_checkpoint']}")


if __name__ == "__main__":
    main()
