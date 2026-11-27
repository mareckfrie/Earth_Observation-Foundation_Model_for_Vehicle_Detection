"""Main CLI entry point for training models in Space_DP.

Usage:
    python scripts/train.py --config config/config.yaml
    python scripts/train.py --config config/experiments/yolov8_vehicle.yaml
"""

import argparse
from pathlib import Path
import sys

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_config
from src.training import train_yolo, train_model_baseline


def main() -> None:
    parser = argparse.ArgumentParser(description="Space_DP Model Training Script")
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to YAML configuration file (default: config/config.yaml)",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    print(f"[Space_DP CLI] Loaded configuration from: {config.get('_config_path')}")

    results = train_yolo(config)
    print(f"[Space_DP CLI] Training completed successfully!")
    if "checkpoints_dir" in results:
        print(f"[Space_DP CLI] Checkpoints saved to: {results['checkpoints_dir']}")


if __name__ == "__main__":
    main()
