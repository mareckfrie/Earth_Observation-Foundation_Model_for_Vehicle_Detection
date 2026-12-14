"""Knowledge distillation CLI entry point for Kaggle xView.

Usage:
    python scripts/distill.py --pipeline yolo_to_mobilenet
    python scripts/distill.py --pipeline dino_to_student
    python scripts/distill.py --pipeline all
"""

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_config
from src.distillation import distill_dino_to_student, distill_yolo_to_mobilenet


def main() -> None:
    parser = argparse.ArgumentParser(description="Space_DP Distillation Script (Kaggle xView)")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="Path to YAML config")
    parser.add_argument("--data-config", dest="data_config", type=str, default=None, help="Optional xView YAML override")
    parser.add_argument(
        "--pipeline",
        type=str,
        default="all",
        choices=["yolo_to_mobilenet", "dino_to_student", "all"],
        help="Distillation pipeline to run",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch count override")
    parser.add_argument("--max-samples", dest="max_samples", type=int, default=None, help="Cap samples per split (for fast tests)")
    parser.add_argument("--save-dir", dest="save_dir", type=str, default=None, help="Optional base directory for new run folders")
    args = parser.parse_args()

    config = load_config(args.config)
    data_config = load_config(args.data_config) if args.data_config else None
    save_dir = Path(args.save_dir) if args.save_dir else None

    cnn_metrics, vit_metrics = None, None

    if args.pipeline in ("yolo_to_mobilenet", "all"):
        _, cnn_metrics = distill_yolo_to_mobilenet(
            config=config,
            data_config=data_config,
            max_samples=args.max_samples,
            epochs=args.epochs,
            save_dir=save_dir,
        )

    if args.pipeline in ("dino_to_student", "all"):
        _, vit_metrics = distill_dino_to_student(
            config=config,
            data_config=data_config,
            max_samples=args.max_samples,
            epochs=args.epochs,
            save_dir=save_dir,
        )

    if args.pipeline == "all" and cnn_metrics and vit_metrics:
        print("=== Distilled Students Summary ===")
        print(f"CNN <- YOLOv8  | mAP50={cnn_metrics.get('map50', 0.0):.2%} | mAP95={cnn_metrics.get('map95', 0.0):.2%} | ONNX={cnn_metrics.get('onnx_path')}")
        print(f"ViT <- DINOv2  | mAP50={vit_metrics.get('map50', 0.0):.2%} | mAP95={vit_metrics.get('map95', 0.0):.2%} | ONNX={vit_metrics.get('onnx_path')}")


if __name__ == "__main__":
    main()
