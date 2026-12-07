"""Knowledge distillation CLI entry point for Kaggle xView.

Usage:
    python scripts/distill.py --pipeline yolo_to_mobilenet
    python scripts/distill.py --pipeline dino_to_student
    python scripts/distill.py --pipeline all
"""

import argparse
from pathlib import Path
import sys

from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_config
from src.dataset import XViewVehicleDataset, load_xview_split
from src.distillation import (
    compare_models,
    distill_dino_to_student,
    distill_yolo_to_mobilenet,
)
from src.utils import get_device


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

    cnn_student = None
    vit_student = None

    if args.pipeline in ("yolo_to_mobilenet", "all"):
        cnn_student, _ = distill_yolo_to_mobilenet(
            config=config,
            data_config=data_config,
            max_samples=args.max_samples,
            epochs=args.epochs,
            save_dir=save_dir,
        )

    if args.pipeline in ("dino_to_student", "all"):
        vit_student, _ = distill_dino_to_student(
            config=config,
            data_config=data_config,
            max_samples=args.max_samples,
            epochs=args.epochs,
            save_dir=save_dir,
        )

    if args.pipeline == "all" and cnn_student is not None and vit_student is not None:
        xview_cfg = data_config or load_config(config.get("xview", {}).get("data_yaml", "config/xview_yolo.yaml"))
        img_size = int(config.get("xview", {}).get("img_size", 640))
        val_paths, val_labels = load_xview_split(xview_cfg, "val", project_root=config.get("_project_root"), max_samples=args.max_samples)
        val_loader = DataLoader(
            XViewVehicleDataset(val_paths, val_labels, img_size=img_size),
            batch_size=int(config.get("evaluation", {}).get("batch_size", 8)),
            shuffle=False,
            num_workers=int(config.get("evaluation", {}).get("num_workers", 2)),
        )
        compare_models(
            model1=cnn_student,
            model2=vit_student,
            val_loader=val_loader,
            device=get_device(config.get("system", {}).get("device", "cuda")),
            target_class_idx=1,
            model1_name="CNN <- YOLOv8",
            model2_name="ViT <- DINOv2",
        )


if __name__ == "__main__":
    main()
