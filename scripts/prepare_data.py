"""Data preparation and chipping CLI entry point for Space_DP.

Usage:
    python scripts/prepare_data.py --config config/config.yaml --phase training
    python scripts/prepare_data.py --config config/config.yaml --export-yolo
"""

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_config
from src.dataset import (
    bbox_chipping,
    chip_maker,
    export_chips_to_yolo_format,
    load_local_split,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Space_DP Data Preparation & Chipping Script")
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--phase",
        type=str,
        default="training",
        choices=["training", "validation", "test", "all"],
        help="Dataset split phase to chip (default: training)",
    )
    parser.add_argument(
        "--export-yolo",
        action="store_true",
        help="Convert existing chipped annotations to YOLOv8 format",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    dataset_root = config.get("paths", {}).get("dataset_root", "DATASET_MIDTERM")
    prep_cfg = config.get("preprocessing", {})
    chip_size = int(prep_cfg.get("chip_size", 512))
    overlap = float(prep_cfg.get("overlap", 0.4))

    if args.export_yolo:
        out_dir = prep_cfg.get("yolo_export_dir", f"{dataset_root}/yolo_dataset")
        print(f"[Space_DP DataPrep] Exporting DOTA chips to YOLO format at: {out_dir}")
        yolo_cfg = config.get("model", {}).get("yolov8", {})
        ds_cfg = config.get("dataset", {})
        target_classes = yolo_cfg.get("target_classes", ds_cfg.get("target_classes", ["large-vehicle", "small-vehicle"]))
        target_class_weight = yolo_cfg.get("target_class_weight", ds_cfg.get("target_weight", 7.0))
        data_yaml = export_chips_to_yolo_format(
            dataset_root=dataset_root,
            output_dir=out_dir,
            target_classes=target_classes,
            img_size=chip_size,
            target_class_weight=target_class_weight,
        )
        print(f"[Space_DP DataPrep] Generated YOLO dataset configuration at: {data_yaml}")
        return

    phases = ["training", "validation"] if args.phase == "all" else [args.phase]

    for phase in phases:
        print(f"[Space_DP DataPrep] Slicing raw scenes for phase: {phase} (chip_size={chip_size}, overlap={overlap})")
        raw_images, raw_labels = load_local_split(
            dataset_root, phase, type_img="Images", type_label="labelTxt-"
        )

        if len(raw_images) == 0:
            print(f"[Space_DP DataPrep] No raw images found under {dataset_root}/{phase}/Images_{phase}")
            continue

        print(f"[Space_DP DataPrep] Processing {len(raw_images)} full-scene images...")
        for img, lbl in zip(raw_images, raw_labels):
            chip_maker(img, root_dir=dataset_root, chip_size=chip_size, overlap=overlap, phase=phase)
            bbox_chipping(img, lbl, root_dir=dataset_root, chip_size=chip_size, phase=phase)

    print("[Space_DP DataPrep] Data preparation completed.")


if __name__ == "__main__":
    main()
