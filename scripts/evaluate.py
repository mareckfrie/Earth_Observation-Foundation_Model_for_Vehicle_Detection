"""Evaluation CLI entry point for Space_DP models.

Usage:
    python scripts/evaluate.py --config config/config.yaml --checkpoint checkpoints/best.pt
"""

import argparse
from pathlib import Path
import sys
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_config
from src.dataset import ChipDataset, load_local_split
from src.models import build_model
from src.training import build_loss_function, validate_one_epoch
from src.utils import get_device, load_weights, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="Space_DP Model Evaluation Script")
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=False,
        default=None,
        help="Path to .pt model checkpoint file",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="validation",
        choices=["validation", "training", "test"],
        help="Split to evaluate on (default: validation)",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    seed_everything(int(config.get("system", {}).get("seed", 42)))
    device = get_device(config.get("system", {}).get("device", "cuda"))

    # Load data
    dataset_root = config.get("paths", {}).get("dataset_root", "DATASET_MIDTERM")
    x_val, y_val = load_local_split(dataset_root, args.split, type_img="Chips", type_label="Chips_label_")
    if len(x_val) == 0:
        print(f"[Space_DP Eval] No chips found for split '{args.split}' in {dataset_root}")
        return

    val_dataset = ChipDataset(x_val, y_val, config=config)
    batch_size = int(config.get("evaluation", {}).get("batch_size", 16))
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    # Build model and load weights
    model = build_model(config, device=device)
    if args.checkpoint and Path(args.checkpoint).is_file():
        model = load_weights(model, args.checkpoint, device=device)
        print(f"[Space_DP Eval] Loaded checkpoint from: {args.checkpoint}")

    loss_fn = build_loss_function(config, device=device)
    target_idx = val_dataset.target_idx

    val_loss, metrics = validate_one_epoch(model, val_loader, loss_fn, device, target_idx)

    print("\n" + "=" * 50)
    print(f"Space_DP Evaluation Summary ({args.split} split, {len(val_dataset):,} samples)")
    print("=" * 50)
    print(f"Loss:       {val_loss:.4f}")
    print(f"Accuracy:   {metrics['accuracy']:.2%}")
    print(f"Precision:  {metrics['precision']:.2%}")
    print(f"Recall:     {metrics['recall']:.2%}")
    print(f"IoU:        {metrics['iou']:.2%}")
    print(f"F1-Score:   {metrics['f1']:.2%}")
    print(f"Confusion:  TP={metrics['tp']} | FP={metrics['fp']} | FN={metrics['fn']} | TN={metrics['tn']}")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    main()
