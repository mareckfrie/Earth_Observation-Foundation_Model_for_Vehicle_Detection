"""Evaluation CLI entry point for Kaggle xView bbox detectors (MobileNet, DINOv2 Teacher, TinyViT Student).

Usage:
    python scripts/evaluate.py --model mobilenet --checkpoint checkpoints/cnn_from_yolov8_.../best.pt
    python scripts/evaluate.py --model vit_student --checkpoint checkpoints/vit_from_foundation_.../best.pt
    python scripts/evaluate.py --model mobilenet --checkpoint checkpoints/cnn_from_yolov8_.../best.pt \
        --compare-model vit_student --compare-checkpoint checkpoints/vit_from_foundation_.../best.pt
"""

import argparse
from pathlib import Path
import sys

from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_config
from src.dataset import XViewDetectionDataset, load_xview_detection_split, xview_detection_collate
from src.distillation import evaluate_vit_detector
from src.models import build_model
from src.utils import get_device, load_weights, seed_everything


def _load_model(config, model_type: str, checkpoint: str | None, device):
    model = build_model(config, device=device, model_type=model_type)
    if checkpoint and Path(checkpoint).is_file():
        model = load_weights(model, checkpoint, device=device)
        print(f"[Eval] Loaded {model_type} from {checkpoint}")
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Space_DP xView Bbox Evaluation Script (mAP50 & mAP95)")
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--data-config", dest="data_config", type=str, default=None)
    parser.add_argument("--model", type=str, default="mobilenet", choices=["mobilenet", "vit_teacher", "vit_student"])
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--compare-model", dest="compare_model", type=str, default=None, choices=["mobilenet", "vit_teacher", "vit_student"])
    parser.add_argument("--compare-checkpoint", dest="compare_checkpoint", type=str, default=None)
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    parser.add_argument("--img-size", dest="img_size", type=int, default=None)
    parser.add_argument("--max-samples", dest="max_samples", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    seed_everything(int(config.get("system", {}).get("seed", 42)))
    device = get_device(config.get("system", {}).get("device", "cuda"))
    img_size = int(args.img_size or config.get("evaluation", {}).get("img_size", config.get("xview", {}).get("img_size", 640)))
    xview_cfg = load_config(args.data_config or config.get("xview", {}).get("data_yaml", "config/xview_yolo.yaml"))
    batch_size = int(config.get("evaluation", {}).get("batch_size", 8))
    num_workers = int(config.get("evaluation", {}).get("num_workers", 2))

    paths, boxes = load_xview_detection_split(xview_cfg, args.split, project_root=config.get("_project_root"), max_samples=args.max_samples)
    det_loader = DataLoader(
        XViewDetectionDataset(paths, boxes, img_size=img_size),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=xview_detection_collate,
    )

    m1 = _load_model(config, args.model, args.checkpoint, device)
    m1_res = evaluate_vit_detector(m1, det_loader, device)
    n1 = sum(p.numel() for p in m1.parameters())

    if args.compare_model:
        m2 = _load_model(config, args.compare_model, args.compare_checkpoint, device)
        m2_res = evaluate_vit_detector(m2, det_loader, device)
        n2 = sum(p.numel() for p in m2.parameters())
        s1 = f"{n1:,} (~{n1 / 1024:.0f} KB INT8)"
        s2 = f"{n2:,} (~{n2 / 1024:.0f} KB INT8)"
        print(f"\n=== Space_DP xView Detection Comparison (split={args.split}, n={len(paths)}) ===")
        print(f"{'Metric':<12} | {args.model:<26} | {args.compare_model:<26} | {'Diff':<12}")
        print("-" * 84)
        print(f"{'LOSS':<12} | {m1_res['loss']:<26.4f} | {m2_res['loss']:<26.4f} | {m2_res['loss'] - m1_res['loss']:+.4f}")
        print(f"{'MAP50':<12} | {m1_res['map50']:<26.2%} | {m2_res['map50']:<26.2%} | {m2_res['map50'] - m1_res['map50']:+.2%}")
        print(f"{'MAP95':<12} | {m1_res['map95']:<26.2%} | {m2_res['map95']:<26.2%} | {m2_res['map95'] - m1_res['map95']:+.2%}")
        print(f"{'PARAMS':<12} | {s1:<26} | {s2:<26} |")
        print("-" * 84 + "\n")
        return

    print(f"\n=== Space_DP xView Detection Eval ({args.model}, split={args.split}, n={len(paths)}) ===")
    print(f"Params: {n1:,} (~{n1 / 1024:.0f} KB INT8)")
    print(f"Loss:   {m1_res['loss']:.4f}")
    print(f"mAP50:  {m1_res['map50']:.2%}")
    print(f"mAP95:  {m1_res['map95']:.2%}\n")


if __name__ == "__main__":
    main()
