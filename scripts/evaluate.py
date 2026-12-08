"""Evaluation CLI entry point for Kaggle xView (MobileNet classifier & ViT bbox detectors).

Usage:
    python scripts/evaluate.py --model mobilenet --checkpoint checkpoints/cnn_from_yolov8_.../best.pt
    python scripts/evaluate.py --model vit_teacher --checkpoint checkpoints/vit_teacher_xview_.../best.pt
    python scripts/evaluate.py --model vit_student --checkpoint checkpoints/vit_from_foundation_.../best.pt
"""

import argparse
from pathlib import Path
import sys

from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_config
from src.dataset import (
    XViewDetectionDataset,
    XViewVehicleDataset,
    load_xview_detection_split,
    load_xview_split,
    xview_detection_collate,
)
from src.distillation import compare_models, evaluate_model, evaluate_vit_detector
from src.models import build_model
from src.utils import get_device, load_weights, seed_everything


def _load_model(config, model_type: str, checkpoint: str | None, device):
    model = build_model(config, device=device, model_type=model_type)
    if checkpoint and Path(checkpoint).is_file():
        model = load_weights(model, checkpoint, device=device)
        print(f"[Eval] Loaded {model_type} from {checkpoint}")
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Space_DP xView Evaluation Script")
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

    m1 = _load_model(config, args.model, args.checkpoint, device)

    # ViT detection evaluation (mAP50 / mAP95)
    if args.model in ("vit_teacher", "vit_student"):
        paths, boxes = load_xview_detection_split(xview_cfg, args.split, project_root=config.get("_project_root"), max_samples=args.max_samples)
        det_loader = DataLoader(
            XViewDetectionDataset(paths, boxes, img_size=img_size),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=xview_detection_collate,
        )
        m1_res = evaluate_vit_detector(m1, det_loader, device)
        n_params = sum(p.numel() for p in m1.parameters())
        print(f"\n=== Space_DP xView Detection Eval ({args.model}, split={args.split}, n={len(paths)}) ===")
        print(f"Params: {n_params:,} (~{n_params / 1024:.0f} KB INT8)")
        print(f"Loss:   {m1_res['loss']:.4f}")
        print(f"mAP50:  {m1_res['map50']:.2%}")
        print(f"mAP95:  {m1_res['map95']:.2%}\n")
        if args.compare_model in ("vit_teacher", "vit_student"):
            m2 = _load_model(config, args.compare_model, args.compare_checkpoint, device)
            m2_res = evaluate_vit_detector(m2, det_loader, device)
            print(f"[{args.compare_model}] Loss={m2_res['loss']:.4f} | mAP50={m2_res['map50']:.2%} | mAP95={m2_res['map95']:.2%}")
        return

    # MobileNet classification evaluation
    paths, labels = load_xview_split(xview_cfg, args.split, project_root=config.get("_project_root"), max_samples=args.max_samples)
    loader = DataLoader(
        XViewVehicleDataset(paths, labels, img_size=img_size),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    if args.compare_model == "mobilenet":
        m2 = _load_model(config, args.compare_model, args.compare_checkpoint, device)
        compare_models(m1, m2, loader, device=device, target_class_idx=1, model1_name=args.model, model2_name=args.compare_model)
        return

    metrics = evaluate_model(m1, loader, device, target_class_idx=1)
    n_params = sum(p.numel() for p in m1.parameters())
    print(f"\n=== Space_DP xView Evaluation ({args.model}, split={args.split}, n={len(paths)}) ===")
    print(f"Params:    {n_params:,} (~{n_params / 1024:.0f} KB INT8)")
    print(f"Loss:      {metrics['loss']:.4f}")
    print(f"Accuracy:  {metrics['accuracy']:.2%}")
    print(f"Precision: {metrics['precision']:.2%}")
    print(f"Recall:    {metrics['recall']:.2%}")
    print(f"IoU:       {metrics['iou']:.2%}")
    print(f"F1-Score:  {metrics['f1']:.2%}")
    print(f"Confusion: TP={metrics['tp']} | FP={metrics['fp']} | FN={metrics['fn']} | TN={metrics['tn']}\n")


if __name__ == "__main__":
    main()
