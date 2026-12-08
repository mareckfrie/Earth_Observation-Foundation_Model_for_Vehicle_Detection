"""Utility functions for seeding, metrics, visualization, and checkpointing."""

import csv
from datetime import datetime
import json
import os
from pathlib import Path
import random
import shutil
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.plot import show
import torch
import torch.nn as nn


def seed_everything(seed: int = 42) -> None:
    """Set random seed across Python, NumPy, and PyTorch."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(preferred: str = "cuda") -> torch.device:
    """Return 'cuda' if requested and available, else 'cpu'."""
    if preferred == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def compute_balanced_class_weights(
    labels: List[int],
    device: torch.device,
    override: Any = "auto",
) -> torch.Tensor:
    """Compute coherent inverse-frequency weights [w_bg, w_vehicle] from binary labels."""
    if override is not None and str(override).lower() != "auto":
        return torch.tensor([1.0, float(override)], dtype=torch.float32, device=device)
    n_total = len(labels)
    n_pos = sum(1 for y in labels if int(y) == 1)
    n_neg = n_total - n_pos
    w_neg = n_total / (2.0 * max(1, n_neg)) if n_total > 0 else 1.0
    w_pos = n_total / (2.0 * max(1, n_pos)) if n_total > 0 else 1.0
    return torch.tensor([w_neg, w_pos], dtype=torch.float32, device=device)


def compute_classification_metrics(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    target_class_idx: int,
) -> Dict[str, float]:
    """Compute Accuracy, Precision, Recall, IoU, F1, and confusion counts."""
    pred_pos = predictions == target_class_idx
    pred_neg = ~pred_pos
    target_pos = targets == target_class_idx
    target_neg = ~target_pos

    tp = (pred_pos & target_pos).sum().item()
    fp = (pred_pos & target_neg).sum().item()
    fn = (pred_neg & target_pos).sum().item()
    tn = (pred_neg & target_neg).sum().item()
    total = targets.size(0)

    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "iou": float(iou),
        "f1": float(f1),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def _average_precision(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Compute COCO/VOC continuous area under the precision-recall curve."""
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def compute_detection_map(
    pred_boxes: List[torch.Tensor],
    pred_scores: List[torch.Tensor],
    gt_boxes: List[torch.Tensor],
) -> Dict[str, float]:
    """Compute single-class object detection mAP@50 and mAP@50-95 (mAP95)."""
    from torchvision.ops import box_iou

    total_gt = sum(int(g.shape[0]) for g in gt_boxes)
    if total_gt == 0:
        return {"map50": 0.0, "map95": 0.0}

    all_img_idx, all_scores, all_boxes = [], [], []
    for img_i, (boxes, scores) in enumerate(zip(pred_boxes, pred_scores)):
        if boxes.numel() == 0:
            continue
        all_img_idx.append(torch.full((boxes.shape[0],), img_i, dtype=torch.long))
        all_scores.append(scores.detach().cpu())
        all_boxes.append(boxes.detach().cpu())

    if not all_scores:
        return {"map50": 0.0, "map95": 0.0}

    cat_img = torch.cat(all_img_idx)
    cat_scores = torch.cat(all_scores)
    cat_boxes = torch.cat(all_boxes)
    order = torch.argsort(cat_scores, descending=True)
    cat_img = cat_img[order]
    cat_boxes = cat_boxes[order]

    # Precompute IoU of each image's sorted predictions against its GT boxes once
    gt_cpu = [g.detach().cpu() for g in gt_boxes]
    ious_per_img: Dict[int, torch.Tensor] = {}
    img_pred_pos: Dict[int, List[int]] = {}
    for rank, img_i in enumerate(cat_img.tolist()):
        img_pred_pos.setdefault(img_i, []).append(rank)
    for img_i, ranks in img_pred_pos.items():
        if gt_cpu[img_i].numel() > 0:
            ious_per_img[img_i] = box_iou(cat_boxes[ranks], gt_cpu[img_i])

    # Map global rank -> local row index in ious_per_img[img_i]
    local_row = [0] * len(cat_img)
    for ranks in img_pred_pos.values():
        for row_idx, r in enumerate(ranks):
            local_row[r] = row_idx

    thresholds = [0.50 + 0.05 * k for k in range(10)]
    aps: List[float] = []
    n_preds = len(cat_img)

    for thr in thresholds:
        tp = np.zeros(n_preds, dtype=np.float32)
        fp = np.zeros(n_preds, dtype=np.float32)
        matched = {img_i: np.zeros(gt_cpu[img_i].shape[0], dtype=bool) for img_i in range(len(gt_cpu))}

        for rank, img_i in enumerate(cat_img.tolist()):
            iou_mat = ious_per_img.get(img_i)
            if iou_mat is None:
                fp[rank] = 1.0
                continue
            row = iou_mat[local_row[rank]]
            best_gt = int(torch.argmax(row).item())
            if float(row[best_gt].item()) >= thr and not matched[img_i][best_gt]:
                matched[img_i][best_gt] = True
                tp[rank] = 1.0
            else:
                fp[rank] = 1.0

        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        recalls = tp_cum / float(total_gt)
        precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
        aps.append(_average_precision(recalls, precisions))

    return {"map50": aps[0], "map95": float(np.mean(aps))}


def show_png(png_path: Union[str, Path], txt_path: Optional[Union[str, Path]] = None, ax: Optional[plt.Axes] = None) -> None:
    """Display a raster/PNG image and optionally print its annotation file."""
    with rasterio.open(png_path) as src:
        show(src.read(), cmap="gray", title=Path(png_path).name, ax=ax)

    if txt_path and Path(txt_path).is_file():
        print("Annotation preview:\n", Path(txt_path).read_text(encoding="utf-8").strip())


def get_bbox(txt_path: Union[str, Path]) -> Tuple[np.ndarray, List[str]]:
    """Extract oriented bounding boxes (N, 8) and class names from a DOTA file."""
    bboxes, classes = [], []
    lines = Path(txt_path).read_text(encoding="utf-8").splitlines()
    start_idx = 2 if len(lines) > 2 and ("imagesource" in lines[0].lower() or "gsd" in lines[1].lower()) else 0

    for line in lines[start_idx:]:
        parts = line.split()
        if len(parts) >= 9:
            bboxes.append([float(x) for x in parts[:8]])
            classes.append(parts[8])

    if not bboxes:
        return np.empty((0, 8), dtype=np.float32), []
    return np.array(bboxes, dtype=np.float32), classes


def show_bbox(png_path: Union[str, Path], txt_path: Union[str, Path]) -> None:
    """Plot a full-scene image with its polygon bounding boxes overlaid."""
    bboxes, classes = get_bbox(txt_path)
    _, ax = plt.subplots(figsize=(10, 10))
    show_png(png_path, ax=ax)

    for bbox, cls_name in zip(bboxes, classes):
        poly = patches.Polygon(
            np.column_stack([bbox[0::2], bbox[1::2]]),
            closed=True,
            linewidth=1.5,
            edgecolor="red",
            facecolor="none",
        )
        ax.add_patch(poly)
        ax.text(bbox[0], bbox[1], cls_name, color="yellow", fontsize=9)

    plt.axis("off")
    plt.tight_layout()
    plt.show()


def show_chipped_bbox(png_path: Union[str, Path], txt_path: Union[str, Path]) -> None:
    """Display a chip image with its local bounding boxes."""
    _, ax = plt.subplots(figsize=(8, 8))
    show_png(png_path, ax=ax)

    if Path(txt_path).is_file():
        for line in Path(txt_path).read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 9 and parts[0] != "none":
                coords = np.array(parts[:8], dtype=float)
                poly = patches.Polygon(
                    np.column_stack([coords[0::2], coords[1::2]]),
                    closed=True,
                    linewidth=1.5,
                    edgecolor="red",
                    facecolor="none",
                )
                ax.add_patch(poly)
                ax.text(coords[0], coords[1], parts[8], color="cyan", fontsize=8)

    plt.axis("off")
    plt.tight_layout()
    plt.show()


def plot_training_history(
    history: Dict[str, List[float]],
    save_path: Optional[Union[str, Path]] = None,
    show_plot: bool = True,
) -> None:
    """Plot training/validation loss and classification metrics."""
    epochs = range(1, len(history.get("train_loss", [])) + 1)
    if not epochs:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    if history.get("train_loss"):
        axes[0].plot(epochs, history["train_loss"], label="Train Loss", color="royalblue")
    if history.get("val_loss"):
        axes[0].plot(epochs, history["val_loss"], label="Val Loss", color="crimson")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epochs")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    metric_colors = {
        "train_acc": ("Train Acc", "forestgreen"),
        "train_precision": ("Precision", "orange"),
        "train_recall": ("Recall", "purple"),
        "train_iou": ("IoU", "teal"),
        "train_f1": ("F1-Score", "coral"),
        "val_acc": ("Val Acc", "limegreen"),
        "val_f1": ("Val F1", "darkorange"),
        "map50": ("mAP50", "teal"),
        "map95": ("mAP50-95", "darkorange"),
    }
    for key, (label, color) in metric_colors.items():
        if key in history and len(history[key]) == len(epochs):
            axes[1].plot(epochs, history[key], label=label, color=color)

    axes[1].set_title("Metrics")
    axes[1].set_xlabel("Epochs")
    axes[1].set_ylim(0, 1.05)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=200)
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: Dict[str, float],
    save_dir: Union[str, Path],
    config: Optional[Dict[str, Any]] = None,
    is_best: bool = False,
) -> Path:
    """Save latest/best checkpoint, config JSON, and CSV training log."""
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    state = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": metrics,
    }
    torch.save(state, save_path / "latest.pt")
    if is_best:
        torch.save(state, save_path / "best.pt")

    if config:
        (save_path / "config.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")

    csv_file = save_path / "training_log.csv"
    write_header = not csv_file.is_file()
    with open(csv_file, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["epoch"] + list(metrics.keys()))
        writer.writerow([epoch] + list(metrics.values()))

    return save_path


def create_run_dir(base_dir: Union[str, Path], run_name: str) -> Path:
    """Create a brand-new timestamped run directory under base_dir without overwriting past runs."""
    base = Path(base_dir)
    base.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = base / f"{run_name}_{ts}"
    suffix = 2
    while run_dir.exists():
        run_dir = base / f"{run_name}_{ts}_{suffix}"
        suffix += 1
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def find_latest_checkpoint(checkpoints_dir: Union[str, Path], pattern: str) -> Optional[Path]:
    """Return the most recently modified checkpoint matching `pattern` under checkpoints_dir."""
    root = Path(checkpoints_dir)
    if not root.is_dir():
        return None
    matches = [p for p in root.glob(pattern) if p.is_file()]
    if not matches:
        return None
    return max(matches, key=lambda p: p.stat().st_mtime)


def export_onnx(
    model: Any,
    export_onnx_path: Union[str, Path],
    imgsz: int = 640,
    filename: str = "student_best.onnx",
    in_channels: int = 3,
    opset_version: int = 17,
) -> Path:
    """Export a model (PyTorch nn.Module or Ultralytics YOLO) to ONNX inside export_onnx_path."""
    target = Path(export_onnx_path)

    # Ultralytics YOLO / wrapper path
    if hasattr(model, "export"):
        exported_file = Path(model.export(format="onnx", imgsz=imgsz))
        target_dir = target.parent if target.suffix == ".onnx" else target
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = target if target.suffix == ".onnx" else (target_dir / exported_file.name)
        shutil.move(str(exported_file), str(target_path))
        print(f"[ONNX] Exported model to: {target_path} ({target_path.stat().st_size / 1024:.1f} KB)")
        return target_path

    # Standard PyTorch nn.Module student path (MobileNet, TinyViT, etc.)
    if target.suffix == ".onnx":
        target.parent.mkdir(parents=True, exist_ok=True)
        out = target
    else:
        target.mkdir(parents=True, exist_ok=True)
        out = target / filename

    orig_device = next(model.parameters()).device
    was_training = model.training
    model_cpu = model.to("cpu").eval()
    dummy = torch.randn(1, in_channels, imgsz, imgsz)

    try:
        torch.onnx.export(
            model_cpu,
            dummy,
            str(out),
            opset_version=opset_version,
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
            dynamo=False,
        )
        try:
            import onnx

            onnx.checker.check_model(str(out))
        except ImportError:
            pass
    finally:
        model.to(orig_device)
        if was_training:
            model.train()

    print(f"[ONNX] Exported best student model to: {out} ({out.stat().st_size / 1024:.1f} KB)")
    return out


def load_weights(model: nn.Module, checkpoint_path: Union[str, Path], device: Optional[torch.device] = None) -> nn.Module:
    """Load model weights from a .pt checkpoint and set eval mode."""
    device = device or get_device()
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
    return model.to(device).eval()

