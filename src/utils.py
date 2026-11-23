"""Utility functions for seeding, metrics, visualization, and checkpointing.

This module provides common helpers shared across notebooks, datasets,
models, and training scripts in the Space_DP project.
"""

from pathlib import Path
import csv
import json
import os
import random
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.plot import show
import torch
import torch.nn as nn


def seed_everything(seed: int = 42) -> None:
    """Set random seed for reproducibility across Python, NumPy, and PyTorch.

    Args:
        seed: Random seed value. Defaults to 42.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(preferred: str = "cuda") -> torch.device:
    """Resolve and return the appropriate PyTorch compute device.

    Args:
        preferred: Desired device ("cuda" or "cpu"). Defaults to "cuda".

    Returns:
        torch.device: Resolved device.
    """
    if preferred == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ==============================================================================
# Evaluation Metrics
# ==============================================================================

def compute_classification_metrics(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    target_class_idx: int,
) -> Dict[str, float]:
    """Calculate TP, FP, FN, TN, Accuracy, Precision, Recall, IoU, and F1.

    Args:
        predictions: Predicted class indices tensor of shape (N,).
        targets: Ground truth class indices tensor of shape (N,).
        target_class_idx: Integer index of the class of interest.

    Returns:
        Dict[str, float]: Computed metric values.
    """
    pred_pos = predictions == target_class_idx
    pred_neg = predictions != target_class_idx
    target_pos = targets == target_class_idx
    target_neg = targets != target_class_idx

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


# ==============================================================================
# Visualization Helpers
# ==============================================================================

def show_png(png_path: Union[str, Path], txt_path: Optional[Union[str, Path]] = None, ax: Optional[plt.Axes] = None) -> None:
    """Display a raster/PNG image with optional bounding box information.

    Args:
        png_path: Path to the image file.
        txt_path: Optional path to the corresponding label file.
        ax: Optional matplotlib axes to plot into.
    """
    with rasterio.open(png_path) as src:
        data = src.read()
        title = Path(png_path).name
        show(data, cmap="gray", title=title, ax=ax)

    if txt_path and Path(txt_path).is_file():
        with open(txt_path, "r", encoding="utf-8") as f:
            print("Annotation preview:\n", f.read().strip())


def get_bbox(txt_path: Union[str, Path]) -> Tuple[np.ndarray, List[str]]:
    """Extract oriented bounding boxes and class names from a DOTA text file.

    Args:
        txt_path: Path to the annotation text file.

    Returns:
        Tuple[np.ndarray, List[str]]: Bounding box coordinates array of shape (N, 8)
        and corresponding class name strings.
    """
    bboxes, classes = [], []
    with open(txt_path, "r", encoding="utf-8") as f:
        # NOTE: Skip two header lines if present in raw DOTA files
        lines = f.readlines()
        start_idx = 2 if len(lines) > 2 and ("imagesource" in lines[0].lower() or "gsd" in lines[1].lower()) else 0

        for line in lines[start_idx:]:
            parts = line.strip().split()
            if len(parts) < 9:
                continue
            bboxes.append([float(x) for x in parts[:8]])
            classes.append(parts[8])

    if not bboxes:
        return np.empty((0, 8), dtype=np.float32), []
    return np.array(bboxes, dtype=np.float32), classes


def show_bbox(png_path: Union[str, Path], txt_path: Union[str, Path]) -> None:
    """Plot an image with its extracted polygon bounding boxes overlaid.

    Args:
        png_path: Path to the image file.
        txt_path: Path to the label text file.
    """
    bboxes, classes = get_bbox(txt_path)
    fig, ax = plt.subplots(figsize=(10, 10))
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
    """Display an individual 512x512/256x256 chip with its local bounding boxes.

    Args:
        png_path: Path to the chip image file.
        txt_path: Path to the chip label file.
    """
    fig, ax = plt.subplots(figsize=(8, 8))
    show_png(png_path, ax=ax)

    if Path(txt_path).is_file():
        with open(txt_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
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


def plot_training_history(history: Dict[str, List[float]], save_path: Optional[Union[str, Path]] = None) -> None:
    """Plot training and validation loss along with all tracked metrics.

    Args:
        history: Dictionary mapping metric names to lists of epoch values.
        save_path: Optional path to save the generated figure.
    """
    epochs = range(1, len(history.get("train_loss", [])) + 1)
    if not epochs:
        print("No training history to plot.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss plot
    if "train_loss" in history and history["train_loss"]:
        axes[0].plot(epochs, history["train_loss"], label="Train Loss", color="royalblue")
    if "val_loss" in history and history["val_loss"]:
        axes[0].plot(epochs, history["val_loss"], label="Val Loss", color="crimson")
    axes[0].set_title("Cross-Entropy Loss", fontsize=12)
    axes[0].set_xlabel("Epochs")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # Metrics plot
    metric_colors = {
        "train_acc": ("Train Acc", "forestgreen"),
        "train_precision": ("Precision", "orange"),
        "train_recall": ("Recall", "purple"),
        "train_iou": ("IoU", "teal"),
        "train_f1": ("F1-Score", "coral"),
        "val_acc": ("Val Acc", "limegreen"),
    }
    for key, (label, color) in metric_colors.items():
        if key in history and history[key] and len(history[key]) == len(epochs):
            axes[1].plot(epochs, history[key], label=label, color=color)

    axes[1].set_title("Detection / Classification Metrics", fontsize=12)
    axes[1].set_xlabel("Epochs")
    axes[1].set_ylabel("Score [0, 1]")
    axes[1].set_ylim(0, 1.05)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=200)
        print(f"Saved training plot to: {save_path}")
    plt.show()


# ==============================================================================
# Checkpointing
# ==============================================================================

def create_version_dir(base_dir: Union[str, Path]) -> Path:
    """Create a new versioned subdirectory (e.g. v1, v2) for run artifacts.

    Args:
        base_dir: Base directory containing run versions.

    Returns:
        Path: Path to the newly created version directory.
    """
    base = Path(base_dir)
    base.mkdir(parents=True, exist_ok=True)
    existing = [int(p.name[1:]) for p in base.iterdir() if p.is_dir() and p.name.startswith("v") and p.name[1:].isdigit()]
    version = max(existing, default=0) + 1
    version_dir = base / f"v{version}"
    version_dir.mkdir(parents=True, exist_ok=True)
    return version_dir


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: Dict[str, float],
    save_dir: Union[str, Path],
    config: Optional[Dict[str, Any]] = None,
    is_best: bool = False,
) -> Path:
    """Save model checkpoint, optimizer state, config, and CSV log.

    Args:
        model: PyTorch model instance.
        optimizer: PyTorch optimizer instance.
        epoch: Current epoch number.
        metrics: Dictionary of metric values for the epoch.
        save_dir: Destination directory.
        config: Optional configuration dictionary to persist.
        is_best: Whether this checkpoint achieves the best evaluation score.

    Returns:
        Path: Path to the saved checkpoint directory.
    """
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
        with open(save_path / "config.json", "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, default=str)

    # Append to CSV log
    csv_file = save_path / "training_log.csv"
    file_exists = csv_file.is_file()
    with open(csv_file, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["epoch"] + list(metrics.keys()))
        writer.writerow([epoch] + [metrics[k] for k in metrics])

    return save_path


def load_weights(model: nn.Module, checkpoint_path: Union[str, Path], device: Optional[torch.device] = None) -> nn.Module:
    """Load model weights from a .pt file.

    Args:
        model: Instantiated PyTorch model.
        checkpoint_path: Path to the checkpoint file.
        device: Device to map tensors onto.

    Returns:
        nn.Module: Model with loaded weights in eval mode.
    """
    device = device or get_device()
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model
